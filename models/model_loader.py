"""
models/model_loader.py
-----------------------
"""

from __future__ import annotations

import logging
from pathlib import Path

import timm
import torch
import torch.nn as nn

log = logging.getLogger(__name__)

# HuggingFace repo IDs for the timm-based (edadaltocg) models.
_HF_REPOS: dict[str, str] = {
    "resnet18": "edadaltocg/resnet18_cifar10",
    "vgg16_bn": "edadaltocg/vgg16_bn_cifar10",
}

# torch.hub entrypoints for the chenyaofo models.
_HUB_REPO = "chenyaofo/pytorch-cifar-models"
_HUB_ENTRYPOINTS: dict[str, str] = {
    "mobilenet_v2": "cifar10_mobilenetv2_x1_0",
}

_SUPPORTED = set(_HF_REPOS) | set(_HUB_ENTRYPOINTS)

# timm model names for the ImageNet-pretrained backbones fine-tuned on EuroSAT.
_EUROSAT_TIMM_NAMES: dict[str, str] = {
    "resnet18":     "resnet18",
    "vgg16_bn":     "vgg16_bn",
    "mobilenet_v2": "mobilenetv2_100",
}


# ─────────────────────────────────────────────────────────────────────────────
# Architecture builders (random init; weights loaded separately)
# ─────────────────────────────────────────────────────────────────────────────

def _build_architecture(model_name: str) -> nn.Module:

    if model_name == "resnet18":
        # Stock timm ResNet-18, then apply the CIFAR stem surgery.
        model = timm.create_model("resnet18", pretrained=False)
        model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        model.maxpool = nn.Identity()          # type: ignore[assignment]
        model.fc = nn.Linear(512, 10)
        return model

    if model_name == "vgg16_bn":
        # Stock timm VGG-16-BN, then mirror edadaltocg's head adaptation.
        model = timm.create_model("vgg16_bn", pretrained=False)
        model.pre_logits = nn.Identity()       # type: ignore[assignment]
        model.head.fc = nn.Linear(512, 10)
        return model

    if model_name == "mobilenet_v2":
        # chenyaofo's CIFAR mobilenet_v2; build via torch.hub without weights.
        return torch.hub.load(_HUB_REPO, _HUB_ENTRYPOINTS["mobilenet_v2"], pretrained=False)

    raise ValueError(
        f"Unknown model '{model_name}'. Available: {sorted(_SUPPORTED)}"
    )


def _download_state_dict(model_name: str, device: str) -> dict:

    if model_name in _HF_REPOS:
        from huggingface_hub import hf_hub_download

        repo_id = _HF_REPOS[model_name]
        log.info(f"Downloading pretrained weights from HuggingFace: {repo_id}")
        bin_path = hf_hub_download(repo_id=repo_id, filename="pytorch_model.bin")
        return torch.load(bin_path, map_location=device, weights_only=True)

    if model_name in _HUB_ENTRYPOINTS:
        entry = _HUB_ENTRYPOINTS[model_name]
        log.info(f"Downloading pretrained weights via torch.hub: {_HUB_REPO}:{entry}")
        pretrained = torch.hub.load(_HUB_REPO, entry, pretrained=True)
        return pretrained.state_dict()

    raise ValueError(f"Unknown model '{model_name}'. Available: {sorted(_SUPPORTED)}")


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def load_cifar10_model(
    model_name: str,
    checkpoint_dir: str | Path,
    device: str = "cpu",
) -> nn.Module:
    
    if model_name not in _SUPPORTED:
        raise ValueError(
            f"Unknown model '{model_name}'. Available: {sorted(_SUPPORTED)}"
        )

    ckpt_dir = Path(checkpoint_dir)
    ckpt_path = ckpt_dir / f"{model_name}_cifar10.pt"

    model = _build_architecture(model_name)

    if ckpt_path.exists():
        # ── fast path: local state dict (offline-safe) ───────────────────────
        log.info(f"Loading local checkpoint: {ckpt_path}")
        state_dict = torch.load(ckpt_path, map_location=device, weights_only=True)
    else:
        # ── first run: download published weights ────────────────────────────
        state_dict = _download_state_dict(model_name, device)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save(state_dict, ckpt_path)
        log.info(f"State dict cached -> {ckpt_path}")

    model.load_state_dict(state_dict)
    model.eval()
    model.to(device)
    return model


# ─────────────────────────────────────────────────────────────────────────────
# EuroSAT — fine-tuned ImageNet-pretrained backbones
# ─────────────────────────────────────────────────────────────────────────────
# EuroSAT has no published pretrained checkpoints (design §3.1): each model is
# produced by fine-tuning an ImageNet-pretrained backbone under one shared
# recipe (see experiments/phase1_whitebox/finetune_eurosat.py).

def build_eurosat_architecture(model_name: str, num_classes: int = 10) -> nn.Module:
    """
    Build an ImageNet-pretrained backbone with a fresh `num_classes`-way head,
    ready for fine-tuning on EuroSAT.
    """
    if model_name not in _EUROSAT_TIMM_NAMES:
        raise ValueError(
            f"Unknown model '{model_name}'. Available: {sorted(_EUROSAT_TIMM_NAMES)}"
        )
    timm_name = _EUROSAT_TIMM_NAMES[model_name]
    log.info(f"Building ImageNet-pretrained '{timm_name}' with a {num_classes}-way head")
    return timm.create_model(timm_name, pretrained=True, num_classes=num_classes)


# ── class manifests ──────────────────────────────────────────────────────────
# A checkpoint's output indices mean whatever ImageFolder's directory ordering
# meant at fine-tuning time. Nothing in the .pt file records that, so a model
# trained against one copy of EuroSAT and evaluated against a differently
# ordered copy scores ~0% with no error raised anywhere. The sidecar written
# here pins the ordering to the checkpoint so the mismatch becomes an exception
# instead of a plausible-looking table of zeros.


class ClassOrderMismatch(RuntimeError):
    """Raised when a checkpoint's training class order disagrees with the local dataset."""


def qualified_model_name(model_name: str, variant: str | None = None) -> str:
    """
    File-naming identity of a checkpoint: the base architecture name, plus a
    defence-variant suffix when one applies (e.g. 'resnet18_at_pgd'). Baseline
    checkpoints (variant=None) keep their original un-suffixed names, so
    nothing about the existing phase-1 artefacts moves.
    """
    return model_name if not variant else f"{model_name}_{variant}"


def class_manifest_path(model_name: str, checkpoint_dir: str | Path) -> Path:
    """Sidecar path for `model_name`'s class manifest."""
    return Path(checkpoint_dir) / f"{model_name}_eurosat.classes.json"


def write_class_manifest(
    model_name: str,
    checkpoint_dir: str | Path,
    classes: list[str],
    **extra,
) -> Path:
    """Write the class ordering (plus any provenance in `extra`) beside the checkpoint."""
    import json

    path = class_manifest_path(model_name, checkpoint_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "model":        model_name,
        "dataset":      "EuroSAT",
        "classes":      list(classes),
        "class_to_idx": {name: i for i, name in enumerate(classes)},
        **extra,
    }
    with open(path, "w") as f:
        json.dump(record, f, indent=2)
    return path


def read_class_manifest(model_name: str, checkpoint_dir: str | Path) -> dict | None:
    """Read the class manifest for `model_name`, or None if it doesn't exist."""
    import json

    path = class_manifest_path(model_name, checkpoint_dir)
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def load_eurosat_model(
    model_name: str,
    checkpoint_dir: str | Path,
    device: str = "cpu",
    expected_classes: list[str] | None = None,
    variant: str | None = None,
) -> nn.Module:
    """
    Load a fine-tuned EuroSAT checkpoint produced by finetune_eurosat.py, or —
    when `variant` is given (e.g. 'at_pgd') — an adversarially trained one
    produced by defences/adversarial_training.py.

    Unlike load_cifar10_model, this never downloads a substitute — there is
    no published EuroSAT checkpoint, so a missing file is a hard error.

    Args:
        expected_classes: the class ordering of the dataset this model is about
            to be evaluated against. When given, it's checked against the
            checkpoint's class manifest and a disagreement raises
            `ClassOrderMismatch` rather than producing meaningless metrics.
        variant: defence-variant suffix selecting a hardened checkpoint
            ('<model>_<variant>_eurosat.pt'). The architecture is still the
            base `model_name`; only the weights differ.
    """
    if model_name not in _EUROSAT_TIMM_NAMES:
        raise ValueError(
            f"Unknown model '{model_name}'. Available: {sorted(_EUROSAT_TIMM_NAMES)}"
        )

    qualified = qualified_model_name(model_name, variant)
    ckpt_path = Path(checkpoint_dir) / f"{qualified}_eurosat.pt"
    if not ckpt_path.exists():
        produce_cmd = (
            f"python defences/adversarial_training.py --model {model_name} --variant {variant}"
            if variant else
            f"python experiments/phase1_whitebox/finetune_eurosat.py --model {model_name}"
        )
        raise FileNotFoundError(
            f"No fine-tuned EuroSAT checkpoint at {ckpt_path}. Run '{produce_cmd}' first."
        )

    manifest = read_class_manifest(qualified, checkpoint_dir)
    if manifest is None:
        log.warning(
            f"No class manifest at {class_manifest_path(qualified, checkpoint_dir)} — this "
            f"checkpoint predates them, so its class ordering can't be verified against the "
            f"local dataset. Generate one on a machine with a verified full EuroSAT copy: "
            f"python experiments/phase1_whitebox/verify_environment.py --model {model_name} "
            f"--write-manifest"
        )
    elif expected_classes is not None and list(manifest["classes"]) != list(expected_classes):
        raise ClassOrderMismatch(
            f"'{model_name}' was fine-tuned against a different EuroSAT class ordering than the "
            f"dataset it's about to be evaluated on — every label would be renumbered and the "
            f"results would be meaningless.\n"
            f"  checkpoint ({len(manifest['classes'])} classes): {manifest['classes']}\n"
            f"  local data ({len(expected_classes)} classes): {list(expected_classes)}\n"
            f"Usually this means the local copy of EuroSAT is incomplete. Check it with: "
            f"python experiments/phase1_whitebox/verify_environment.py --model {model_name}"
        )

    log.info(f"Loading local checkpoint: {ckpt_path}")
    model = build_eurosat_architecture(model_name)  # architecture is variant-independent
    state_dict = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    model.to(device)
    return model
