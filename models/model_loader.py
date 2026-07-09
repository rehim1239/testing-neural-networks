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


def load_eurosat_model(
    model_name: str,
    checkpoint_dir: str | Path,
    device: str = "cpu",
) -> nn.Module:
    """
    Load a fine-tuned EuroSAT checkpoint produced by finetune_eurosat.py.

    Unlike load_cifar10_model, this never downloads a substitute — there is
    no published EuroSAT checkpoint, so a missing file is a hard error.
    """
    if model_name not in _EUROSAT_TIMM_NAMES:
        raise ValueError(
            f"Unknown model '{model_name}'. Available: {sorted(_EUROSAT_TIMM_NAMES)}"
        )

    ckpt_path = Path(checkpoint_dir) / f"{model_name}_eurosat.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"No fine-tuned EuroSAT checkpoint at {ckpt_path}. Run "
            f"'python experiments/phase1_whitebox/finetune_eurosat.py --model {model_name}' first."
        )

    log.info(f"Loading local checkpoint: {ckpt_path}")
    model = build_eurosat_architecture(model_name)
    state_dict = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    model.to(device)
    return model
