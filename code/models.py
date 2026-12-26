"""
models.py — Model construction for the MedMNIST benchmark.

Supported architectures (--model argument):
  resnet18    — ResNet-18 (default, fast, ~11M params)
  resnet50    — ResNet-50 (deeper residual, ~25M params)
  efficientnet— EfficientNet-B0 (compound-scaled CNN, ~5M params)
  convnext    — ConvNeXt-T (transformer-inspired CNN, ~28M params, upsamples 28→224)
  maxvit      — MaxViT-T (multi-axis transformer, ~31M params, upsamples 28→224)
  swin        — Swin-T (local window transformer, ~28M params, upsamples 28→224)
  vit         — ViT-B/16 (global attention, ~86M params, upsamples 28→224)
  pvt         — PVT-v2-B2 (pyramid vision transformer, ~25M params, upsamples 28→224)
  twins       — Twins-SVT-S (spatially sep. self-attention, ~24M params, upsamples 28→224)

All 224-requiring models apply a bilinear upsample internally;
the data pipeline does not need to change.

Parameter ladder (smallest → largest):
  EfficientNet-B0 (5M) < ResNet-18 (11M) < ResNet-50 (25M)
  < Twins-SVT-S (24M) ≈ PVT-v2-B2 (25M) ≈ ConvNeXt-T (28M) ≈ Swin-T (28M)
  < MaxViT-T (31M) << ViT-B/16 (86M)
"""

import torch
import torch.nn as nn
import torchvision.models as models


SUPPORTED_MODELS = ["resnet18", "resnet50", "efficientnet", "convnext", "maxvit", "swin", "vit",
                    "pvt", "twins"]


class _ResizeWrapper(nn.Module):
    """Upsample spatial dims to target_size before the backbone forward pass."""
    def __init__(self, backbone: nn.Module, target_size: int = 224):
        super().__init__()
        self.up       = nn.Upsample(size=target_size, mode="bilinear",
                                    align_corners=False)
        self.backbone = backbone

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(self.up(x))


class _NormalizeWrapper(nn.Module):
    """Normalise raw [0,1] inputs before the wrapped module's forward pass.

    Keeps normalisation inside the model (not the data loader) so that
    eps/corruption severities applied to the loader's output operate in true
    raw-pixel space, matching the original PGD/FGSM convention, rather than
    an arbitrary, dataset-dependent normalised space.
    """
    def __init__(self, inner: nn.Module, mean, std):
        super().__init__()
        self.inner = inner
        self.register_buffer("mean", torch.tensor(mean).view(1, -1, 1, 1))
        self.register_buffer("std",  torch.tensor(std).view(1, -1, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.inner((x - self.mean) / self.std)


def build_model(model_name: str, num_classes: int, device, mean, std) -> nn.Module:
    """Return a model with output head sized to num_classes, trained from scratch.

    mean/std: per-dataset normalisation stats (from DATASET_INFO), applied
    inside the model via _NormalizeWrapper so callers pass raw [0,1] tensors.
    """
    name = model_name.lower()

    if name == "resnet18":
        m = models.resnet18(weights=None)
        m.fc = nn.Linear(m.fc.in_features, num_classes)

    elif name == "resnet50":
        m = models.resnet50(weights=None)
        m.fc = nn.Linear(m.fc.in_features, num_classes)

    elif name == "efficientnet":
        m = models.efficientnet_b0(weights=None)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_classes)

    elif name == "convnext":
        # ConvNeXt-T: 28M params, transformer-inspired pure-CNN design.
        # Hierarchical like ResNet but with depthwise conv + larger kernels (7×7).
        # Requires 224×224 (downsampling stages collapse below ~64×64 input).
        base = models.convnext_tiny(weights=None)
        base.classifier[-1] = nn.Linear(base.classifier[-1].in_features, num_classes)
        m = _ResizeWrapper(base, target_size=224)

    elif name == "maxvit":
        # MaxViT-T: 31M params, multi-axis vision transformer.
        # Combines local 8×8 window attention with global grid attention —
        # bridging Swin's local efficiency and ViT's global receptive field.
        # Requires 224×224 input.
        base = models.maxvit_t(weights=None)
        base.classifier[-1] = nn.Linear(base.classifier[-1].in_features, num_classes)
        m = _ResizeWrapper(base, target_size=224)

    elif name == "vit":
        base = models.vit_b_16(weights=None)
        base.heads.head = nn.Linear(base.heads.head.in_features, num_classes)
        m = _ResizeWrapper(base, target_size=224)

    elif name == "swin":
        # Swin-T: 28M params, local 7×7 window attention — much more stable
        # than ViT-B/16 from scratch on small datasets. Weight perturbations
        # (SAM/ASAM-WP) affect only 49 tokens per window, not all 196.
        base = models.swin_t(weights=None)
        base.head = nn.Linear(base.head.in_features, num_classes)
        m = _ResizeWrapper(base, target_size=224)

    elif name == "pvt":
        # PVT-v2-B2: 25.4M params, pyramid vision transformer with overlapping
        # patch embedding and depth-wise convolution in feed-forward layers.
        # More efficient than ViT due to spatial-reduction attention; outperforms
        # Swin on dense tasks thanks to its multi-scale feature pyramid.
        import timm
        base = timm.create_model("pvt_v2_b2", pretrained=False, num_classes=num_classes)
        m = _ResizeWrapper(base, target_size=224)

    elif name == "twins":
        # Twins-SVT-S: 24.1M params, spatially separable self-attention.
        # Alternates between locally-grouped attention (LGA, within 7×7 windows)
        # and global sub-sampled attention (GSA, on a coarse grid) — combining
        # the locality of Swin with global context at low cost.
        import timm
        base = timm.create_model("twins_svt_small", pretrained=False, num_classes=num_classes)
        m = _ResizeWrapper(base, target_size=224)

    else:
        raise ValueError(f"Unknown model '{model_name}'. Choose from: {SUPPORTED_MODELS}")

    m = _NormalizeWrapper(m, mean, std)
    return m.to(device)
