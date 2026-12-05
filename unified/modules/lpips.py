"""LPIPS perceptual loss with a VGG16 backbone, used for the reconstruction loss during training.

Adapted from taming-transformers (https://github.com/CompVis/taming-transformers).
"""

from __future__ import annotations

import fcntl
import os
from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models

LPIPS_URL = "https://heibox.uni-heidelberg.de/f/607503859c864bc1b30b/?dl=1"
CACHE_DIR = Path(os.environ.get("UNIFIED_CACHE_DIR", Path.home() / ".cache" / "unified"))


def _cached_download(url: str, path: Path) -> Path:
    """Download `url` to `path` once; safe when several training processes start together."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(f"{path}.lock", "a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            if not path.exists():
                torch.hub.download_url_to_file(url, str(path), progress=False)
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
    return path


class ScalingLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("shift", torch.tensor([-0.030, -0.088, -0.188])[None, :, None, None])
        self.register_buffer("scale", torch.tensor([0.458, 0.448, 0.450])[None, :, None, None])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.shift) / self.scale


class NetLinLayer(nn.Module):
    def __init__(self, in_channels: int):
        super().__init__()
        self.model = nn.Sequential(nn.Dropout(), nn.Conv2d(in_channels, 1, 1, bias=False))


class VGG16Features(nn.Module):
    def __init__(self):
        super().__init__()
        weights = models.VGG16_Weights.DEFAULT
        vgg_path = _cached_download(weights.url, CACHE_DIR / "vgg16.pth")
        vgg = models.vgg16()
        vgg.load_state_dict(torch.load(vgg_path, map_location="cpu"))
        features = vgg.features
        self.slice1 = nn.Sequential(*[features[i] for i in range(4)])
        self.slice2 = nn.Sequential(*[features[i] for i in range(4, 9)])
        self.slice3 = nn.Sequential(*[features[i] for i in range(9, 16)])
        self.slice4 = nn.Sequential(*[features[i] for i in range(16, 23)])
        self.slice5 = nn.Sequential(*[features[i] for i in range(23, 30)])

    def forward(self, x: torch.Tensor):
        outputs = []
        for block in (self.slice1, self.slice2, self.slice3, self.slice4, self.slice5):
            x = block(x)
            outputs.append(x)
        return outputs


def _normalize(x: torch.Tensor, eps: float = 1e-10) -> torch.Tensor:
    return x / (torch.sqrt(torch.sum(x**2, dim=1, keepdim=True)) + eps)


class LPIPS(nn.Module):
    """LPIPS distance with frozen weights. forward(input, target) returns the mean over the batch.

    Note: the scaling layer was designed for inputs in [-1, 1]. The training code of this
    repository passes images in [0, 1], which is how the released checkpoints were trained.
    """

    def __init__(self):
        super().__init__()
        self.scaling_layer = ScalingLayer()
        self.net = VGG16Features()
        self.lin0 = NetLinLayer(64)
        self.lin1 = NetLinLayer(128)
        self.lin2 = NetLinLayer(256)
        self.lin3 = NetLinLayer(512)
        self.lin4 = NetLinLayer(512)
        lin_path = _cached_download(LPIPS_URL, CACHE_DIR / "lpips_vgg.pth")
        # The file holds only the linear heads (lin0-lin4); the VGG features are loaded above.
        self.load_state_dict(torch.load(lin_path, map_location="cpu"), strict=False)
        self.requires_grad_(False)

    def forward(self, input: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        feats_in = self.net(self.scaling_layer(input))
        feats_tgt = self.net(self.scaling_layer(target))
        value = torch.zeros(1, device=input.device)
        for feat_in, feat_tgt, lin in zip(feats_in, feats_tgt, (self.lin0, self.lin1, self.lin2, self.lin3, self.lin4)):
            diff = (_normalize(feat_in) - _normalize(feat_tgt)) ** 2
            value = value + lin.model(diff).mean([2, 3], keepdim=True)
        return value.mean()
