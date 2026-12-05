"""FID and Inception Score from in-memory Inception features (torch-fidelity InceptionV3)."""

from __future__ import annotations

from typing import Tuple

import numpy as np
import scipy.linalg
import torch
import torch.nn.functional as F
from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3


def load_inception(weights_path: str, device: torch.device) -> torch.nn.Module:
    """InceptionV3 returning pool3 features (2048-d, for FID) and logits (1008-d, for IS)."""
    return FeatureExtractorInceptionV3(
        name="inception-v3-compat",
        features_list=["2048", "logits_unbiased"],
        feature_extractor_weights_path=weights_path,
    ).to(device).eval()


@torch.no_grad()
def inception_features(images: torch.Tensor, inception: torch.nn.Module) -> Tuple[torch.Tensor, torch.Tensor]:
    """images: [B, 3, H, W] in [0, 1]. Returns (pool3 [B, 2048], logits [B, 1008]) on CPU."""
    images = (images * 255).clamp(0, 255).to(torch.uint8)
    pool3, logits = inception(images)
    return pool3.cpu(), logits.cpu()


def frechet_distance(mu1: np.ndarray, sigma1: np.ndarray, mu2: np.ndarray, sigma2: np.ndarray) -> float:
    diff = mu1 - mu2
    covmean, _ = scipy.linalg.sqrtm(sigma1 @ sigma2, disp=False)
    if not np.isfinite(covmean).all():
        offset = np.eye(sigma1.shape[0]) * 1e-6
        covmean = scipy.linalg.sqrtm((sigma1 + offset) @ (sigma2 + offset))
    covmean = covmean.real
    return float(diff @ diff + np.trace(sigma1) + np.trace(sigma2) - 2 * np.trace(covmean))


def compute_fid(pool3: torch.Tensor, stats_path: str) -> float:
    """FID between features [N, 2048] and reference statistics (.npz with `mu` and `sigma`)."""
    ref = np.load(stats_path)
    feats = pool3.numpy().astype(np.float64)
    return frechet_distance(np.mean(feats, axis=0), np.cov(feats, rowvar=False), ref["mu"], ref["sigma"])


def compute_inception_score(logits: torch.Tensor, num_splits: int = 10) -> Tuple[float, float]:
    """Inception Score (mean, std over splits) from logits [N, 1008]."""
    probs = F.softmax(logits[:, :1000].float(), dim=1).numpy()
    split_size = probs.shape[0] // num_splits
    scores = []
    for i in range(num_splits):
        part = probs[i * split_size: (i + 1) * split_size]
        marginal = np.mean(part, axis=0, keepdims=True)
        kl = np.sum(part * (np.log(part + 1e-10) - np.log(marginal + 1e-10)), axis=1)
        scores.append(np.exp(np.mean(kl)))
    return float(np.mean(scores)), float(np.std(scores))
