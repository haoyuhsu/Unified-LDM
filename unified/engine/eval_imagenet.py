"""gFID / Inception Score of a class-conditional model on ImageNet 256x256."""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
import torch
from tqdm import tqdm

from unified.utils.distributed import broadcast_scalars, gather_rows, is_main_process, shard_indices
from unified.utils.fid import compute_fid, compute_inception_score, inception_features, load_inception

DEFAULT_INCEPTION_WEIGHTS = "weights/fid/weights-inception-2015-12-05-6726825d.pth"
DEFAULT_FID_STATS = "weights/fid/jit_in256_stats.npz"


@torch.no_grad()
def evaluate_gfid(
    model: torch.nn.Module,
    device: torch.device,
    rank: int,
    world_size: int,
    fid_stats: str = DEFAULT_FID_STATS,
    inception_weights: str = DEFAULT_INCEPTION_WEIGHTS,
    num_images: int = 50000,
    batch_size: int = 125,
    cfg_scale: float = 2.0,
    cfg_interval: Sequence[float] = (0.1, 1.0),
    method: str = "dopri5",
    num_steps: int = 50,
) -> Dict[str, float]:
    """Generate `num_images` class-balanced samples across all ranks and score them.

    Returns {"fid", "is_mean", "is_std"}, identical on every rank.
    """
    num_classes = model.num_classes
    num_images = (num_images // num_classes) * num_classes
    all_labels = np.tile(np.arange(num_classes), num_images // num_classes)
    labels = all_labels[shard_indices(num_images, rank, world_size)]

    inception = load_inception(inception_weights, device)
    features = []
    starts = range(0, len(labels), batch_size)
    for start in tqdm(starts, desc=f"gFID cfg={cfg_scale}", disable=not is_main_process()):
        y = torch.tensor(labels[start: start + batch_size], dtype=torch.long, device=device)
        images = model.generate(y, cfg_scale=cfg_scale, cfg_interval=cfg_interval, method=method, num_steps=num_steps)
        features.append(inception_features(images, inception))

    pool3 = gather_rows(torch.cat([f[0] for f in features]), device)
    logits = gather_rows(torch.cat([f[1] for f in features]), device)
    fid = is_mean = is_std = 0.0
    if rank == 0:
        fid = compute_fid(pool3, fid_stats)
        is_mean, is_std = compute_inception_score(logits)
    fid, is_mean, is_std = broadcast_scalars([fid, is_mean, is_std], device)
    del inception
    torch.cuda.empty_cache()
    return {"fid": fid, "is_mean": is_mean, "is_std": is_std}
