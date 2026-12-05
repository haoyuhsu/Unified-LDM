"""Minimal torch.distributed helpers. Every script also runs as a single process without torchrun."""

from __future__ import annotations

import os
from typing import List, Sequence, Tuple

import numpy as np
import torch
import torch.distributed as dist


def setup_distributed() -> Tuple[int, int, torch.device]:
    """Initialize DDP when launched with torchrun. Returns (rank, world_size, device)."""
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank, world_size = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
        dist.init_process_group(backend="nccl")
        local_rank = int(os.environ.get("LOCAL_RANK", rank % torch.cuda.device_count()))
        torch.cuda.set_device(local_rank)
        return rank, world_size, torch.device("cuda", local_rank)
    return 0, 1, torch.device("cuda" if torch.cuda.is_available() else "cpu")


def cleanup_distributed() -> None:
    if dist.is_initialized():
        dist.destroy_process_group()


def is_main_process() -> bool:
    return not dist.is_initialized() or dist.get_rank() == 0


def shard_indices(total: int, rank: int, world_size: int) -> np.ndarray:
    """Contiguous share of range(total) for this rank."""
    return np.array_split(np.arange(total), world_size)[rank]


def gather_rows(local: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Concatenate per-rank [n_rank, D] tensors in rank order. The result is valid on every rank."""
    if not dist.is_initialized():
        return local.cpu()
    world_size = dist.get_world_size()
    count = torch.tensor([local.shape[0]], device=device)
    counts = [torch.zeros_like(count) for _ in range(world_size)]
    dist.all_gather(counts, count)
    counts = [int(c.item()) for c in counts]
    padded = torch.zeros(max(counts), local.shape[1], device=device, dtype=local.dtype)
    padded[: local.shape[0]] = local.to(device)
    gathered = [torch.zeros_like(padded) for _ in range(world_size)]
    dist.all_gather(gathered, padded)
    return torch.cat([g[:c].cpu() for g, c in zip(gathered, counts)])


def broadcast_scalars(values: Sequence[float], device: torch.device) -> List[float]:
    """Send rank-0 scalars to every rank."""
    t = torch.tensor([float(v) for v in values], dtype=torch.float64, device=device)
    if dist.is_initialized():
        dist.broadcast(t, src=0)
    return t.tolist()
