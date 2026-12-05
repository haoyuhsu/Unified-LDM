"""Weights and training-checkpoint I/O.

Two file kinds are used:
  *.safetensors  model weights only (the released checkpoints)
  *.pt           training checkpoint: {"step", "epoch", "model", "ema", "optimizer", "scheduler"}
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn as nn
from safetensors.torch import load_file

logger = logging.getLogger(__name__)


def unwrap(model: nn.Module) -> nn.Module:
    """Return the underlying module of a DistributedDataParallel wrapper."""
    return model.module if hasattr(model, "module") else model


def load_weights(model: nn.Module, path: str | Path, use_ema: bool = True) -> None:
    """Strictly load model weights from a .safetensors file or a training checkpoint (.pt)."""
    path = Path(path)
    if path.suffix == ".safetensors":
        state = load_file(str(path))
    else:
        state = torch.load(path, map_location="cpu")["ema" if use_ema else "model"]
    unwrap(model).load_state_dict(state, strict=True)


def save_checkpoint(
    path: str | Path,
    step: int,
    epoch: int,
    model: nn.Module,
    ema: nn.Module,
    optimizers: Dict[str, torch.optim.Optimizer],
    schedulers: Dict[str, torch.optim.lr_scheduler.LRScheduler],
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "step": step,
        "epoch": epoch,
        "model": unwrap(model).state_dict(),
        "ema": ema.state_dict(),
        "optimizer": {name: opt.state_dict() for name, opt in optimizers.items()},
        "scheduler": {name: sched.state_dict() for name, sched in schedulers.items()},
    }, path)


def load_checkpoint(
    path: str | Path,
    model: nn.Module,
    ema: nn.Module,
    optimizers: Dict[str, torch.optim.Optimizer],
    schedulers: Dict[str, torch.optim.lr_scheduler.LRScheduler],
) -> Tuple[int, int]:
    """Restore the full training state. Returns (epoch, step)."""
    ckpt = torch.load(path, map_location="cpu")
    unwrap(model).load_state_dict(ckpt["model"], strict=True)
    ema.load_state_dict(ckpt["ema"], strict=True)
    for name, opt in optimizers.items():
        opt.load_state_dict(ckpt["optimizer"][name])
    for name, sched in schedulers.items():
        sched.load_state_dict(ckpt["scheduler"][name])
    return int(ckpt["epoch"]), int(ckpt["step"])


def prune_checkpoints(checkpoint_dir: str | Path, max_keep: int) -> None:
    """Keep the newest `max_keep` rolling checkpoints (`<step>.pt`); named checkpoints are untouched."""
    if max_keep <= 0:
        return
    rolling = sorted(
        (p for p in Path(checkpoint_dir).glob("*.pt") if p.stem.isdigit()), key=lambda p: int(p.stem),
    )
    for path in rolling[:-max_keep]:
        path.unlink(missing_ok=True)
        logger.info(f"Removed old checkpoint {path}")
