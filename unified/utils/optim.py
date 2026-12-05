"""Optimizers (Muon for weight matrices, AdamW for the rest), LR schedule and EMA."""

from __future__ import annotations

import math
from typing import Dict, Optional

import torch
import torch.nn as nn
from torch.optim.lr_scheduler import LambdaLR

# Learning rates in the configs are given for this batch size and scaled linearly above it.
LR_REFERENCE_BATCH_SIZE = 384


def lr_scale(total_batch_size: int) -> float:
    return max(1.0, total_batch_size / LR_REFERENCE_BATCH_SIZE)


def build_optimizers(model: nn.Module, optimizer_cfg: dict, total_batch_size: int) -> Dict[str, torch.optim.Optimizer]:
    """Return {"muon", "adamw"} optimizers over the model's two parameter groups."""
    assert hasattr(torch.optim, "Muon"), "this PyTorch build has no torch.optim.Muon (the code is tested with torch 2.10)"
    lr = float(optimizer_cfg["lr"]) * lr_scale(total_batch_size)
    weight_decay = float(optimizer_cfg.get("weight_decay", 0.0))
    muon_params, adamw_params = model.optimizer_param_groups()
    return {
        "muon": torch.optim.Muon(
            muon_params, lr=lr, momentum=0.95, weight_decay=weight_decay, eps=1e-6,
            adjust_lr_fn="match_rms_adamw",
        ),
        "adamw": torch.optim.AdamW(
            adamw_params, lr=lr, betas=tuple(optimizer_cfg.get("betas", (0.9, 0.999))),
            weight_decay=weight_decay, eps=1e-6, fused=True,
        ),
    }


def build_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    warmup_steps: int,
    decay_start: Optional[int] = None,
    decay_end: Optional[int] = None,
    min_lr_ratio: float = 1.0,
) -> LambdaLR:
    """Linear warmup, constant, cosine decay to min_lr_ratio * lr between decay_start and decay_end, constant."""
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return step / warmup_steps
        if decay_start is None or step < decay_start:
            return 1.0
        if step < decay_end:
            progress = (step - decay_start) / (decay_end - decay_start)
            return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio

    return LambdaLR(optimizer, lr_lambda=lr_lambda)


@torch.no_grad()
def update_ema(ema: nn.Module, model: nn.Module, decay: float) -> None:
    for ema_param, param in zip(ema.parameters(), model.parameters()):
        if param.requires_grad:
            ema_param.mul_(decay).add_(param.detach(), alpha=1 - decay)
