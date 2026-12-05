"""Training-step helpers shared by the ImageNet and text-to-image training scripts."""

from __future__ import annotations

from contextlib import nullcontext
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from unified.utils.checkpoint import unwrap
from unified.utils.optim import update_ema


def configure_backends() -> None:
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


def autocast_context(precision: str):
    assert precision in ("bf16", "fp32"), f"Unknown precision '{precision}'"
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=precision == "bf16")


def forward_backward(
    model: nn.Module,
    lpips: nn.Module,
    images: torch.Tensor,
    condition: Tuple[torch.Tensor, ...],
    training_cfg: dict,
    sync_gradients: bool,
) -> Dict[str, torch.Tensor]:
    """One micro-batch: forward, total loss, backward (scaled by 1 / grad_accum_steps).

    total = L1(recon, images) + perceptual_weight * LPIPS + flow_weight * flow-matching loss.
    Images and reconstructions are in [0, 1] for both L1 and LPIPS. The flow-matching loss is a sum
    over the model's `flow_steps` draws, not their mean.
    With sync_gradients=False the DDP gradient all-reduce is skipped (accumulation micro-batches).
    Returns the detached loss terms.
    """
    grad_accum = int(training_cfg.get("grad_accum_steps", 1))
    skip_sync = not sync_gradients and hasattr(model, "no_sync")
    with model.no_sync() if skip_sync else nullcontext():
        with autocast_context(training_cfg.get("precision", "bf16")):
            out = model(images, *condition)
            l1 = F.l1_loss(out["recon"], images)
            perceptual = lpips(images, out["recon"])
            total = (
                l1
                + float(training_cfg.get("perceptual_weight", 1.0)) * perceptual
                + float(training_cfg.get("flow_weight", 1.0)) * out["flow_loss"]
            )
        (total / grad_accum).backward()
    return {
        "loss/total": total.detach(),
        "loss/l1": l1.detach(),
        "loss/lpips": perceptual.detach(),
        "loss/flow": out["flow_loss"].detach(),
    }


def optimizer_step(model, ema, optimizers, schedulers, training_cfg: dict) -> float:
    """Clip gradients, step both optimizers and schedulers, update the EMA. Returns the gradient norm."""
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float(training_cfg.get("clip_grad", 3.0)))
    for optimizer in optimizers.values():
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    for scheduler in schedulers.values():
        scheduler.step()
    update_ema(ema, unwrap(model), float(training_cfg.get("ema_decay", 0.9978)))
    return float(grad_norm)
