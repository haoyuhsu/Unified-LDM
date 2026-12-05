#!/usr/bin/env python
"""Train class-conditional UNIFIED on ImageNet-1K.

    torchrun --nproc_per_node=8 train_imagenet.py \
        --config configs/imagenet_unified_b.yaml \
        --data-path /path/to/imagenet/train \
        --output-dir results/imagenet_unified_b

Resume with `--resume results/imagenet_unified_b/checkpoints/last.pt`. Trailing `key=value`
arguments override config entries, e.g. `training.grad_accum_steps=4` when using 4 GPUs.
"""

from __future__ import annotations

import argparse
import time
from collections import defaultdict
from copy import deepcopy
from pathlib import Path

import torch
from omegaconf import OmegaConf
from torch.nn.parallel import DistributedDataParallel as DDP

from unified.data.imagenet import build_imagenet_loader
from unified.engine.eval_imagenet import DEFAULT_FID_STATS, DEFAULT_INCEPTION_WEIGHTS, evaluate_gfid
from unified.engine.train import configure_backends, forward_backward, optimizer_step
from unified.models import build_model
from unified.modules.lpips import LPIPS
from unified.utils.checkpoint import load_checkpoint, save_checkpoint, unwrap
from unified.utils.config import load_config
from unified.utils.distributed import cleanup_distributed, setup_distributed
from unified.utils.logging import init_wandb, log_metrics, setup_logging
from unified.utils.optim import build_lr_scheduler, build_optimizers, lr_scale


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--data-path", required=True, help="ImageNet training set in ImageFolder layout")
    parser.add_argument("--output-dir", default="results/imagenet_unified_b")
    parser.add_argument("--resume", default=None, help="training checkpoint (.pt) to resume from")
    parser.add_argument("--fid-stats", default=DEFAULT_FID_STATS)
    parser.add_argument("--inception-weights", default=DEFAULT_INCEPTION_WEIGHTS)
    parser.add_argument("--wandb", action="store_true", help="log to Weights & Biases")
    parser.add_argument("--wandb-project", default="Unified-LDM")
    args, overrides = parser.parse_known_args()
    args.overrides = overrides
    return args


def main() -> None:
    args = parse_args()
    configure_backends()
    rank, world_size, device = setup_distributed()
    cfg = load_config(args.config, args.overrides)
    model_cfg, training_cfg = cfg["model"], cfg["training"]
    eval_cfg = dict(training_cfg.get("eval", {}))
    eval_every = int(eval_cfg.get("every_epochs", 0))
    if eval_every > 0:
        for path in (args.fid_stats, args.inception_weights):
            assert Path(path).is_file(), f"{path} not found; run scripts/download_fid_stats.sh"

    output_dir = Path(args.output_dir)
    checkpoint_dir = output_dir / "checkpoints"
    logger = setup_logging(output_dir)
    if rank == 0:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        OmegaConf.save(OmegaConf.create(cfg), output_dir / "config.yaml")
    if args.wandb:
        init_wandb(args.wandb_project, output_dir.name, cfg)

    grad_accum = int(training_cfg.get("grad_accum_steps", 1))
    total_batch_size = int(training_cfg["total_batch_size"])
    assert total_batch_size % (world_size * grad_accum) == 0, (
        f"total_batch_size={total_batch_size} is not divisible by {world_size} GPUs x {grad_accum} accumulation steps"
    )
    batch_size = total_batch_size // (world_size * grad_accum)
    seed = int(training_cfg.get("seed", 0)) * world_size + rank
    torch.manual_seed(seed)

    model = build_model(model_cfg).to(device)
    optimizers = build_optimizers(model, training_cfg["optimizer"], total_batch_size)
    if torch.distributed.is_initialized():
        model = DDP(model, device_ids=[device.index])  # also copies rank 0's initial weights to every rank
    ema = deepcopy(unwrap(model)).eval().requires_grad_(False)
    lpips = LPIPS().to(device)  # stays in train mode: the dropout of its linear heads is active, as in the paper's runs

    loader, sampler = build_imagenet_loader(
        args.data_path, model_cfg["image_size"], batch_size, int(training_cfg.get("num_workers", 8)), rank, world_size,
    )
    num_classes = len(loader.dataset.classes)
    assert num_classes == model_cfg["num_classes"], (
        f"{args.data_path} has {num_classes} classes but model.num_classes={model_cfg['num_classes']}"
    )
    steps_per_epoch = len(loader) // grad_accum
    schedule_cfg, optimizer_cfg = training_cfg["lr_schedule"], training_cfg["optimizer"]
    schedulers = {
        name: build_lr_scheduler(
            optimizer,
            warmup_steps=round(schedule_cfg["warmup_epochs"] * steps_per_epoch),
            decay_start=round(schedule_cfg["decay_start_epoch"] * steps_per_epoch),
            decay_end=round(schedule_cfg["decay_end_epoch"] * steps_per_epoch),
            min_lr_ratio=float(optimizer_cfg["min_lr"]) / float(optimizer_cfg["lr"]),
        )
        for name, optimizer in optimizers.items()
    }

    start_epoch, step = 0, 0
    if args.resume:
        start_epoch, step = load_checkpoint(args.resume, model, ema, optimizers, schedulers)
        logger.info(f"Resumed from {args.resume}: epoch {start_epoch}, step {step}")

    num_epochs = int(training_cfg["epochs"])
    num_params = sum(p.numel() for p in unwrap(model).parameters() if p.requires_grad)
    logger.info(f"Trainable parameters: {num_params / 1e6:.1f}M")
    logger.info(f"Batch {total_batch_size} = {world_size} GPUs x {batch_size} x {grad_accum} accumulation steps; "
                f"lr x{lr_scale(total_batch_size):.3f}; {steps_per_epoch} optimizer steps per epoch")

    log_interval = int(training_cfg.get("log_interval", 20))
    save_epochs = set(training_cfg.get("save_epochs", []))
    for epoch in range(start_epoch, num_epochs):
        sampler.set_epoch(epoch)
        model.train()
        epoch_start = time.time()
        sums = defaultdict(float)
        for i, (images, labels) in enumerate(loader):
            if i >= steps_per_epoch * grad_accum:
                break
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            is_step = (i + 1) % grad_accum == 0
            losses = forward_backward(model, lpips, images, (labels,), training_cfg, sync_gradients=is_step)
            for key, value in losses.items():
                sums[key] += float(value) / grad_accum
            if not is_step:
                continue

            grad_norm = optimizer_step(model, ema, optimizers, schedulers, training_cfg)
            step += 1
            if rank == 0 and step % log_interval == 0:
                stats = dict(sums, grad_norm=grad_norm, lr=optimizers["adamw"].param_groups[0]["lr"],
                             epoch=epoch + (i + 1) / len(loader))
                logger.info(f"[epoch {epoch} step {step}] " + ", ".join(f"{k}: {v:.4g}" for k, v in stats.items()))
                log_metrics(stats, step)
            sums.clear()

        done = epoch + 1
        logger.info(f"Epoch {done} finished in {(time.time() - epoch_start) / 60:.1f} min")
        if rank == 0:
            save_checkpoint(checkpoint_dir / "last.pt", step, done, model, ema, optimizers, schedulers)
            if done in save_epochs:
                save_checkpoint(checkpoint_dir / f"epoch_{done:04d}.pt", step, done, model, ema, optimizers, schedulers)

        if eval_every > 0 and done % eval_every == 0:
            metrics = evaluate_gfid(
                ema, device, rank, world_size,
                fid_stats=args.fid_stats, inception_weights=args.inception_weights,
                num_images=int(eval_cfg.get("num_images", 50000)), batch_size=int(eval_cfg.get("batch_size", 125)),
                cfg_scale=float(eval_cfg.get("cfg_scale", 2.0)), cfg_interval=tuple(eval_cfg.get("cfg_interval", (0.1, 1.0))),
            )
            logger.info(f"[epoch {done}] gFID {metrics['fid']:.4f}, IS {metrics['is_mean']:.2f}")
            log_metrics({f"eval/{k}": v for k, v in metrics.items()}, step)

    cleanup_distributed()


if __name__ == "__main__":
    main()
