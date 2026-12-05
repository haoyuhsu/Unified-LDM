#!/usr/bin/env python
"""Train text-to-image UNIFIED on image-caption tar shards.

    torchrun --nproc_per_node=8 train_t2i.py \
        --config configs/t2i_unified_b_256.yaml \
        --output-dir results/t2i_unified_b_256 \
        data.root=/path/to/blip3o-256

Resume with `--resume <output-dir>/checkpoints/<step>.pt`. `--init-from <weights>` starts a new run
(fresh optimizer and schedule) from existing weights, e.g. for the 512x512 stage. Trailing
`key=value` arguments override config entries.
"""

from __future__ import annotations

import argparse
import time
from collections import defaultdict
from copy import deepcopy
from pathlib import Path

import torch
from omegaconf import OmegaConf
from PIL import Image
from torch.nn.parallel import DistributedDataParallel as DDP
from torchvision.utils import make_grid

from unified.data.t2i import build_t2i_loader
from unified.engine.eval_t2i import generate_for_prompts
from unified.engine.train import configure_backends, forward_backward, optimizer_step
from unified.models import build_model
from unified.modules.lpips import LPIPS
from unified.modules.text import FrozenTextEncoder
from unified.utils.checkpoint import load_checkpoint, load_weights, prune_checkpoints, save_checkpoint, unwrap
from unified.utils.config import load_config
from unified.utils.distributed import cleanup_distributed, setup_distributed
from unified.utils.logging import init_wandb, log_images, log_metrics, setup_logging
from unified.utils.optim import build_lr_scheduler, build_optimizers, lr_scale

SAMPLE_PROMPTS = [
    "a photo of a red apple to the left of a green bowl",
    "a corgi wearing sunglasses on a beach at sunset",
    "an astronaut riding a horse, oil painting",
    "a bowl of ramen with a soft-boiled egg, top-down photo",
    "two cats sleeping on a blue sofa",
    "a futuristic city skyline at night with neon lights",
    "a watercolor painting of a lighthouse on a cliff",
    "a wooden table with three yellow cups",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-dir", default="results/t2i_unified_b_256")
    parser.add_argument("--resume", default=None, help="training checkpoint (.pt) to resume from")
    parser.add_argument("--init-from", default=None, help="weights (.safetensors, or .pt EMA weights) to start from")
    parser.add_argument("--wandb", action="store_true", help="log to Weights & Biases")
    parser.add_argument("--wandb-project", default="Unified-LDM")
    args, overrides = parser.parse_known_args()
    args.overrides = overrides
    return args


def save_sample_grid(ema, text_encoder, sample_cfg: dict, step: int, device, sample_dir: Path) -> None:
    images = generate_for_prompts(
        ema, text_encoder, SAMPLE_PROMPTS, list(range(len(SAMPLE_PROMPTS))), device,
        batch_size=len(SAMPLE_PROMPTS), cfg_scale=float(sample_cfg.get("cfg_scale", 4.0)),
        num_steps=int(sample_cfg.get("num_steps", 50)), autocast_dtype=torch.bfloat16,
    )
    grid = make_grid(images.permute(0, 3, 1, 2), nrow=4, padding=2)
    sample_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(grid.permute(1, 2, 0).numpy()).save(sample_dir / f"step_{step:07d}.png")
    log_images("samples", grid.float() / 255.0, step, caption=" | ".join(SAMPLE_PROMPTS))


def main() -> None:
    args = parse_args()
    assert not (args.resume and args.init_from), "use either --resume or --init-from"
    configure_backends()
    rank, world_size, device = setup_distributed()
    cfg = load_config(args.config, args.overrides)
    model_cfg, training_cfg = cfg["model"], cfg["training"]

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
    seed = int(training_cfg.get("seed", 0))
    torch.manual_seed(seed * world_size + rank)

    model = build_model(model_cfg).to(device)
    if args.init_from:
        load_weights(model, args.init_from)
        logger.info(f"Initialized the model from {args.init_from}")
    optimizers = build_optimizers(model, training_cfg["optimizer"], total_batch_size)
    if torch.distributed.is_initialized():
        model = DDP(model, device_ids=[device.index])  # also copies rank 0's initial weights to every rank
    ema = deepcopy(unwrap(model)).eval().requires_grad_(False)
    lpips = LPIPS().to(device)  # stays in train mode: the dropout of its linear heads is active, as in the paper's runs
    text_encoder = FrozenTextEncoder(device=device, **cfg["text_encoder"])
    assert text_encoder.hidden_size == model_cfg["text"]["text_dim"], (
        f"text encoder width {text_encoder.hidden_size} != model.text.text_dim {model_cfg['text']['text_dim']}"
    )

    schedule_cfg, optimizer_cfg = training_cfg["lr_schedule"], training_cfg["optimizer"]
    schedulers = {
        name: build_lr_scheduler(
            optimizer,
            warmup_steps=int(schedule_cfg["warmup_steps"]),
            decay_start=schedule_cfg.get("decay_start_step"),
            decay_end=schedule_cfg.get("decay_end_step"),
            min_lr_ratio=float(optimizer_cfg["min_lr"]) / float(optimizer_cfg["lr"]),
        )
        for name, optimizer in optimizers.items()
    }

    step = 0
    if args.resume:
        _, step = load_checkpoint(args.resume, model, ema, optimizers, schedulers)
        logger.info(f"Resumed from {args.resume} at step {step}")

    # The data seed is offset by the step so that a resumed run does not replay the same stream.
    loader = build_t2i_loader(cfg["data"], model_cfg["image_size"], batch_size, rank, world_size, seed=seed + step)
    data_iter = iter(loader)

    total_steps = int(training_cfg["total_steps"])
    num_params = sum(p.numel() for p in unwrap(model).parameters() if p.requires_grad)
    logger.info(f"Trainable parameters: {num_params / 1e6:.1f}M (+ frozen text encoder)")
    logger.info(f"Batch {total_batch_size} = {world_size} GPUs x {batch_size} x {grad_accum} accumulation steps; "
                f"lr x{lr_scale(total_batch_size):.3f}; training to step {total_steps}")

    log_interval = int(training_cfg.get("log_interval", 20))
    checkpoint_interval = int(training_cfg.get("checkpoint_interval", 2000))
    max_keep = int(training_cfg.get("max_keep_checkpoints", 3))
    save_steps = set(training_cfg.get("save_steps", [])) | {total_steps}
    sample_cfg = dict(training_cfg.get("sample", {}))
    sample_every = int(sample_cfg.get("every_steps", 0))

    model.train()
    while step < total_steps:
        step_start = time.time()
        sums = defaultdict(float)
        for micro in range(grad_accum):
            images, captions = next(data_iter)
            images = images.to(device, non_blocking=True)
            text_feats, text_mask = text_encoder(captions)
            losses = forward_backward(
                model, lpips, images, (text_feats, text_mask), training_cfg, sync_gradients=micro == grad_accum - 1,
            )
            for key, value in losses.items():
                sums[key] += float(value) / grad_accum
        grad_norm = optimizer_step(model, ema, optimizers, schedulers, training_cfg)
        step += 1

        if rank == 0 and step % log_interval == 0:
            stats = dict(sums, grad_norm=grad_norm, lr=optimizers["adamw"].param_groups[0]["lr"],
                         sec_per_step=time.time() - step_start)
            logger.info(f"[step {step}/{total_steps}] " + ", ".join(f"{k}: {v:.4g}" for k, v in stats.items()))
            log_metrics(stats, step)

        if rank == 0 and sample_every > 0 and step % sample_every == 0:
            save_sample_grid(ema, text_encoder, sample_cfg, step, device, output_dir / "samples")

        if rank == 0 and (step % checkpoint_interval == 0 or step in save_steps):
            name = f"step_{step:07d}.pt" if step in save_steps else f"{step:07d}.pt"
            save_checkpoint(checkpoint_dir / name, step, 0, model, ema, optimizers, schedulers)
            prune_checkpoints(checkpoint_dir, max_keep)
            logger.info(f"Saved {checkpoint_dir / name}")

    cleanup_distributed()


if __name__ == "__main__":
    main()
