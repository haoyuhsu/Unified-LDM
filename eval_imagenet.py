#!/usr/bin/env python
"""gFID / Inception Score on ImageNet-1K 256x256.

    torchrun --nproc_per_node=8 eval_imagenet.py \
        --config configs/imagenet_unified_b.yaml \
        --ckpt weights/unified_b_imagenet256.safetensors --cfg-scale 2.0

Runs on one GPU with plain `python` as well. Several --cfg-scale values are evaluated in turn.
The reference statistics and Inception weights are fetched by scripts/download_fid_stats.sh.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from unified.engine.eval_imagenet import DEFAULT_FID_STATS, DEFAULT_INCEPTION_WEIGHTS, evaluate_gfid
from unified.models import build_model
from unified.utils.checkpoint import load_weights
from unified.utils.config import load_config
from unified.utils.distributed import cleanup_distributed, setup_distributed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--ckpt", required=True, help=".safetensors weights or a training checkpoint (.pt, EMA weights)")
    parser.add_argument("--cfg-scale", type=float, nargs="+", default=[2.0])
    parser.add_argument("--cfg-interval", type=float, nargs=2, default=[0.1, 1.0])
    parser.add_argument("--sampler", default="dopri5", help="dopri5 (adaptive) or euler")
    parser.add_argument("--num-steps", type=int, default=50, help="steps of the fixed-step sampler")
    parser.add_argument("--num-images", type=int, default=50000)
    parser.add_argument("--batch-size", type=int, default=125, help="per GPU")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fid-stats", default=DEFAULT_FID_STATS)
    parser.add_argument("--inception-weights", default=DEFAULT_INCEPTION_WEIGHTS)
    parser.add_argument("--output", default=None, help="write the results to this JSON file")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    for path in (args.fid_stats, args.inception_weights):
        assert Path(path).is_file(), f"{path} not found; run scripts/download_fid_stats.sh"
    rank, world_size, device = setup_distributed()
    torch.manual_seed(args.seed * world_size + rank)

    model = build_model(load_config(args.config)["model"])
    load_weights(model, args.ckpt)
    model = model.to(device).eval()

    results = []
    for cfg_scale in args.cfg_scale:
        metrics = evaluate_gfid(
            model, device, rank, world_size,
            fid_stats=args.fid_stats, inception_weights=args.inception_weights,
            num_images=args.num_images, batch_size=args.batch_size,
            cfg_scale=cfg_scale, cfg_interval=tuple(args.cfg_interval),
            method=args.sampler, num_steps=args.num_steps,
        )
        results.append({"cfg_scale": cfg_scale, **metrics})
        if rank == 0:
            print(f"cfg_scale={cfg_scale}: gFID {metrics['fid']:.4f}  "
                  f"IS {metrics['is_mean']:.2f} +- {metrics['is_std']:.2f}")

    if rank == 0 and args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        record = {"ckpt": args.ckpt, "num_images": args.num_images, "batch_size": args.batch_size,
                  "world_size": world_size, "seed": args.seed, "sampler": args.sampler,
                  "cfg_interval": args.cfg_interval, "results": results}
        Path(args.output).write_text(json.dumps(record, indent=2))
        print(f"Wrote {args.output}")
    cleanup_distributed()


if __name__ == "__main__":
    main()
