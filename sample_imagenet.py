#!/usr/bin/env python
"""Sample class-conditional ImageNet images and save them as a grid.

    python sample_imagenet.py --config configs/imagenet_unified_b.yaml \
        --ckpt weights/unified_b_imagenet256.safetensors \
        --classes 207 360 387 974 88 979 417 279 --cfg-scale 2.0 --output samples/imagenet.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torchvision.utils import save_image

from unified.models import build_model
from unified.utils.checkpoint import load_weights
from unified.utils.config import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--classes", type=int, nargs="+", default=[207, 360, 387, 974, 88, 979, 417, 279],
                        help="ImageNet class indices")
    parser.add_argument("--samples-per-class", type=int, default=1)
    parser.add_argument("--cfg-scale", type=float, default=2.0)
    parser.add_argument("--cfg-interval", type=float, nargs=2, default=[0.1, 1.0])
    parser.add_argument("--sampler", default="dopri5", help="dopri5 (adaptive) or euler")
    parser.add_argument("--num-steps", type=int, default=50, help="steps of the fixed-step sampler")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", default="samples/imagenet.png")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)

    model = build_model(load_config(args.config)["model"])
    load_weights(model, args.ckpt)
    model = model.to(device).eval()

    labels = torch.tensor(args.classes, device=device).repeat(args.samples_per_class)
    images = model.generate(
        labels, cfg_scale=args.cfg_scale, cfg_interval=tuple(args.cfg_interval),
        method=args.sampler, num_steps=args.num_steps,
    )
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    save_image(images, args.output, nrow=len(args.classes), padding=2)
    print(f"Saved {len(labels)} images to {args.output}")


if __name__ == "__main__":
    main()
