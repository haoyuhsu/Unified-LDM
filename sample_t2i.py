#!/usr/bin/env python
"""Generate images from text prompts.

    python sample_t2i.py --config configs/t2i_unified_b_512.yaml \
        --ckpt weights/unified_b_t2i512.safetensors \
        --prompt "a corgi wearing sunglasses on a beach at sunset" "an astronaut riding a horse, oil painting"

Prompts can also be read from a text file (one per line) with --prompts-file. Each image is saved
as <output-dir>/<prompt index>_<sample index>.png, together with grid.png.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image
from torchvision.utils import make_grid

from unified.engine.eval_t2i import generate_for_prompts
from unified.models import build_model
from unified.modules.text import FrozenTextEncoder
from unified.utils.checkpoint import load_weights
from unified.utils.config import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--ckpt", required=True, help=".safetensors weights or a training checkpoint (.pt, EMA weights)")
    parser.add_argument("--prompt", nargs="+", default=[])
    parser.add_argument("--prompts-file", default=None, help="text file with one prompt per line")
    parser.add_argument("--samples-per-prompt", type=int, default=1)
    parser.add_argument("--cfg-scale", type=float, default=6.0)
    parser.add_argument("--sampler", default="euler", help="euler or dopri5 (adaptive)")
    parser.add_argument("--num-steps", type=int, default=50, help="steps of the fixed-step sampler")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", default="samples/t2i")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    prompts = list(args.prompt)
    if args.prompts_file:
        prompts += [line.strip() for line in Path(args.prompts_file).read_text().splitlines() if line.strip()]
    assert prompts, "give at least one prompt with --prompt or --prompts-file"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cfg = load_config(args.config)
    model = build_model(cfg["model"])
    load_weights(model, args.ckpt)
    model = model.to(device).eval()
    text_encoder = FrozenTextEncoder(device=device, **cfg["text_encoder"])

    k = args.samples_per_prompt
    pairs = [(p, s) for p in range(len(prompts)) for s in range(k)]
    images = generate_for_prompts(
        model, text_encoder, [prompts[p] for p, _ in pairs], [args.seed + p * k + s for p, s in pairs], device,
        batch_size=args.batch_size, cfg_scale=args.cfg_scale, method=args.sampler, num_steps=args.num_steps,
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for (p, s), image in zip(pairs, images):
        Image.fromarray(image.numpy()).save(out_dir / f"{p:03d}_{s:02d}.png")
    grid = make_grid(images.permute(0, 3, 1, 2), nrow=k if k > 1 else min(len(prompts), 4), padding=2)
    Image.fromarray(grid.permute(1, 2, 0).numpy()).save(out_dir / "grid.png")
    (out_dir / "prompts.txt").write_text("".join(f"{i:03d}\t{prompt}\n" for i, prompt in enumerate(prompts)))
    print(f"Saved {len(pairs)} images to {out_dir}")


if __name__ == "__main__":
    main()
