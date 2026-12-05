#!/usr/bin/env python
"""Turn a 256x256 text-to-image checkpoint into initial weights for a higher resolution (optional).

Only four tensors depend on the token grid (16x16 at 256x256, 32x32 at 512x512):

    latent_tokens                        learned latent position grid: resized bicubically
    patch_embed.position_embeddings      fixed 2D sin-cos table: rebuilt on the base-grid coordinate range
    encoder.feat_rope.freqs_cos / _sin   rotary table: rebuilt with the positions of the target config

Everything else is copied. The target config sets `model.base_grid` to the source grid, so the new
tokens stay inside the position range seen during pre-training (see unified.modules.layers.rope_positions).

    python scripts/convert_t2i_ckpt_512.py \
        --src results/t2i_unified_b_256/checkpoints/step_0200000.pt \
        --config configs/t2i_unified_b_512.yaml \
        --out weights/t2i_unified_b_512_init.safetensors
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from unified.models import build_model  # noqa: E402
from unified.utils.config import load_config  # noqa: E402

REBUILT_KEYS = ("patch_embed.position_embeddings", "encoder.feat_rope.freqs_cos", "encoder.feat_rope.freqs_sin")


def resize_latent_tokens(latent_tokens: torch.Tensor, dst_grid: int) -> torch.Tensor:
    """Bicubic resize of the latent position grid [1, src*src, H] -> [1, dst*dst, H]."""
    src_grid, hidden = math.isqrt(latent_tokens.shape[1]), latent_tokens.shape[-1]
    grid = latent_tokens.float().reshape(1, src_grid, src_grid, hidden).permute(0, 3, 1, 2)
    grid = F.interpolate(grid, size=(dst_grid, dst_grid), mode="bicubic", align_corners=False)
    return grid.permute(0, 2, 3, 1).reshape(1, dst_grid * dst_grid, hidden)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", required=True, help="source weights (.safetensors) or training checkpoint (.pt, EMA weights)")
    parser.add_argument("--config", required=True, help="config of the target resolution")
    parser.add_argument("--out", required=True, help="output .safetensors file")
    args = parser.parse_args()

    if args.src.endswith(".safetensors"):
        state = load_file(args.src)
    else:
        state = torch.load(args.src, map_location="cpu")["ema"]

    model = build_model(load_config(args.config)["model"])
    src_grid = math.isqrt(state["latent_tokens"].shape[1])
    assert model.base_grid == src_grid, (
        f"model.base_grid={model.base_grid} in {args.config} must equal the source token grid {src_grid}"
    )
    target = model.state_dict()
    state = dict(state)
    state["latent_tokens"] = resize_latent_tokens(state["latent_tokens"], model.grid)
    for key in REBUILT_KEYS:
        state[key] = target[key]
    model.load_state_dict(state, strict=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in state.items()}, args.out)
    print(f"{args.src} ({src_grid}x{src_grid} tokens) -> {args.out} ({model.grid}x{model.grid} tokens)")


if __name__ == "__main__":
    main()
