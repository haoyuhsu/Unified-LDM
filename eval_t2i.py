#!/usr/bin/env python
"""GenEval and DPG-Bench evaluation of a text-to-image model.

    torchrun --nproc_per_node=8 eval_t2i.py --config configs/t2i_unified_b_512.yaml \
        --ckpt weights/unified_b_t2i512.safetensors --data-root /path/to/t2i_eval

Follows the DiffusionBench protocol: 4 images per prompt (GenEval: 553 prompts, DPG-Bench: 1065
prompts), Euler sampler with 50 steps, guidance scale 6.0. --data-root holds the prompt sets
downloaded by `scripts/prepare_t2i_data.py --eval-sets`; the evaluators are installed by
`scripts/setup_env.sh --with-t2i-eval`. Image (prompt p, sample s) is generated from noise seed
`seed + 4 * p + s`, independent of the number of GPUs and the batch size.

GenEval is reported as `overall` (mean over its 6 task categories, the official score) and
`image_mean` (mean over all images).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.distributed as dist
from PIL import Image

from unified.engine.eval_t2i import (
    GENEVAL_TAGS,
    IMAGES_PER_PROMPT,
    SCORERS,
    generate_for_prompts,
    load_benchmark_prompts,
)
from unified.models import build_model
from unified.modules.text import FrozenTextEncoder
from unified.utils.checkpoint import load_weights
from unified.utils.config import load_config
from unified.utils.distributed import cleanup_distributed, setup_distributed, shard_indices
from unified.utils.logging import setup_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--ckpt", required=True, help=".safetensors weights or a training checkpoint (.pt, EMA weights)")
    parser.add_argument("--data-root", required=True, help="directory with geneval/ and dpgbench/ prompt sets")
    parser.add_argument("--benchmarks", nargs="+", default=["geneval", "dpgbench"], choices=list(SCORERS))
    parser.add_argument("--cfg-scale", type=float, default=6.0)
    parser.add_argument("--sampler", default="euler", help="euler or dopri5 (adaptive)")
    parser.add_argument("--num-steps", type=int, default=50, help="steps of the fixed-step sampler")
    parser.add_argument("--max-prompts", type=int, default=None, help="evaluate only the first N prompts")
    parser.add_argument("--batch-size", type=int, default=32, help="per GPU")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", default="outputs/eval_t2i")
    parser.add_argument("--save-images", action="store_true", help="also save every generated image as PNG")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rank, world_size, device = setup_distributed()
    logger = setup_logging()

    cfg = load_config(args.config)
    model = build_model(cfg["model"])
    load_weights(model, args.ckpt)
    model = model.to(device).eval()
    text_encoder = FrozenTextEncoder(device=device, **cfg["text_encoder"])

    out_dir = Path(args.output_dir)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
    results = {"ckpt": args.ckpt, "cfg_scale": args.cfg_scale, "sampler": args.sampler,
               "num_steps": args.num_steps, "seed": args.seed, "scores": {}}

    for bench in args.benchmarks:
        start_time = time.time()
        scorer = SCORERS[bench](device)
        prompts = load_benchmark_prompts(args.data_root, bench)[: args.max_prompts]
        k = IMAGES_PER_PROMPT[bench]
        pairs = [(p, s) for p in range(len(prompts)) for s in range(k)]
        mine = [pairs[i] for i in shard_indices(len(pairs), rank, world_size)]
        my_prompts = [prompts[p] for p, _ in mine]
        if rank == 0:
            logger.info(f"[{bench}] generating {len(pairs)} images for {len(prompts)} prompts")
        images = generate_for_prompts(
            model, text_encoder, my_prompts, [args.seed + p * k + s for p, s in mine], device,
            batch_size=args.batch_size, cfg_scale=args.cfg_scale, method=args.sampler, num_steps=args.num_steps,
        )
        pil_images = [Image.fromarray(image.numpy()) for image in images]
        if args.save_images:
            image_dir = out_dir / bench
            image_dir.mkdir(parents=True, exist_ok=True)
            for (p, s), image in zip(mine, pil_images):
                image.save(image_dir / f"{p:04d}_{s:02d}.png")

        # GenEval: correct and total count per category. DPG-Bench: score sum and count.
        n_tags = len(GENEVAL_TAGS)
        sums = torch.zeros(2 * n_tags if bench == "geneval" else 2, dtype=torch.float64, device=device)
        if bench == "geneval":
            for tag, correct in scorer.score(pil_images, my_prompts):
                sums[GENEVAL_TAGS.index(tag)] += float(correct)
                sums[n_tags + GENEVAL_TAGS.index(tag)] += 1
        else:
            scores = scorer.score(pil_images, my_prompts)
            sums[0], sums[1] = sum(scores), len(scores)
        if dist.is_initialized():
            dist.all_reduce(sums)

        if bench == "geneval":
            per_tag = {tag: float(sums[i] / sums[n_tags + i]) for i, tag in enumerate(GENEVAL_TAGS) if sums[n_tags + i] > 0}
            entry = {"overall": sum(per_tag.values()) / len(per_tag),
                     "image_mean": float(sums[:n_tags].sum() / sums[n_tags:].sum()), **per_tag}
        else:
            entry = {"score": float(sums[0] / sums[1])}
        entry["num_images"] = len(pairs)
        results["scores"][bench] = entry
        del scorer
        torch.cuda.empty_cache()
        if rank == 0:
            logger.info(f"[{bench}] {json.dumps(entry)} ({time.time() - start_time:.0f}s)")
            (out_dir / "results.json").write_text(json.dumps(results, indent=2))

    if rank == 0:
        logger.info(f"Wrote {out_dir / 'results.json'}")
    cleanup_distributed()


if __name__ == "__main__":
    main()
