#!/usr/bin/env python
"""Download the text-to-image training data (256x256) and the evaluation prompt sets.

Training data: the BLIP3o pre-training set at 256x256 from the DiffusionBench copy on the Hugging
Face Hub (`diffusion-bench/blip3o-256`), as webdataset-style tar shards of `<key>.jpg` + `<key>.txt`:

    <out-root>/blip3o-256/journeydb/*.tar        419 shards, 163 GB
    <out-root>/blip3o-256/long-caption/*.tar    2891 shards, 1.0 TB
    <out-root>/blip3o-256/short-caption/*.tar   1831 shards, 168 GB

Evaluation prompt sets (`--eval-sets`): GenEval and DPG-Bench, a few MB:

    <out-root>/geneval/val/*.arrow
    <out-root>/dpgbench/val/*.arrow

Usage:
    python scripts/prepare_t2i_data.py --out-root /path/to/t2i_data --eval-sets      # prompt sets only
    python scripts/prepare_t2i_data.py --out-root /path/to/t2i_data --train          # training shards
    python scripts/prepare_t2i_data.py --out-root /path/to/t2i_data --verify         # check shard counts

Downloads resume when the command is run again. Use `data.root=<out-root>/blip3o-256` for training
and `--data-root <out-root>` for eval_t2i.py.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

TRAIN_REPO = "diffusion-bench/blip3o-256"
SHARDS_PER_SPLIT = {"journeydb": 419, "long-caption": 2891, "short-caption": 1831}
EVAL_REPOS = {"geneval": "diffusion-bench/geneval", "dpgbench": "diffusion-bench/dpgbench"}


def verify(train_dir: Path, splits) -> bool:
    ok = True
    for split in splits:
        found = len(list((train_dir / split).glob("*.tar")))
        expected = SHARDS_PER_SPLIT[split]
        ok &= found == expected
        print(f"{split}: {found} / {expected} shards" + ("" if found == expected else "  <-- incomplete"))
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-root", required=True)
    parser.add_argument("--train", action="store_true", help="download the training shards")
    parser.add_argument("--splits", nargs="+", default=list(SHARDS_PER_SPLIT), choices=list(SHARDS_PER_SPLIT))
    parser.add_argument("--eval-sets", action="store_true", help="download the GenEval and DPG-Bench prompt sets")
    parser.add_argument("--verify", action="store_true", help="check the number of training shards per split")
    parser.add_argument("--max-workers", type=int, default=8, help="parallel downloads")
    args = parser.parse_args()
    if not (args.train or args.eval_sets or args.verify):
        parser.error("nothing to do: pass --train, --eval-sets and/or --verify")

    out_root = Path(args.out_root)
    train_dir = out_root / "blip3o-256"
    if args.eval_sets:
        for name, repo in EVAL_REPOS.items():
            snapshot_download(repo_id=repo, repo_type="dataset", local_dir=str(out_root / name),
                              allow_patterns=["val/*"])
            print(f"{repo} -> {out_root / name}")
    if args.train:
        snapshot_download(
            repo_id=TRAIN_REPO, repo_type="dataset", local_dir=str(train_dir),
            allow_patterns=[f"{split}/*.tar" for split in args.splits], max_workers=args.max_workers,
        )
        print(f"{TRAIN_REPO} -> {train_dir}")
    if args.train or args.verify:
        return 0 if verify(train_dir, args.splits) else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
