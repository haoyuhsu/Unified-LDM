#!/usr/bin/env python
"""Build the 512x512 text-to-image training shards (optional; only needed for the 512x512 stage).

Downloads the original BLIP3o pre-training shards from the Hugging Face Hub and rewrites each one
as `<out-root>/blip3o-512/<split>/<shard>.tar` with adjacent `<key>.jpg` + `<key>.txt` members, the
layout read by unified/data/t2i.py. Images that are already 512x512 RGB JPEG are copied unchanged;
all others are resized (short side to 512, bicubic) and center-cropped, then saved as JPEG.

Each worker process handles one shard end to end (download, convert, delete the raw shard), and
finished shards are skipped, so running the same command again resumes.

Usage:
    python scripts/prepare_t2i_512.py --split journeydb --out-root /path/to/t2i_data --workers 16
    python scripts/prepare_t2i_512.py --split journeydb --out-root /path/to/t2i_data --verify

To spread a split over several jobs, give each job its own `--task-id` out of `--num-tasks`
(job i processes shards[i::num_tasks]). The raw shards are large (up to ~18 GB each): point
`--tmp-dir` at a fast local disk with room for `--workers` of them.
"""

from __future__ import annotations

import os

# Stream downloads to disk over plain HTTP; the Xet backend buffers multi-GB shards in memory.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

import argparse
import io
import json
import multiprocessing as mp
import shutil
import sys
import tarfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

from PIL import Image

SPLIT_REPOS = {
    "journeydb": "BLIP3o/BLIP3o-Pretrain-JourneyDB",
    "long-caption": "BLIP3o/BLIP3o-Pretrain-Long-Caption",
    "short-caption": "BLIP3o/BLIP3o-Pretrain-Short-Caption",
}
IMAGE_EXTS = ("jpg", "jpeg", "png", "webp")
MAX_ATTEMPTS = 5


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def iter_samples(path: Path) -> Iterator[Tuple[str, Optional[bytes], Optional[bytes]]]:
    """Yield (key, image_bytes | None, caption_bytes | None) for every sample of a webdataset tar."""
    key, image, caption = None, None, None
    with tarfile.open(path, mode="r|") as tf:
        for member in tf:
            if not member.isfile():
                continue
            name = member.name[2:] if member.name.startswith("./") else member.name
            k, _, ext = name.rpartition(".")
            ext = ext.lower()
            if ext not in IMAGE_EXTS and ext != "txt":
                continue
            if k != key:
                if key is not None:
                    yield key, image, caption
                key, image, caption = k, None, None
            data = tf.extractfile(member).read()
            if ext == "txt":
                caption = data
            elif image is None:
                image = data
    if key is not None:
        yield key, image, caption


def to_square_jpeg(data: bytes, size: int, quality: int) -> Tuple[bytes, str]:
    """Return (jpeg_bytes, action) with action in {passthrough, resized, upscaled}."""
    img = Image.open(io.BytesIO(data))
    if img.format == "JPEG" and img.size == (size, size) and img.mode == "RGB":
        return data, "passthrough"
    img = img.convert("RGB")
    w, h = img.size
    scale = size / min(w, h)
    nw, nh = max(size, round(w * scale)), max(size, round(h * scale))
    img = img.resize((nw, nh), Image.BICUBIC)
    left, top = (nw - size) // 2, (nh - size) // 2
    img = img.crop((left, top, left + size, top + size))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return buf.getvalue(), ("upscaled" if scale > 1.0 else "resized")


def add_bytes(tf: tarfile.TarFile, name: str, data: bytes) -> None:
    info = tarfile.TarInfo(name)
    info.size = len(data)
    info.mtime = 0
    tf.addfile(info, io.BytesIO(data))


def convert_shard(raw: Path, out_tmp: Path, size: int, quality: int) -> Dict[str, int]:
    """Rewrite one raw shard as a size x size shard. Returns per-action counts."""
    stats = {"n_in": 0, "n_out": 0, "passthrough": 0, "resized": 0, "upscaled": 0,
             "no_image": 0, "no_caption": 0, "bad_image": 0}
    with tarfile.open(out_tmp, mode="w") as out:
        for key, image, caption in iter_samples(raw):
            stats["n_in"] += 1
            if image is None:
                stats["no_image"] += 1
                continue
            if caption is None:
                stats["no_caption"] += 1
                continue
            try:
                jpg, action = to_square_jpeg(image, size, quality)
            except Exception:
                stats["bad_image"] += 1
                continue
            stats[action] += 1
            add_bytes(out, f"{key}.jpg", jpg)
            add_bytes(out, f"{key}.txt", caption)
            stats["n_out"] += 1
    return stats


def check_shard(path: Path) -> Tuple[int, str]:
    """Walk the tar headers. Returns (number of members, error message or "").

    tarfile treats a zero block as the end of the archive, so a truncated or partly zero-filled file
    would silently end early; the archive is therefore also required to end close to the file size.
    """
    size = path.stat().st_size
    n, end, prev_key = 0, 0, None
    try:
        with tarfile.open(path, mode="r:") as tf:
            for m in tf:
                key, _, ext = m.name.rpartition(".")
                if ext == "txt" and key != prev_key:
                    return n, f"unpaired member {m.name}"
                prev_key = key if ext == "jpg" else None
                n += 1
                end = m.offset_data + ((m.size + 511) // 512) * 512
    except Exception as e:
        return n, f"{type(e).__name__}: {e}"
    if n == 0:
        return 0, "empty archive"
    if n % 2:
        return n, f"odd member count {n}"
    if size - end > 20480:  # end-of-archive marker and record padding stay below 20 KB
        return n, f"archive ends at byte {end} but the file has {size} bytes"
    return n, ""


def process_shard(repo: str, filename: str, out_dir: str, tmp_dir: str, size: int, quality: int) -> dict:
    """Download and convert one shard, with retries. Runs in a worker process."""
    from huggingface_hub import hf_hub_download

    out_dir_p, tmp_dir_p = Path(out_dir), Path(tmp_dir)
    stem = Path(filename).stem
    final = out_dir_p / f"{stem}.tar"
    if final.exists():
        return {"shard": filename, "status": "skipped"}
    out_tmp = out_dir_p / f"{stem}.tar.tmp.{os.getpid()}"
    start = time.time()
    last_err = ""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        raw: Optional[Path] = None
        try:
            raw = Path(hf_hub_download(repo_id=repo, filename=filename, repo_type="dataset",
                                       local_dir=str(tmp_dir_p)))
            stats = convert_shard(raw, out_tmp, size, quality)
            if stats["n_out"] == 0:
                raise RuntimeError(f"0 samples written (n_in={stats['n_in']})")
            n_members, err = check_shard(out_tmp)
            if err or n_members != 2 * stats["n_out"]:
                raise RuntimeError(f"output check failed: members={n_members} expected={2 * stats['n_out']} {err}")
            out_tmp.rename(final)
            raw.unlink()
            return {"shard": filename, "status": "ok", "attempts": attempt, **stats,
                    "sec_total": round(time.time() - start, 1)}
        except Exception as e:  # network errors, rate limits, truncated downloads
            last_err = f"{type(e).__name__}: {e}"
            if raw is not None and raw.exists():
                raw.unlink()
            out_tmp.unlink(missing_ok=True)
            time.sleep(min(300, 15 * 2 ** (attempt - 1)))
    return {"shard": filename, "status": "failed", "error": last_err[:500]}


def list_shards(repo: str) -> List[str]:
    from huggingface_hub import HfApi

    return sorted(f for f in HfApi().list_repo_files(repo, repo_type="dataset") if f.endswith(".tar"))


def run_convert(args: argparse.Namespace) -> int:
    repo = SPLIT_REPOS[args.split]
    out_root = Path(args.out_root)
    out_dir = out_root / "blip3o-512" / args.split
    tmp_dir = Path(args.tmp_dir) / args.split / f"task{args.task_id}"
    log_path = out_root / "blip3o-512" / "_logs" / f"{args.split}_task{args.task_id}.jsonl"
    for d in (out_dir, tmp_dir, log_path.parent):
        d.mkdir(parents=True, exist_ok=True)

    all_shards = list_shards(repo)
    shards = all_shards[args.task_id:: args.num_tasks]
    if args.limit_shards:
        shards = shards[: args.limit_shards]
    for s in shards:  # partial outputs left by an interrupted run
        for f in out_dir.glob(f"{Path(s).stem}.tar.tmp*"):
            f.unlink(missing_ok=True)
    log(f"{repo} -> {out_dir}: {len(shards)} of {len(all_shards)} shards, {args.workers} workers")

    start, n_done, n_images, failed = time.time(), 0, 0, []
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as pool, open(log_path, "a") as logf:
        futures = [pool.submit(process_shard, repo, s, str(out_dir), str(tmp_dir), args.size, args.quality)
                   for s in shards]
        for future in as_completed(futures):
            res = future.result()
            n_done += 1
            logf.write(json.dumps(res) + "\n")
            logf.flush()
            if res["status"] == "failed":
                failed.append(res["shard"])
                log(f"FAILED {res['shard']}: {res['error']}")
                continue
            n_images += res.get("n_out", 0)
            eta_hours = (time.time() - start) / n_done * (len(shards) - n_done) / 3600
            log(f"[{n_done}/{len(shards)}] {res['status']} {res['shard']} | images={n_images} eta={eta_hours:.2f}h")

    if failed:
        log(f"{len(failed)} shard(s) failed; run the command again to retry: {failed}")
        return 1
    shutil.rmtree(tmp_dir, ignore_errors=True)
    log(f"done: {len(shards)} shards, {n_images} new images")
    return 0


def _check_one(path: str) -> Tuple[str, int, str]:
    n, err = check_shard(Path(path))
    return path, n, err


def run_verify(args: argparse.Namespace) -> int:
    """Check every finished shard of a split: tar structure, and sample count against the conversion log."""
    out_root = Path(args.out_root)
    out_dir = out_root / "blip3o-512" / args.split
    expected: Dict[str, int] = {}
    for f in sorted((out_root / "blip3o-512" / "_logs").glob(f"{args.split}_task*.jsonl")):
        for line in open(f):
            r = json.loads(line)
            if r.get("status") == "ok":
                expected[Path(r["shard"]).stem + ".tar"] = 2 * r["n_out"]
    shards = sorted(out_dir.glob("*.tar"))
    bad, n_samples = [], 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for path, n, err in pool.map(_check_one, map(str, shards), chunksize=8):
            name = Path(path).name
            if not err and name in expected and n != expected[name]:
                err = f"{n} members but the conversion log recorded {expected[name]}"
            if err:
                bad.append(name)
                log(f"BAD {name}: {err}")
                if args.delete_bad:
                    Path(path).unlink()
            else:
                n_samples += n // 2
    log(f"{args.split}: {len(shards) - len(bad)} shards ok, {len(bad)} bad, {n_samples} samples")
    return 1 if bad else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", required=True, choices=list(SPLIT_REPOS))
    parser.add_argument("--out-root", required=True, help="shards are written to <out-root>/blip3o-512/<split>")
    parser.add_argument("--workers", type=int, default=16, help="shards processed in parallel")
    parser.add_argument("--task-id", type=int, default=0)
    parser.add_argument("--num-tasks", type=int, default=1)
    parser.add_argument("--tmp-dir", default=os.environ.get("TMPDIR", "/tmp") + "/prepare_t2i_512",
                        help="download directory for the raw shards")
    parser.add_argument("--limit-shards", type=int, default=0, help="process only the first N shards")
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--quality", type=int, default=95)
    parser.add_argument("--verify", action="store_true", help="check the finished shards instead of converting")
    parser.add_argument("--delete-bad", action="store_true", help="with --verify: delete corrupt shards")
    args = parser.parse_args()
    return run_verify(args) if args.verify else run_convert(args)


if __name__ == "__main__":
    sys.exit(main())
