"""Image-caption stream for text-to-image training on webdataset-style tar shards.

Layout: <root>/<split>/*.tar, each sample a `<key>.jpg` and a `<key>.txt` stored next to each other.
The shards are read with the standard library, and the stream is infinite: every rank and worker
cycles through its share of a per-epoch shard permutation. Images are not flipped, since captions
describe left and right.
"""

from __future__ import annotations

import io
import logging
import random
import tarfile
from pathlib import Path
from typing import Iterator, List, Optional, Sequence, Tuple

import torch
from PIL import Image
from torch.utils.data import DataLoader, IterableDataset, get_worker_info
from torchvision import transforms

from unified.data.imagenet import center_crop_arr

logger = logging.getLogger(__name__)

IMAGE_EXTS = ("jpg", "jpeg", "png", "webp")


def iter_tar_pairs(path: Path) -> Iterator[Tuple[bytes, bytes]]:
    """Yield (image_bytes, caption_bytes) pairs from one tar shard."""
    pending_key, pending = None, {}
    with tarfile.open(path, mode="r|") as tf:
        for member in tf:
            if not member.isfile():
                continue
            key, _, ext = member.name.rpartition(".")
            ext = ext.lower()
            if key != pending_key:
                pending_key, pending = key, {}
            if ext in IMAGE_EXTS or ext == "txt":
                pending[ext] = tf.extractfile(member).read()
            image_ext = next((e for e in IMAGE_EXTS if e in pending), None)
            if image_ext is not None and "txt" in pending:
                yield pending[image_ext], pending["txt"]
                pending_key, pending = None, {}


class TarCaptionStream(IterableDataset):
    """Infinite, shuffled stream of (image [3, H, W] in [0, 1], caption) for one rank."""

    def __init__(
        self,
        root: str | Path,
        splits: Sequence[str],
        image_size: int,
        rank: int,
        world_size: int,
        seed: int = 0,
        shuffle_buffer: int = 2000,
        max_shards_per_split: Optional[int] = None,
    ):
        super().__init__()
        self.shards: List[Path] = []
        for split in splits:
            files = sorted((Path(root) / split).glob("*.tar"))
            assert files, f"No .tar shards under {Path(root) / split}"
            self.shards.extend(files[:max_shards_per_split])
        self.image_size = image_size
        self.rank, self.world_size = rank, world_size
        self.seed = seed
        self.shuffle_buffer = shuffle_buffer
        self.to_tensor = transforms.ToTensor()

    def _decode(self, image_bytes: bytes, caption_bytes: bytes) -> Optional[Tuple[torch.Tensor, str]]:
        try:
            image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        except (OSError, ValueError) as exc:
            logger.warning(f"Skipping an undecodable image: {exc}")
            return None
        if image.size != (self.image_size, self.image_size):
            image = center_crop_arr(image, self.image_size)
        return self.to_tensor(image), caption_bytes.decode("utf-8", errors="replace").strip()

    def __iter__(self) -> Iterator[Tuple[torch.Tensor, str]]:
        info = get_worker_info()
        worker_id, num_workers = (info.id, info.num_workers) if info is not None else (0, 1)
        rng = random.Random(self.seed * 1_000_003 + self.rank * 1_009 + worker_id)
        buffer: List[Tuple[bytes, bytes]] = []
        epoch = 0
        while True:
            order = list(self.shards)
            random.Random(self.seed + epoch).shuffle(order)  # the same permutation on every rank and worker
            mine = order[self.rank:: self.world_size][worker_id::num_workers]
            assert mine, f"{len(self.shards)} shards are fewer than {self.world_size} ranks x {num_workers} workers"
            for shard in mine:
                try:
                    for pair in iter_tar_pairs(shard):
                        buffer.append(pair)
                        if len(buffer) < self.shuffle_buffer:
                            continue
                        j = rng.randrange(len(buffer))
                        buffer[j], buffer[-1] = buffer[-1], buffer[j]
                        sample = self._decode(*buffer.pop())
                        if sample is not None:
                            yield sample
                except (OSError, tarfile.TarError) as exc:
                    logger.warning(f"Skipping the rest of shard {shard}: {exc}")
            epoch += 1


def _collate(batch: List[Tuple[torch.Tensor, str]]) -> Tuple[torch.Tensor, List[str]]:
    images, captions = zip(*batch)
    return torch.stack(images), list(captions)


def build_t2i_loader(
    data_cfg: dict, image_size: int, batch_size: int, rank: int, world_size: int, seed: int,
) -> DataLoader:
    """Infinite loader yielding (images [B, 3, H, W], captions list[str]); iterate it with next()."""
    dataset = TarCaptionStream(
        root=data_cfg["root"],
        splits=data_cfg["splits"],
        image_size=image_size,
        rank=rank,
        world_size=world_size,
        seed=seed,
        shuffle_buffer=int(data_cfg.get("shuffle_buffer", 2000)),
        max_shards_per_split=data_cfg.get("max_shards_per_split"),
    )
    num_workers = int(data_cfg.get("num_workers", 8))
    return DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        collate_fn=_collate,
        pin_memory=True,
        drop_last=True,
        persistent_workers=num_workers > 0,
        prefetch_factor=4 if num_workers > 0 else None,
    )
