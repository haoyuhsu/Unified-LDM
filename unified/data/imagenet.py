"""ImageNet training data: ImageFolder with ADM-style center crop and horizontal flip."""

from __future__ import annotations

from typing import Tuple

import numpy as np
from PIL import Image
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torchvision import datasets, transforms


def center_crop_arr(pil_image: Image.Image, image_size: int) -> Image.Image:
    """Center crop from guided-diffusion (https://github.com/openai/guided-diffusion).

    Halve the image with a box filter while it is at least twice the target size, resize the short
    side to `image_size` (bicubic), then crop the center.
    """
    while min(*pil_image.size) >= 2 * image_size:
        pil_image = pil_image.resize(tuple(x // 2 for x in pil_image.size), resample=Image.BOX)
    scale = image_size / min(*pil_image.size)
    pil_image = pil_image.resize(tuple(round(x * scale) for x in pil_image.size), resample=Image.BICUBIC)
    arr = np.array(pil_image)
    top = (arr.shape[0] - image_size) // 2
    left = (arr.shape[1] - image_size) // 2
    return Image.fromarray(arr[top: top + image_size, left: left + image_size])


class CenterCrop:
    def __init__(self, image_size: int):
        self.image_size = image_size

    def __call__(self, image: Image.Image) -> Image.Image:
        return center_crop_arr(image, self.image_size)


def build_imagenet_loader(
    data_path: str,
    image_size: int,
    batch_size: int,
    num_workers: int,
    rank: int,
    world_size: int,
) -> Tuple[DataLoader, DistributedSampler]:
    """Loader over an ImageFolder directory (`<data_path>/<wnid>/*.JPEG`); images are in [0, 1]."""
    transform = transforms.Compose([
        CenterCrop(image_size),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
    ])
    dataset = datasets.ImageFolder(data_path, transform=transform)
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=num_workers > 0,
        prefetch_factor=4 if num_workers > 0 else None,
    )
    return loader, sampler
