"""Image patch embedding with a fixed 2D sin-cos position embedding.

Parameter names follow the Hugging Face ViT-MAE embedding layout
(https://github.com/huggingface/transformers, `ViTMAEEmbeddings`) that the released checkpoints use.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from unified.modules.layers import sincos_2d


class PatchEmbed(nn.Module):
    def __init__(self, image_size: int, patch_size: int, hidden_size: int, base_grid: Optional[int] = None):
        super().__init__()
        assert image_size % patch_size == 0, "image_size must be divisible by patch_size"
        self.image_size = image_size
        self.grid = image_size // patch_size
        self.num_patches = self.grid**2

        self.patch_embeddings = nn.Module()
        self.patch_embeddings.projection = nn.Conv2d(3, hidden_size, kernel_size=patch_size, stride=patch_size)
        weight = self.patch_embeddings.projection.weight.data
        nn.init.xavier_uniform_(weight.view(weight.shape[0], -1))

        # Slot 0 (a class-token position in ViT-MAE) is unused and stays zero.
        position_embeddings = torch.zeros(1, self.num_patches + 1, hidden_size)
        position_embeddings[0, 1:] = torch.from_numpy(sincos_2d(hidden_size, self.grid, base_grid)).float()
        self.position_embeddings = nn.Parameter(position_embeddings, requires_grad=False)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """images: [B, 3, H, W] in [0, 1]. Returns patch tokens [B, N, hidden_size]."""
        assert images.shape[-2:] == (self.image_size, self.image_size), (
            f"expected {self.image_size}x{self.image_size} images, got {tuple(images.shape[-2:])}"
        )
        tokens = self.patch_embeddings.projection(images).flatten(2).transpose(1, 2)
        return tokens + self.position_embeddings[:, 1:]
