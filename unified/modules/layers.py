"""Transformer building blocks shared by all three UNIFIED modes."""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """AdaLN modulation of tokens x [B, L, H] by per-sample shift / scale [B, H]."""
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


# ---------------------------------------------------------------------------
# Position embeddings
# ---------------------------------------------------------------------------

def sincos_1d(embed_dim: int, positions: np.ndarray) -> np.ndarray:
    """1D sin-cos embedding of `positions` (any shape). Returns [positions.size, embed_dim]."""
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=np.float64)
    omega /= embed_dim / 2.0
    omega = 1.0 / 10000**omega
    out = np.einsum("m,d->md", positions.reshape(-1), omega)
    return np.concatenate([np.sin(out), np.cos(out)], axis=1)


def sincos_2d(embed_dim: int, grid: int, base_grid: Optional[int] = None) -> np.ndarray:
    """2D sin-cos embedding of a grid x grid token layout. Returns [grid * grid, embed_dim].

    Coordinates span [0, base_grid), so a model fine-tuned at a higher resolution (grid > base_grid)
    keeps the coordinate range it was pre-trained on.
    """
    base_grid = base_grid or grid
    coords = np.arange(grid, dtype=np.float32) / (grid / base_grid)
    # meshgrid puts the column (x) coordinate first, as in MAE: the first half of the channels
    # encodes x and the second half y.
    mesh = np.stack(np.meshgrid(coords, coords), axis=0).reshape([2, 1, grid, grid])
    emb_x = sincos_1d(embed_dim // 2, mesh[0])
    emb_y = sincos_1d(embed_dim // 2, mesh[1])
    return np.concatenate([emb_x, emb_y], axis=1)


def rope_positions(grid: int, base_grid: Optional[int] = None) -> torch.Tensor:
    """1D rotary position of every position-aligned token. Returns [1 + grid * grid] (float64).

    Slot 0 is the task token (position 0); spatial token (row, col) follows in raster order. With
    grid == base_grid the position is 1 + grid * row + col. With grid = s * base_grid, each s x s
    block of tokens shares the row of the base-grid token it refines, columns advance by 1 / s, and
    rows inside a block are separated by 1 / s^2, so every position is unique and stays inside the
    range seen at the base resolution.
    """
    base_grid = base_grid or grid
    assert grid % base_grid == 0, f"grid {grid} must be a multiple of the base grid {base_grid}"
    scale = grid // base_grid
    row = torch.arange(grid, dtype=torch.float64).view(grid, 1).expand(grid, grid)
    col = torch.arange(grid, dtype=torch.float64).view(1, grid).expand(grid, grid)
    spatial = base_grid * torch.floor(row / scale) + col / scale + torch.remainder(row, scale) / scale**2
    return torch.cat([torch.zeros(1, dtype=torch.float64), 1.0 + spatial.reshape(-1)])


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.unflatten(-1, (-1, 2)).unbind(dim=-1)
    return torch.stack((-x2, x1), dim=-1).flatten(-2)


class RotaryEmbedding(nn.Module):
    """1D rotary position embedding over an explicit list of (possibly fractional) positions."""

    def __init__(self, head_dim: int, positions: torch.Tensor, theta: float = 10000.0):
        super().__init__()
        assert head_dim % 2 == 0, f"head_dim must be even, got {head_dim}"
        freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float64) / head_dim))
        angles = (positions.to(torch.float64)[:, None] * freqs[None, :]).repeat_interleave(2, dim=-1)
        self.register_buffer("freqs_cos", angles.cos().float())
        self.register_buffer("freqs_sin", angles.sin().float())

    def forward(self, x: torch.Tensor, start: int = 0) -> torch.Tensor:
        """Rotate tokens [start, start + P) of x [B, heads, L, head_dim]; the others are left as is."""
        end = start + self.freqs_cos.shape[0]
        if start == 0 and end == x.shape[2]:
            return x * self.freqs_cos + rotate_half(x) * self.freqs_sin
        seg = x[:, :, start:end]
        seg = seg * self.freqs_cos + rotate_half(seg) * self.freqs_sin
        return torch.cat([x[:, :, :start], seg, x[:, :, end:]], dim=2)


# ---------------------------------------------------------------------------
# Transformer block
# ---------------------------------------------------------------------------

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x32 = x.float()
        out = (x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)).type_as(x)
        return out * self.weight.to(out.dtype)


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.w12 = nn.Linear(dim, 2 * hidden_dim)
        self.w3 = nn.Linear(hidden_dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(x1) * x2)


class Attention(nn.Module):
    """Multi-head self-attention with QK normalization and rotary position embedding."""

    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        assert dim % num_heads == 0, "dim must be divisible by num_heads"
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.proj = nn.Linear(dim, dim)

    def forward(
        self,
        x: torch.Tensor,
        rope: RotaryEmbedding,
        rope_start: int = 0,
        key_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """x: [B, L, H]. key_mask: [B, L] bool, True = token may be attended to."""
        B, L, C = x.shape
        qkv = self.qkv(x).reshape(B, L, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q, k = rope(self.q_norm(q), rope_start), rope(self.k_norm(k), rope_start)
        attn_mask = None if key_mask is None else key_mask[:, None, None, :]
        x = F.scaled_dot_product_attention(q.to(v.dtype), k.to(v.dtype), v, attn_mask=attn_mask)
        return self.proj(x.transpose(1, 2).reshape(B, L, C))


class Block(nn.Module):
    """Transformer block with AdaLN conditioning."""

    def __init__(self, hidden_size: int, num_heads: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.norm1 = RMSNorm(hidden_size)
        self.norm2 = RMSNorm(hidden_size)
        self.norm3 = RMSNorm(hidden_size)
        self.attn = Attention(hidden_size, num_heads)
        self.mlp = SwiGLU(hidden_size, int(2 / 3 * int(hidden_size * mlp_ratio)))
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, 6 * hidden_size))

    def forward(
        self,
        x: torch.Tensor,
        c: torch.Tensor,
        rope: RotaryEmbedding,
        rope_start: int = 0,
        key_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=1)
        attn_out = self.attn(modulate(self.norm1(x), shift_msa, scale_msa), rope, rope_start, key_mask)
        x = x + gate_msa.unsqueeze(1) * attn_out
        x = x + gate_mlp.unsqueeze(1) * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return self.norm3(x)


# ---------------------------------------------------------------------------
# Output heads
# ---------------------------------------------------------------------------

class LatentHead(nn.Module):
    """Latent output head (encoding and generation): RMSNorm -> AdaLN -> linear."""

    def __init__(self, hidden_size: int, out_dim: int):
        super().__init__()
        self.norm_final = RMSNorm(hidden_size)
        self.linear = nn.Linear(hidden_size, out_dim)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, 2 * hidden_size))

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        return self.linear(modulate(self.norm_final(x), shift, scale))


class PixelHead(nn.Module):
    """Pixel output head (decoding): LayerNorm -> linear to patch pixels."""

    def __init__(self, hidden_size: int, out_dim: int):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, eps=1e-6)
        self.linear = nn.Linear(hidden_size, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(self.norm_final(x))


# ---------------------------------------------------------------------------
# Conditioning embedders
# ---------------------------------------------------------------------------

class TimestepEmbedder(nn.Module):
    """Gaussian Fourier embedding of t in [0, 1], plus one learned embedding returned for t < 0.

    Encoding and generation condition on a flow time in [0, 1]. Decoding passes t < 0, which selects
    the learned `special_time_emb` (the decoding timestep) instead.
    """

    def __init__(self, hidden_size: int, num_freqs: int = 256):
        super().__init__()
        self.hidden_size = hidden_size
        self.W = nn.Parameter(torch.randn(num_freqs), requires_grad=False)
        self.mlp = nn.Sequential(
            nn.Linear(num_freqs * 2, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.special_time_emb = nn.Parameter(torch.zeros(hidden_size))
        nn.init.normal_(self.special_time_emb, std=0.02)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """t: [B]. Returns float32 [B, H]."""
        t = t.to(device=self.W.device, dtype=torch.float32)
        is_decode = t < 0
        out = torch.empty(t.shape[0], self.hidden_size, device=t.device, dtype=torch.float32)
        out[is_decode] = self.special_time_emb.to(out.dtype)
        if (~is_decode).any():
            angles = t[~is_decode][:, None] * self.W[None, :] * (2.0 * math.pi)
            feats = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
            out[~is_decode] = self.mlp(feats).to(out.dtype)
        return out


class LabelEmbedder(nn.Module):
    """Class-label embedding with a null class for classifier-free guidance."""

    def __init__(self, num_classes: int, hidden_size: int, dropout_prob: float = 0.1):
        super().__init__()
        self.null_index = num_classes
        self.dropout_prob = dropout_prob
        # One row per class, one for the null class, and one unused row kept so that the released
        # checkpoints load without modification.
        self.embedding_table = nn.Embedding(num_classes + 2, hidden_size)

    def forward(self, labels: torch.Tensor, drop: bool = False) -> torch.Tensor:
        """labels: [B] in [0, num_classes]. With drop=True, labels are replaced by the null class w.p. dropout_prob."""
        if drop and self.dropout_prob > 0:
            drop_mask = torch.rand(labels.shape[0], device=labels.device) < self.dropout_prob
            labels = torch.where(drop_mask, self.null_index, labels)
        return self.embedding_table(labels)

    def null(self, batch_size: int) -> torch.Tensor:
        return self.embedding_table.weight[self.null_index].unsqueeze(0).expand(batch_size, -1)
