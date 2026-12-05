"""The shared UNIFIED transformer.

Encoding, generation and decoding are position-aligned sequence maps over the same blocks:

    encode:   [task_enc | image patches (N)]  ->  latents (N)
    denoise:  [task_gen | noisy latents (N)]  ->  latents (N)
    decode:   [task_dec | latents (N)]        ->  pixel patches (N)

Token i is image patch i and latent i in every mode. The modes differ only in the task token, the
timestep conditioning, and the input / output heads. Conditioning tokens (class or text) are placed
outside the N position-aligned slots and receive no rotary embedding.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from unified.modules.layers import (
    Block,
    LabelEmbedder,
    LatentHead,
    PixelHead,
    RotaryEmbedding,
    TimestepEmbedder,
)

MODES = {"encode": 0, "denoise": 1, "decode": 2}


class UnifiedBackbone(nn.Module):
    """Mode tokens, timestep embedder, shared blocks and the two output heads."""

    def __init__(
        self,
        hidden_size: int,
        depth: int,
        num_heads: int,
        latent_dim: int,
        pixel_patch_dim: int,
        rope_positions: torch.Tensor,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_tokens = rope_positions.shape[0] - 1

        self.task_tokens = nn.Parameter(torch.zeros(len(MODES), 1, hidden_size))
        self.up_sample = nn.Linear(latent_dim, hidden_size)
        self.t_embedder = TimestepEmbedder(hidden_size)
        self.feat_rope = RotaryEmbedding(hidden_size // num_heads, rope_positions)
        self.blocks = nn.ModuleList([Block(hidden_size, num_heads) for _ in range(depth)])
        self.final_layer = LatentHead(hidden_size, latent_dim)
        self.decode_final_layer = PixelHead(hidden_size, pixel_patch_dim)
        self._init_weights()

    def _init_weights(self) -> None:
        def _xavier(module):
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

        self.apply(_xavier)
        nn.init.normal_(self.task_tokens, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)
        for block in self.blocks:
            nn.init.zeros_(block.adaLN_modulation[-1].weight)
            nn.init.zeros_(block.adaLN_modulation[-1].bias)
        nn.init.zeros_(self.final_layer.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.final_layer.adaLN_modulation[-1].bias)
        nn.init.zeros_(self.final_layer.linear.weight)
        nn.init.zeros_(self.decode_final_layer.linear.weight)

    def _with_task_token(self, h: torch.Tensor, mode: str) -> torch.Tensor:
        task = self.task_tokens[MODES[mode]].unsqueeze(0).expand(h.shape[0], -1, -1)
        return torch.cat([task, h], dim=1)

    def _run_block(self, block, h, c, rope_start, key_mask, use_checkpoint):
        if use_checkpoint and self.training:
            def _fn(h_in, c_in):
                return block(h_in, c_in, self.feat_rope, rope_start, key_mask)
            return checkpoint(_fn, h, c, use_reentrant=False)
        return block(h, c, self.feat_rope, rope_start, key_mask)

    def _head(self, h: torch.Tensor, c: torch.Tensor, mode: str) -> torch.Tensor:
        if mode == "decode":
            return self.decode_final_layer(h)
        return self.final_layer(h, c)


class ClassCondBackbone(UnifiedBackbone):
    """Class-conditional backbone.

    The class embedding is added to the timestep embedding (AdaLN) and, from block
    `in_context_start` on, also prepended as `in_context_len` in-context tokens. This happens in all
    three modes; encoding and decoding use the null class (labels=None).
    """

    def __init__(
        self,
        num_classes: int,
        in_context_len: int = 32,
        in_context_start: int = 4,
        class_dropout_prob: float = 0.1,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.in_context_len = in_context_len
        self.in_context_start = in_context_start
        self.y_embedder = LabelEmbedder(num_classes, self.hidden_size, class_dropout_prob)
        self.in_context_posemb = nn.Parameter(torch.zeros(1, in_context_len, self.hidden_size))
        nn.init.normal_(self.y_embedder.embedding_table.weight, std=0.02)
        nn.init.normal_(self.in_context_posemb, std=0.02)

    def forward(
        self,
        h: torch.Tensor,
        t: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        *,
        mode: str,
        use_checkpoint: bool = False,
    ) -> torch.Tensor:
        """h: [B, N, H] input tokens, t: [B], labels: [B] or None for the null class.

        Returns latents [B, N, latent_dim] (encode / denoise) or pixel patches [B, N, p*p*3] (decode).
        """
        B = h.shape[0]
        t_emb = self.t_embedder(t)
        y_emb = self.y_embedder.null(B) if labels is None else self.y_embedder(labels, drop=self.training)
        c = t_emb + y_emb

        h = self._with_task_token(h, mode)
        rope_start = 0
        for i, block in enumerate(self.blocks):
            if i == self.in_context_start:
                context = y_emb.unsqueeze(1).repeat(1, self.in_context_len, 1) + self.in_context_posemb
                h = torch.cat([context, h], dim=1)
                rope_start = self.in_context_len
            h = self._run_block(block, h, c, rope_start, None, use_checkpoint)
        return self._head(h[:, rope_start + 1:], c, mode)


class TextCondBackbone(UnifiedBackbone):
    """Text-conditional backbone.

    `cond` [B, H] (pooled caption or the null vector) is added to the timestep embedding (AdaLN).
    In the generation pass the caption tokens are appended after the latents; padded or dropped
    caption tokens are hidden with a key mask.
    """

    def forward(
        self,
        h: torch.Tensor,
        t: torch.Tensor,
        cond: torch.Tensor,
        *,
        mode: str,
        text_tokens: Optional[torch.Tensor] = None,
        text_mask: Optional[torch.Tensor] = None,
        use_checkpoint: bool = False,
    ) -> torch.Tensor:
        """h: [B, N, H], t: [B], cond: [B, H], text_tokens: [B, L, H], text_mask: [B, L] bool."""
        B, N = h.shape[:2]
        c = self.t_embedder(t) + cond

        h = self._with_task_token(h, mode)
        key_mask = None
        if text_tokens is not None:
            assert mode == "denoise", "text tokens only enter the generation pass"
            h = torch.cat([h, text_tokens.to(h.dtype)], dim=1)
            ones = torch.ones(B, 1 + N, dtype=torch.bool, device=h.device)
            key_mask = torch.cat([ones, text_mask], dim=1)
        for block in self.blocks:
            h = self._run_block(block, h, c, 0, key_mask, use_checkpoint)
        return self._head(h[:, 1:1 + N], c, mode)
