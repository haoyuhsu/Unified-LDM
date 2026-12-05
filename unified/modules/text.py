"""Text conditioning for the text-to-image model.

FrozenTextEncoder  frozen Qwen3 language model used as a caption feature extractor. It is a plain
                   Python object, kept outside the trainable model (no DDP, EMA or checkpoint entry).
TextConditioner    trainable projection of the caption features into
                     tokens [B, L, H]  in-context caption tokens for the generation pass
                     mask   [B, L]     True = real token (False = padding or dropped caption)
                     pooled [B, H]     vector added to the timestep embedding (AdaLN)
                   A dropped caption (classifier-free guidance) has every token masked and the
                   learned null vector as its pooled vector. The same null vector conditions the
                   encoding and decoding passes.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn as nn

from unified.modules.layers import RMSNorm

# Qwen3 has no BOS token, so the first token of a raw caption becomes an attention sink: its
# feature has a far larger norm than the others and is nearly the same for every caption. The chat
# prefix takes that role instead and is dropped from the features; "<|im_end|>" is kept as the last
# caption token and is the one that gets pooled.
CHAT_PREFIX = "<|im_start|>user\n"
CHAT_SUFFIX = "<|im_end|>"


class FrozenTextEncoder:
    def __init__(
        self,
        name: str = "Qwen/Qwen3-0.6B",
        max_length: int = 256,
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ):
        from transformers import AutoModel, AutoTokenizer
        from transformers.utils import logging as transformers_logging

        transformers_logging.set_verbosity_error()
        transformers_logging.disable_progress_bar()
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name, dtype=dtype).to(device).eval()
        self.model.requires_grad_(False)
        self.max_length = max_length
        self.device = device
        self.pad_id = self.tokenizer.pad_token_id
        self.prefix = self.tokenizer(CHAT_PREFIX, add_special_tokens=False)["input_ids"]
        self.suffix = self.tokenizer(CHAT_SUFFIX, add_special_tokens=False)["input_ids"]
        self.hidden_size = self.model.config.hidden_size

    @torch.no_grad()
    def __call__(self, captions: List[str]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode captions. Returns float32 features [B, L, hidden_size] and a bool mask [B, L].

        L is the longest caption in the batch (at most max_length). An empty caption has no tokens.
        """
        caption_ids = self.tokenizer(
            captions, add_special_tokens=False, truncation=True,
            max_length=self.max_length - len(self.suffix),
        )["input_ids"]
        seqs = [ids + self.suffix if ids else [] for ids in caption_ids]
        L = max(1, max(len(s) for s in seqs))
        P = len(self.prefix)
        input_ids = torch.full((len(seqs), P + L), self.pad_id, dtype=torch.long)
        attention_mask = torch.zeros(len(seqs), P + L, dtype=torch.long)
        for i, s in enumerate(seqs):
            input_ids[i, : P + len(s)] = torch.tensor(self.prefix + s, dtype=torch.long)
            attention_mask[i, : P + len(s)] = 1
        input_ids, attention_mask = input_ids.to(self.device), attention_mask.to(self.device)

        hidden = self.model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        return hidden[:, P:].float(), attention_mask[:, P:].bool()


class TextConditioner(nn.Module):
    def __init__(self, text_dim: int, hidden_size: int, max_len: int = 256, drop_prob: float = 0.1):
        super().__init__()
        self.drop_prob = drop_prob
        self.norms = nn.ModuleList([RMSNorm(text_dim)])  # a one-element list: checkpoint key `norms.0`
        self.proj = nn.Sequential(
            nn.Linear(text_dim, hidden_size),
            nn.GELU(approximate="tanh"),
            nn.Linear(hidden_size, hidden_size),
        )
        # Caption tokens get no rotary embedding in the backbone; this table gives them an order.
        self.pos = nn.Parameter(torch.zeros(1, max_len, hidden_size))
        self.pool_mlp = nn.Sequential(
            nn.Linear(text_dim, hidden_size), nn.SiLU(), nn.Linear(hidden_size, hidden_size),
        )
        self.null_pooled = nn.Parameter(torch.zeros(hidden_size))
        nn.init.normal_(self.pos, std=0.02)
        nn.init.normal_(self.null_pooled, std=0.02)

    def null(self, batch_size: int) -> torch.Tensor:
        """Learned null condition vector. Returns [B, H]."""
        return self.null_pooled.unsqueeze(0).expand(batch_size, -1)

    def forward(
        self, feats: torch.Tensor, mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """feats: [B, L, text_dim], mask: [B, L] bool. Returns tokens [B, L, H], mask, pooled [B, H]."""
        B, L, _ = feats.shape
        assert L <= self.pos.shape[1], f"caption length {L} exceeds the position table ({self.pos.shape[1]})"
        h = self.norms[0](feats)
        tokens = self.proj(h) + self.pos[:, :L]
        last = (mask.sum(1) - 1).clamp_min(0)
        pooled = self.pool_mlp(h[torch.arange(B, device=h.device), last])
        empty = ~mask.any(dim=1)
        pooled = torch.where(empty[:, None], self.null(B).to(pooled.dtype), pooled)
        return tokens, mask, pooled

    def drop(
        self, tokens: torch.Tensor, mask: torch.Tensor, pooled: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Classifier-free guidance dropout (training only): each caption is dropped w.p. drop_prob."""
        if not self.training or self.drop_prob <= 0:
            return tokens, mask, pooled
        B = tokens.shape[0]
        dropped = torch.rand(B, device=tokens.device) < self.drop_prob
        mask = mask & ~dropped[:, None]
        pooled = torch.where(dropped[:, None], self.null(B).to(pooled.dtype), pooled)
        return tokens, mask, pooled
