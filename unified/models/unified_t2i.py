"""Text-to-image UNIFIED model.

Same encoding and decoding passes as the class-conditional model, run with a learned null
condition, so the latent space never sees text. Only the generation pass is conditioned on the
caption: its tokens are appended after the latents, and a pooled caption vector enters AdaLN.
The frozen text encoder (unified/modules/text.py) lives outside this module.
"""

from __future__ import annotations

from typing import Optional, Sequence

import torch
import torch.nn as nn

from unified.models.unified import Unified
from unified.modules.backbone import TextCondBackbone
from unified.modules.text import TextConditioner
from unified.modules.transport import sample_ode, velocity_from_x_pred


class UnifiedT2I(Unified):
    def __init__(self, cfg: dict):
        super().__init__(cfg)
        text_cfg = dict(cfg.get("text", {}))
        self.text_cond = TextConditioner(
            text_dim=int(text_cfg.get("text_dim", 1024)),
            hidden_size=self.hidden_size,
            max_len=int(text_cfg.get("max_len", 256)),
            drop_prob=float(text_cfg.get("drop_prob", 0.1)),
        )

    def _build_backbone(self, cfg: dict) -> nn.Module:
        return TextCondBackbone(**self._backbone_kwargs())

    def _null_condition(self, batch_size: int) -> torch.Tensor:
        return self.text_cond.null(batch_size)

    def _predict_x(
        self,
        z_t: torch.Tensor,
        t: torch.Tensor,
        cond: torch.Tensor,
        text_tokens: Optional[torch.Tensor] = None,
        text_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Generation pass; without text tokens it is the unconditional pass."""
        out = self.encoder(
            self._embed_latents(z_t), t, cond, mode="denoise",
            text_tokens=text_tokens, text_mask=text_mask, use_checkpoint=self.grad_checkpoint,
        )
        return self.encoder_layer_norm(out)

    def forward(self, images: torch.Tensor, text_feats: torch.Tensor, text_mask: torch.Tensor) -> dict:
        """Training pass. text_feats [B, L, text_dim] and text_mask [B, L] come from FrozenTextEncoder."""
        z = self.encode(images)
        recon = self.decode(self._noise_latents(z))
        tokens, mask, pooled = self.text_cond(text_feats, text_mask)

        def predict(z_t, t, k):
            # Caption dropout is drawn after the repeat, so every flow draw gets its own.
            tok_k, mask_k, pooled_k = self.text_cond.drop(
                tokens.repeat(k, 1, 1), mask.repeat(k, 1), pooled.repeat(k, 1),
            )
            return self._predict_x(z_t, t, pooled_k, tok_k, mask_k)

        return {"recon": recon, "flow_loss": self._flow_loss(z.detach(), predict)}

    @torch.no_grad()
    def generate(
        self,
        text_feats: torch.Tensor,
        text_mask: torch.Tensor,
        cfg_scale: float = 6.0,
        cfg_interval: Sequence[float] = (0.0, 1.0),
        noise: Optional[torch.Tensor] = None,
        method: str = "euler",
        num_steps: int = 50,
    ) -> torch.Tensor:
        """Sample images for encoded captions. Returns [B, 3, H, W] in [0, 1]."""
        B, device = text_feats.shape[0], text_feats.device
        tokens, mask, pooled = self.text_cond(text_feats, text_mask)
        null = self.text_cond.null(B)
        if noise is None:
            noise = torch.randn(B, self.num_latent_tokens, self.latent_dim, device=device)
        low, high = cfg_interval

        def velocity(z_t, t):
            x_cond = self._predict_x(z_t, t, pooled, tokens, mask)
            if cfg_scale <= 1.0:
                return velocity_from_x_pred(x_cond, z_t, t)
            x_uncond = self._predict_x(z_t, t, null)
            in_interval = (t < high) & ((low == 0.0) | (t > low))
            scale = torch.where(in_interval, cfg_scale, 1.0).view(-1, 1, 1)
            return velocity_from_x_pred(x_uncond + scale * (x_cond - x_uncond), z_t, t)

        z = sample_ode(velocity, noise, method=method, num_steps=num_steps, shift=self.timestep_shift)
        return self.decode(z).clamp(0, 1)
