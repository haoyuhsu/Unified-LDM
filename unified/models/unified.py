"""UNIFIED: one diffusion transformer that encodes, generates and decodes images.

    encode    z = E(x)          patches in, latents out      conditioned on t = 1
    decode    x = D(z)          latents in, pixels out       conditioned on the learned decoding timestep
    generate  z_1 = G(z_t, t)   noisy latents in, x-prediction out, conditioned on t and the class / caption

All three passes run through the same backbone (unified/modules/backbone.py). This file holds the
class-conditional (ImageNet) model; the text-to-image model in unified_t2i.py changes only the
conditioning of the generation pass.

Some attribute names are kept from earlier versions of the code so that the released checkpoints
load unchanged:
    encoder             the shared backbone (used for encoding, generation and decoding)
    encoder_layer_norm  LayerNorm on the latent outputs (encoding and generation)
    encoder.up_sample   linear projection of latents to the hidden size
    latent_tokens       learned position embedding added to latent inputs
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from unified.modules.backbone import ClassCondBackbone
from unified.modules.layers import rope_positions, sincos_1d
from unified.modules.patch_embed import PatchEmbed
from unified.modules.transport import (
    interpolate,
    sample_ode,
    sample_timesteps,
    velocity_from_x_pred,
    velocity_loss,
)

# name -> (depth, hidden size, attention heads)
MODEL_SIZES = {
    "T": (12, 528, 12),
    "S": (12, 720, 12),
    "B": (12, 984, 12),
}

# Parameters optimized with AdamW; all other weight matrices are optimized with Muon.
ADAMW_PARAM_KEYS = ("patch_embed", "final_layer", "in_context_posemb", "latent_tokens", "task_tokens", "text_cond")

# Timestep value that selects the learned decoding embedding (any t < 0 does).
DECODE_T = -1.0


class Unified(nn.Module):
    """Class-conditional UNIFIED model."""

    def __init__(self, cfg: dict):
        super().__init__()
        self.depth, self.hidden_size, self.num_heads = MODEL_SIZES[cfg["size"]]
        self.image_size = int(cfg.get("image_size", 256))
        self.patch_size = int(cfg.get("patch_size", 16))
        self.latent_dim = int(cfg.get("latent_dim", 32))
        self.grid = self.image_size // self.patch_size
        # Token grid whose position range is used; differs from `grid` only after a resolution change.
        self.base_grid = int(cfg.get("base_grid", self.grid))
        self.num_latent_tokens = self.grid**2

        self.timestep_shift = float(cfg.get("timestep_shift", 1.0))
        self.noising_t_start = float(cfg.get("noising_t_start", 0.7))
        self.flow_steps = int(cfg.get("flow_steps", 12))
        self.flow_chunk = int(cfg.get("flow_chunk", 4))
        self.grad_checkpoint = bool(cfg.get("grad_checkpoint", True))

        self.patch_embed = PatchEmbed(self.image_size, self.patch_size, self.hidden_size, self.base_grid)
        self.encoder = self._build_backbone(cfg)
        self.encoder_layer_norm = nn.LayerNorm(self.latent_dim)
        latent_pos = sincos_1d(self.hidden_size, np.arange(self.num_latent_tokens, dtype=np.float64))
        self.latent_tokens = nn.Parameter(torch.from_numpy(latent_pos).float().unsqueeze(0))

    def _backbone_kwargs(self) -> dict:
        return dict(
            hidden_size=self.hidden_size,
            depth=self.depth,
            num_heads=self.num_heads,
            latent_dim=self.latent_dim,
            pixel_patch_dim=self.patch_size**2 * 3,
            rope_positions=rope_positions(self.grid, self.base_grid),
        )

    def _build_backbone(self, cfg: dict) -> nn.Module:
        self.num_classes = int(cfg.get("num_classes", 1000))
        return ClassCondBackbone(
            num_classes=self.num_classes,
            in_context_len=int(cfg.get("in_context_len", 32)),
            in_context_start=int(cfg.get("in_context_start", 4)),
            **self._backbone_kwargs(),
        )

    def optimizer_param_groups(self) -> Tuple[List[nn.Parameter], List[nn.Parameter]]:
        """Split the trainable parameters into (Muon, AdamW) groups."""
        muon, adamw = [], []
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            use_adamw = param.dim() < 2 or any(key in name for key in ADAMW_PARAM_KEYS)
            (adamw if use_adamw else muon).append(param)
        return muon, adamw

    # ------------------------------------------------------------------
    # Tokenizer: encode / decode
    # ------------------------------------------------------------------

    def _null_condition(self, batch_size: int):
        """Condition of the encoding / decoding passes (the null class)."""
        return None

    def _embed_latents(self, z: torch.Tensor) -> torch.Tensor:
        return self.encoder.up_sample(z) + self.latent_tokens

    def unpatchify(self, patches: torch.Tensor) -> torch.Tensor:
        """[B, N, p*p*3] -> [B, 3, H, W]."""
        B, p, g = patches.shape[0], self.patch_size, self.grid
        x = patches.reshape(B, g, g, p, p, 3)
        return torch.einsum("nhwpqc->nchpwq", x).reshape(B, 3, g * p, g * p)

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        """images: [B, 3, H, W] in [0, 1]. Returns latents [B, N, latent_dim]."""
        B = images.shape[0]
        t = torch.ones(B, device=images.device)
        z = self.encoder(self.patch_embed(images), t, self._null_condition(B), mode="encode")
        return self.encoder_layer_norm(z)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """z: [B, N, latent_dim]. Returns images [B, 3, H, W] (unclamped)."""
        B = z.shape[0]
        t = torch.full((B,), DECODE_T, device=z.device)
        patches = self.encoder(self._embed_latents(z), t, self._null_condition(B), mode="decode")
        return self.unpatchify(patches)

    @torch.no_grad()
    def reconstruct(self, images: torch.Tensor) -> torch.Tensor:
        """Encode then decode. Returns images in [0, 1]."""
        return self.decode(self.encode(images)).clamp(0, 1)

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def _noise_latents(self, z: torch.Tensor, prob: float = 0.5) -> torch.Tensor:
        """Decoder-input augmentation: with probability `prob`, replace z by a lightly noised z_t."""
        B = z.shape[0]
        mask = (torch.rand(B, device=z.device) < prob).view(B, 1, 1)
        x0 = torch.randn_like(z)
        t = torch.rand(B, device=z.device) * (1.0 - self.noising_t_start) + self.noising_t_start
        return torch.where(mask, interpolate(x0, z, t.to(z.dtype)), z)

    def _predict_x(self, z_t: torch.Tensor, t: torch.Tensor, labels: Optional[torch.Tensor]) -> torch.Tensor:
        """Generation pass: x-prediction (clean latents) for noisy latents z_t at time t."""
        out = self.encoder(
            self._embed_latents(z_t), t, labels, mode="denoise", use_checkpoint=self.grad_checkpoint,
        )
        return self.encoder_layer_norm(out)

    def _flow_loss(self, z: torch.Tensor, predict) -> torch.Tensor:
        """Flow-matching loss summed over `flow_steps` noise / timestep draws per latent.

        The draws are processed `flow_chunk` at a time; predict(z_t, t, k) returns the x-prediction
        for a chunk in which the batch is repeated k times.
        """
        B = z.shape[0]
        chunks = [self.flow_chunk] * (self.flow_steps // self.flow_chunk)
        if self.flow_steps % self.flow_chunk:
            chunks.append(self.flow_steps % self.flow_chunk)
        loss = 0.0
        for k in chunks:
            t = torch.cat([sample_timesteps(B, z.device, self.timestep_shift) for _ in range(k)]).to(z.dtype)
            x1 = z.repeat(k, 1, 1)
            x_t = interpolate(torch.randn_like(x1), x1, t)
            loss = loss + k * velocity_loss(predict(x_t, t, k), x1, x_t, t)
        return loss

    def forward(self, images: torch.Tensor, labels: torch.Tensor) -> dict:
        """Training pass. Returns the reconstruction `recon` and the flow-matching loss `flow_loss`.

        The latents are detached before the generation pass: the flow-matching loss treats them as
        fixed targets and sends no gradient back through the encoding pass. The shared weights still
        receive gradients from both the reconstruction and the flow-matching loss.
        """
        z = self.encode(images)
        recon = self.decode(self._noise_latents(z))
        flow_loss = self._flow_loss(z.detach(), lambda z_t, t, k: self._predict_x(z_t, t, labels.repeat(k)))
        return {"recon": recon, "flow_loss": flow_loss}

    # ------------------------------------------------------------------
    # Sampling
    # ------------------------------------------------------------------

    @torch.no_grad()
    def generate(
        self,
        labels: torch.Tensor,
        cfg_scale: float = 1.0,
        cfg_interval: Sequence[float] = (0.0, 1.0),
        noise: Optional[torch.Tensor] = None,
        method: str = "dopri5",
        num_steps: int = 50,
    ) -> torch.Tensor:
        """Sample images for class labels [B]. Returns [B, 3, H, W] in [0, 1].

        Classifier-free guidance is applied to the x-predictions for t inside `cfg_interval`.
        """
        B, device = labels.shape[0], labels.device
        if noise is None:
            noise = torch.randn(B, self.num_latent_tokens, self.latent_dim, device=device)
        null_labels = torch.full_like(labels, self.num_classes)
        low, high = cfg_interval

        def velocity(z_t, t):
            if cfg_scale <= 1.0:
                return velocity_from_x_pred(self._predict_x(z_t, t, labels), z_t, t)
            x_pred = self._predict_x(torch.cat([z_t, z_t]), torch.cat([t, t]), torch.cat([labels, null_labels]))
            x_cond, x_uncond = x_pred.chunk(2, dim=0)
            in_interval = (t < high) & ((low == 0.0) | (t > low))
            scale = torch.where(in_interval, cfg_scale, 1.0).view(-1, 1, 1)
            return velocity_from_x_pred(x_uncond + scale * (x_cond - x_uncond), z_t, t)

        z = sample_ode(velocity, noise, method=method, num_steps=num_steps, shift=self.timestep_shift)
        return self.decode(z).clamp(0, 1)
