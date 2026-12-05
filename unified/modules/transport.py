"""Flow matching on the linear path x_t = t * x_1 + (1 - t) * x_0 (x_0 noise at t=0, x_1 data at t=1).

The network predicts the clean sample x_1; velocities are derived from it. The timestep sampling and
the ODE solver setup follow SiT (https://github.com/willisma/SiT).
"""

from __future__ import annotations

from typing import Callable

import torch
from torchdiffeq import odeint

# Lower bound on (1 - t) when converting an x-prediction to a velocity.
T_EPS = 0.05


def shift_timesteps(t: torch.Tensor, shift: float) -> torch.Tensor:
    """Timestep shift t -> shift * t / (1 + (shift - 1) * t); shift < 1 moves t towards the noise end."""
    return shift * t / (1.0 + (shift - 1.0) * t)


def sample_timesteps(batch_size: int, device: torch.device, shift: float = 1.0) -> torch.Tensor:
    """Logit-normal timesteps in (0, 1), followed by the timestep shift. Returns [B]."""
    t = torch.sigmoid(torch.randn(batch_size, device=device))
    return shift_timesteps(t, shift)


def interpolate(x0: torch.Tensor, x1: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Point on the path between noise x0 and data x1 at time t [B]. Returns a tensor like x1."""
    t = t.view(-1, *([1] * (x1.dim() - 1)))
    return t * x1 + (1 - t) * x0


def velocity_from_x_pred(x_pred: torch.Tensor, x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Velocity implied by an x_1 prediction at (x_t, t)."""
    t = t.view(-1, *([1] * (x_t.dim() - 1)))
    return (x_pred - x_t) / (1 - t).clamp_min(T_EPS)


def velocity_loss(x_pred: torch.Tensor, x1: torch.Tensor, x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Mean squared error between the predicted and the target velocity."""
    v_target = velocity_from_x_pred(x1, x_t, t)
    v_pred = velocity_from_x_pred(x_pred, x_t, t)
    return ((v_target - v_pred) ** 2).mean(dim=tuple(range(1, x1.dim()))).mean()


@torch.no_grad()
def sample_ode(
    velocity_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    noise: torch.Tensor,
    method: str = "dopri5",
    num_steps: int = 50,
    shift: float = 1.0,
    atol: float = 1e-6,
    rtol: float = 1e-3,
) -> torch.Tensor:
    """Integrate dx/dt = velocity_fn(x, t) from t=0 (noise) to t=1 and return the final sample.

    method: "dopri5" (adaptive; num_steps and shift are ignored) or a fixed-step torchdiffeq solver
    such as "euler", which takes `num_steps` steps on the shifted time grid.
    """
    if method == "dopri5":
        times = torch.tensor([0.0, 1.0])
    else:
        times = shift_timesteps(torch.linspace(0.0, 1.0, num_steps + 1), shift)

    def _fn(t, x):
        return velocity_fn(x, t.to(x.dtype).expand(x.shape[0]))

    # The tolerances are passed as one-element lists so that torchdiffeq evaluates its step-size
    # controller in float64; as scalars they would be demoted to the float32 of the state.
    return odeint(_fn, noise, times.to(noise.device), method=method, atol=[atol], rtol=[rtol])[-1]
