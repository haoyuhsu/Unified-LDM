"""Console / file logging and optional Weights & Biases logging (rank 0 only)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from unified.utils.distributed import is_main_process

_wandb = None


def setup_logging(log_dir: Optional[str | Path] = None) -> logging.Logger:
    """Log INFO to stdout (and <log_dir>/log.txt) on rank 0; other ranks only log warnings."""
    handlers = [logging.StreamHandler()]
    if log_dir is not None and is_main_process():
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(Path(log_dir) / "log.txt"))
    logging.basicConfig(
        level=logging.INFO if is_main_process() else logging.WARNING,
        format="[%(asctime)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=handlers,
        force=True,
    )
    for name in ("httpx", "httpcore", "huggingface_hub", "urllib3"):
        logging.getLogger(name).setLevel(logging.WARNING)
    return logging.getLogger("unified")


def init_wandb(project: str, name: str, config: dict) -> None:
    """Start a W&B run on rank 0. Without this call, log_metrics only skips W&B."""
    global _wandb
    if not is_main_process():
        return
    import wandb

    wandb.init(project=project, name=name, config=config)
    _wandb = wandb


def log_metrics(metrics: dict, step: int) -> None:
    if _wandb is not None:
        _wandb.log(metrics, step=step)


def log_images(key: str, images, step: int, caption: Optional[str] = None) -> None:
    """Log a [3, H, W] image tensor in [0, 1] (e.g. a grid) to W&B."""
    if _wandb is not None:
        array = images.detach().float().clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).cpu().numpy()
        _wandb.log({key: _wandb.Image(array, caption=caption)}, step=step)
