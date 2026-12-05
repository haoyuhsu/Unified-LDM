"""YAML config loading with command-line dotlist overrides (e.g. training.epochs=10)."""

from __future__ import annotations

from typing import List, Optional

from omegaconf import OmegaConf


def load_config(path: str, overrides: Optional[List[str]] = None) -> dict:
    cfg = OmegaConf.load(path)
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(overrides))
    return OmegaConf.to_container(cfg, resolve=True)
