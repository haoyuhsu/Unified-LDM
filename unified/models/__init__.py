from unified.models.unified import MODEL_SIZES, Unified
from unified.models.unified_t2i import UnifiedT2I


def build_model(model_cfg: dict) -> Unified:
    """Build the model described by the `model` section of a config."""
    conditioning = model_cfg.get("conditioning", "class")
    if conditioning == "class":
        return Unified(model_cfg)
    if conditioning == "text":
        return UnifiedT2I(model_cfg)
    raise ValueError(f"Unknown model.conditioning '{conditioning}' (expected 'class' or 'text')")


__all__ = ["MODEL_SIZES", "Unified", "UnifiedT2I", "build_model"]
