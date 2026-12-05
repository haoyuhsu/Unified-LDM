"""Text-to-image generation helpers and GenEval / DPG-Bench scoring.

Scoring uses the DiffusionBench evaluator packages (https://github.com/End2End-Diffusion/diffusionbench-evals),
installed by `scripts/setup_env.sh --with-t2i-eval`. The prompt sets are the DiffusionBench copies
downloaded by `scripts/prepare_t2i_data.py --eval-sets`.
"""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from typing import List, Optional

import pyarrow as pa
import torch
from PIL import Image

GENEVAL_TAGS = ("single_object", "two_object", "counting", "colors", "position", "color_attr")
# Images per prompt in the DiffusionBench protocol (GenEval: 553 prompts, DPG-Bench: 1065 prompts).
IMAGES_PER_PROMPT = {"geneval": 4, "dpgbench": 4}


def load_benchmark_prompts(data_root: str | Path, name: str) -> List[str]:
    """Unique prompts of a benchmark, read from <data_root>/<name>/val/data-*.arrow."""
    files = sorted((Path(data_root) / name / "val").glob("data-*.arrow"))
    assert files, f"No prompt files under {Path(data_root) / name / 'val'}; run scripts/prepare_t2i_data.py --eval-sets"
    prompts: List[str] = []
    for f in files:
        with pa.memory_map(str(f)) as source:
            for batch in pa.ipc.open_stream(source):
                prompts.extend(batch.column("text").to_pylist())
    return list(dict.fromkeys(prompts))


class GenEvalScorer:
    """GenEval (Mask2Former + CLIP). score() returns one (tag, correct) per image."""

    def __init__(self, device: torch.device):
        from geneval_evaluator import evaluate_pairs, fetch_metadata, load_models

        self._evaluate_pairs = evaluate_pairs
        self.device = str(device)
        self.models = load_models(device=self.device)
        self.metadata = fetch_metadata()

    def score(self, images: List[Image.Image], prompts: List[str]) -> List[tuple]:
        if not images:
            return []
        results = self._evaluate_pairs(
            images=images, metadata_list=[self.metadata[p] for p in prompts],
            models=self.models, device=self.device, show_progress=False,
        )
        return [(r["tag"], bool(r["correct"])) for r in results]


class DPGScorer:
    """DPG-Bench (mPLUG VQA). score() returns one score in [0, 1] per image."""

    def __init__(self, device: torch.device):
        from dpg_evaluator import MPLUG, evaluate_batch, load_dpg_metadata, load_prompt2id

        self._evaluate_batch = evaluate_batch
        self.model = MPLUG(device=str(device))
        self.prompt2id = load_prompt2id()
        self.question_dict = load_dpg_metadata()

    def score(self, images: List[Image.Image], prompts: List[str]) -> List[float]:
        if not images:
            return []
        results = self._evaluate_batch(
            images=images, prompts=prompts, prompt2id=self.prompt2id,
            question_dict=self.question_dict, vqa_fn=self.model.batch_vqa,
        )
        return [float(r["score"]) for r in results]


SCORERS = {"geneval": GenEvalScorer, "dpgbench": DPGScorer}


@torch.no_grad()
def generate_for_prompts(
    model: torch.nn.Module,
    text_encoder,
    prompts: List[str],
    seeds: List[int],
    device: torch.device,
    batch_size: int = 32,
    cfg_scale: float = 6.0,
    method: str = "euler",
    num_steps: int = 50,
    autocast_dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """Generate one image per prompt; image i uses noise seeded by seeds[i]. Returns uint8 [n, H, W, 3] on CPU.

    Sampling runs in float32 unless `autocast_dtype` is given (bf16 for the previews during training).
    """
    out = []
    shape = (model.num_latent_tokens, model.latent_dim)
    for start in range(0, len(prompts), batch_size):
        noise = torch.stack([
            torch.randn(shape, generator=torch.Generator().manual_seed(seed))
            for seed in seeds[start: start + batch_size]
        ]).to(device)
        text_feats, text_mask = text_encoder(prompts[start: start + batch_size])
        with torch.autocast("cuda", dtype=autocast_dtype) if autocast_dtype is not None else nullcontext():
            images = model.generate(
                text_feats, text_mask, cfg_scale=cfg_scale, noise=noise, method=method, num_steps=num_steps,
            )
        out.append((images.float().clamp(0, 1) * 255).round().to(torch.uint8).permute(0, 2, 3, 1).cpu())
    return torch.cat(out) if out else torch.zeros(0, dtype=torch.uint8)
