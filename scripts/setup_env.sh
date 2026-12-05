#!/usr/bin/env bash
# Create the `unified` conda environment used by every script in this repository
# (ImageNet-1K and text-to-image, training and inference).
#
#   bash scripts/setup_env.sh                  # core environment
#   bash scripts/setup_env.sh --with-t2i-eval  # also install the GenEval / DPG-Bench evaluators
#
# Set TORCH_INDEX_URL to match your CUDA version (default: CUDA 12.8 wheels).
set -euo pipefail

ENV_NAME="${ENV_NAME:-unified}"
TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}"
WITH_T2I_EVAL=0
for arg in "$@"; do
    case "$arg" in
        --with-t2i-eval) WITH_T2I_EVAL=1 ;;
        *) echo "unknown argument: $arg" >&2; exit 1 ;;
    esac
done

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$(conda info --base)/etc/profile.d/conda.sh"

conda create -n "$ENV_NAME" python=3.10 -y
conda activate "$ENV_NAME"

# Training uses torch.optim.Muon; the code is tested with torch 2.10.
pip install torch==2.10.0 torchvision==0.25.0 --index-url "$TORCH_INDEX_URL"
pip install -r "$REPO_ROOT/requirements.txt"

if [[ "$WITH_T2I_EVAL" == "1" ]]; then
    # GenEval (Mask2Former + CLIP) and DPG-Bench (mPLUG) evaluators from DiffusionBench.
    EVALS="git+https://github.com/End2End-Diffusion/diffusionbench-evals.git@01c437fe"
    pip install pandas \
        "geneval-evaluator @ ${EVALS}#subdirectory=geneval" \
        "dpg-evaluator @ ${EVALS}#subdirectory=dpgbench"
fi

echo "Environment '$ENV_NAME' is ready: conda activate $ENV_NAME"
