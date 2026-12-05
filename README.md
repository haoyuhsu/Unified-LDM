<h1 align="center">UNIFIED: Single-Transformer Latent Diffusion</h1>

<p align="center">
  <a href="https://haoyuhsu.github.io/Unified-LDM/"><img alt="Project page" src="https://img.shields.io/badge/%F0%9F%8C%90%20Project-Page-1f4a8a"></a>
  <a href="https://arxiv.org/abs/2611.29064"><img alt="arXiv" src="https://img.shields.io/badge/arXiv-2611.29064-b31b1b"></a>
  <!-- <img alt="Code" src="https://img.shields.io/badge/Code-coming%20soon-d1553c"> -->
</p>

<p align="center"><b>Three networks. One transformer.</b></p>

<p align="center">
  <a href="https://haoyuhsu.github.io/">Hao-Yu Hsu</a>,
  <a href="https://shenlong.web.illinois.edu/">Shenlong Wang</a>,
  <a href="https://www.alexander-schwing.de/">Alexander G. Schwing</a><br>
  University of Illinois Urbana-Champaign
</p>

<p align="center"><i><b>UNIFIED</b> encodes, generates, and decodes images with one diffusion transformer.<br>Every backbone weight is shared, and the model trains in a single stage, without DINO or GAN supervision.</i></p>

<p align="center">
  <a href="https://haoyuhsu.github.io/Unified-LDM/"><img src="assets/teaser.gif" alt="Animation: the encoder, generator and decoder of latent diffusion fuse into a single UNIFIED network. Rows of generated images then slide past with two results for UNIFIED-B: gFID 2.08 on ImageNet 256×256 with 215M parameters, and GenEval 0.87 on text-to-image at 512×512 with 218M parameters." width="720"></a>
</p>
<p align="center"><sub>Three networks fuse into one. UNIFIED-B: gFID 2.08 on ImageNet-1K 256×256 (215M), GenEval 0.87 on text-to-image at 512×512 (218M).</sub></p>


## 💡 Idea

UNIFIED casts encoding, generation, and decoding as position-aligned sequence maps over one fully shared diffusion transformer, distinguished only by a mode token and the timestep.

**Key takeaway:**
- **The decoder need not be a separate network.** One diffusion transformer can encode, generate, and decode with every backbone weight shared, and it improves generation over UNITE at about 60M, 115M, and 215M parameters.
- **Decoder parameters are better spent in the shared backbone.** At a fixed Tiny budget, moving UNITE's parameters from the decoder to the generative encoder improves gFID from 5.01 to 3.00, and removing the standalone decoder improves it further, to 2.78.
- **How the three modes are specified matters as much as sharing the weights.** Position alignment restores reconstruction, encoding at *t* = 1 matches what the encoder reads, and a learned decoding timestep removes the conflict between decoding and generation at the clean endpoint.

## 📊 Results

### Class-conditional ImageNet-1K 256×256

With the same parameter budget and training recipe, UNIFIED outperforms both the separate-network pipeline (encoder, generator, and decoder trained as three networks) and UNITE (shared encoder and generator with a standalone decoder) at every model size.

<p align="center">
  <img src="assets/bar_gfid.png" alt="Bar chart of gFID on ImageNet-1K 256×256, lower is better. Tiny: UNITE 3.00 at 61M, UNIFIED 2.78 at 62M. Small: Separate 5.17 at 113M, UNITE 2.76 at 117M, UNIFIED 2.43 at 116M. Base: Separate 3.96 at 222M, UNITE 2.23 at 217M, UNIFIED 2.08 at 215M." width="560">
</p>
<p align="center"><sub>gFID ↓ at three model sizes; bar labels give the total trainable parameters.</sub></p>

Against published models under 250M parameters, UNIFIED-S outperforms every pixel-space model of similar size, and UNIFIED-B has the lowest gFID of any model under 250M parameters, without auxiliary DINO features.

| Size     | Method            | Networks        | Diffuses in    | Params | gFID ↓   | IS ↑      |
|----------|-------------------|-----------------|----------------|-------:|---------:|----------:|
| ≤100M    | UNITE-T\*         | Gen. + Dec.     | Dynamic latent |    61M |     3.00 |     272.4 |
|          | **UNIFIED-T**     | Gen.            | Dynamic latent |    62M | **2.78** | **280.1** |
| 100–150M | JiT-B/16          | Gen.            | Pixels         |   131M |     3.66 |     275.1 |
|          | PixelREPA-B/16    | Gen. + VFM      | Pixels         |   131M |     3.17 |     284.6 |
|          | JiT-B/16 + RG     | Gen.            | Pixels         |   131M |     2.96 |     251.1 |
|          | UNITE-S\*         | Gen. + Dec.     | Dynamic latent |   117M |     2.76 |     283.9 |
|          | **UNIFIED-S**     | Gen.            | Dynamic latent |   116M | **2.43** | **295.9** |
| 150–250M | PixelU-B/16       | Gen. + VFM      | Pixels         |   164M |     3.40 |     276.0 |
|          | DSD               | Gen. + VFM      | Dynamic latent |   205M |     3.35 |     255.0 |
|          | REPA-B, two-stage | Gen. + AE + VFM | Frozen latent  |   214M |     2.15 |     268.3 |
|          | UNITE-B\*         | Gen. + Dec.     | Dynamic latent |   217M |     2.23 |     282.1 |
|          | **UNIFIED-B**     | Gen.            | Dynamic latent |   215M | **2.08** | **314.4** |

<sub>\* UNITE trained under our protocol. AE: pretrained autoencoder. VFM: pretrained vision foundation model (DINO). Dynamic latent: a latent learned jointly with the generator.</sub>

### Text-to-image

The same recipe extends to text: swap the class embedding for a text encoder and train from scratch, with no pretrained VAE. At 512×512, UNIFIED-B reaches a **GenEval score of 0.87 with only 218M parameters**, above models with 1.1B–1.2B parameters such as DeCo-XXL/16 (0.86).

<p align="center">
  <img src="assets/t2i_512.jpg" alt="Twelve 512×512 text-to-image samples from UNIFIED-B: a panda with aviator glasses, a gecko in a train conductor's hat, a wooden owl holding a globe, a raccoon detective with a microscope, a snowy mountain reflected in a lake, a red-haired queen, blueberry ice cream, a lighthouse in a thunderstorm, a jellyfish in a starry sky, Baby Yoda drinking soup, Darth Vader with a red lightsaber, and Keanu Reeves as John Wick." width="860">
</p>
<p align="center"><sub>UNIFIED-B (218M) at 512×512, 50 Euler steps, guidance scale 6.0.</sub></p>

See the [paper](https://arxiv.org/abs/2611.29064) and the [project page](https://haoyuhsu.github.io/Unified-LDM/) for the design path, compute budgets, and full text-to-image benchmarks.

## 📦 Release

**Inference**

- [x] Environment setup
- [x] ImageNet-1K 256×256 checkpoint: UNIFIED-B, 200 epochs
- [x] ImageNet-1K sampling and evaluation code (gFID, IS)
- [x] Text-to-image 512×512 checkpoint: UNIFIED-B, fine-tuned at 512×512 (before the BLIP-3o-60K fine-tune)
- [x] Text-to-image sampling and evaluation code (GenEval, DPG-Bench)

**Training**

- [x] ImageNet-1K data preparation
- [x] ImageNet-1K training code and config
- [x] Text-to-image data preparation (256×256; 512×512 optional) and pretrained weights
- [x] Text-to-image 256×256 training code and config (256×256 → 512×512 adaptation optional)

## 🛠️ Installation

```bash
git clone https://github.com/haoyuhsu/Unified-LDM.git
cd Unified-LDM
bash scripts/setup_env.sh                   # creates the conda environment `unified`
conda activate unified
```

The same environment serves class-conditional ImageNet and text-to-image, for both training and inference. It installs PyTorch 2.10 with CUDA 12.8 wheels; set `TORCH_INDEX_URL` for another CUDA version. Add `--with-t2i-eval` to also install the GenEval and DPG-Bench evaluators.

## 🚀 Inference

### Checkpoints

| Model | Task | Resolution | Params | File |
|---|---|---|---:|---|
| UNIFIED-B | ImageNet-1K, class-conditional (200 epochs) | 256×256 | 215M | [`unified_b_imagenet256.safetensors`](https://huggingface.co/haoyuhsu/Unified-LDM-release) |
| UNIFIED-B | Text-to-image | 512×512 | 218M | [`unified_b_t2i512.safetensors`](https://huggingface.co/haoyuhsu/Unified-LDM-release) |

```bash
hf download haoyuhsu/Unified-LDM-release unified_b_imagenet256.safetensors unified_b_t2i512.safetensors --local-dir weights
```

The text-to-image checkpoint is the 512×512 model before the BLIP-3o-60K fine-tune; the GenEval score of 0.87 reported above is measured after that fine-tune. The text encoder (Qwen3-0.6B) is downloaded from the Hugging Face Hub on first use.

### ImageNet-1K 256×256

Evaluate gFID and IS on 50K samples with UNIFIED-B:

```bash
bash scripts/download_fid_stats.sh          # Inception weights and reference statistics -> weights/fid
torchrun --nproc_per_node=8 eval_imagenet.py --config configs/imagenet_unified_b.yaml \
    --ckpt weights/unified_b_imagenet256.safetensors --cfg-scale 2.0
```

The released checkpoint gives gFID 2.08 and IS 314 on average.

### Text-to-image 512×512

```bash
python sample_t2i.py --config configs/t2i_unified_b_512.yaml \
    --ckpt weights/unified_b_t2i512.safetensors \
    --prompt "a corgi wearing sunglasses on a beach at sunset" "an astronaut riding a horse, oil painting"
```

Sampling defaults to 50 Euler steps with guidance scale 6.0. To run GenEval and DPG-Bench:

```bash
bash scripts/setup_env.sh --with-t2i-eval   # once, if the evaluators are not installed yet
python scripts/prepare_t2i_data.py --out-root data/t2i --eval-sets
torchrun --nproc_per_node=8 eval_t2i.py --config configs/t2i_unified_b_512.yaml \
    --ckpt weights/unified_b_t2i512.safetensors --data-root data/t2i
```

## 🏋️ Training

All training scripts take a YAML config. The configs assume 8 NVIDIA RTX PRO 6000 Blackwell (96 GB) GPUs; with different GPU configurations, adjust `training.grad_accum_steps` so that `total_batch_size = GPUs × per-GPU batch × grad_accum_steps` still holds.

### ImageNet-1K 256×256

```bash
bash scripts/prepare_imagenet.sh /path/to/imagenet      # -> /path/to/imagenet/train/<class>/*.JPEG
bash scripts/download_fid_stats.sh                      # for the gFID evaluation during training

torchrun --nproc_per_node=8 train_imagenet.py --config configs/imagenet_unified_b.yaml \
    --data-path /path/to/imagenet/train --output-dir results/imagenet_unified_b
```

Resume with `--resume results/imagenet_unified_b/checkpoints/last.pt`. Training checkpoints (`.pt`) can be passed directly to the sampling and evaluation scripts, which use their EMA weights.

### Text-to-image

**Data.** The 256×256 stage trains on the BLIP3o pre-training data:

```bash
python scripts/prepare_t2i_data.py --out-root data/t2i --train --eval-sets
```

**256×256 stage.** Trained from scratch, with no pretrained VAE:

```bash
torchrun --nproc_per_node=8 train_t2i.py --config configs/t2i_unified_b_256.yaml \
    --output-dir results/t2i_unified_b_256 data.root=data/t2i/blip3o-256
```

**512×512 stage (optional).** Build the 512×512 shards, convert a 256×256 checkpoint to the 512×512 token grid, and continue training from it:

```bash
for split in journeydb long-caption short-caption; do
    python scripts/prepare_t2i_512.py --split $split --out-root data/t2i
done
python scripts/convert_t2i_ckpt_512.py --src results/t2i_unified_b_256/checkpoints/step_0200000.pt \
    --config configs/t2i_unified_b_512.yaml --out weights/t2i_unified_b_512_init.safetensors
torchrun --nproc_per_node=8 train_t2i.py --config configs/t2i_unified_b_512.yaml \
    --output-dir results/t2i_unified_b_512 --init-from weights/t2i_unified_b_512_init.safetensors \
    data.root=data/t2i/blip3o-512
```

## 🙏 Acknowledgements

This codebase builds upon [UNITE](https://github.com/ShivamDuggal4/UNITE-tokenization-generation) and [DiffusionBench](https://github.com/End2End-Diffusion/diffusion-bench). We thank the authors for their code release.

## 📖 Citation

If you find this work useful, please consider citing:

```bibtex
@article{hsu2026unified,
  title   = {Single-Transformer Latent Diffusion},
  author  = {Hsu, Hao-Yu and Wang, Shenlong and Schwing, Alexander G},
  journal = {arXiv preprint arXiv:2611.29064},
  year    = {2026}
}
```

## 📄 License

The code and the released checkpoints are licensed under the [MIT License](LICENSE).
