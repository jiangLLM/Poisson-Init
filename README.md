<h1 align="center">Poisson-Init</h1>

<p align="center">
  <strong>Poisson-Kernel Attention Initialization for Sparse MoE Pretraining</strong>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.12933"><img src="https://img.shields.io/badge/arXiv-2612.12933-B31B1B?style=flat&amp;logo=arxiv&amp;logoColor=white" alt="Paper on arXiv"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green?style=flat" alt="Source license: MIT"></a>
  <img src="https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB?style=flat&amp;logo=python&amp;logoColor=white" alt="Python 3.11 | 3.12">
  <img src="https://img.shields.io/badge/PyTorch-2.6%2B-EE4C2C?style=flat&amp;logo=pytorch&amp;logoColor=white" alt="PyTorch 2.6+">
</p>

<p align="center">
  <a href="docs/quickstart.md">Drop-in Quickstart</a> ·
  <a href="docs/reproducing_table1.md">Reproducing Table 1</a> ·
  <a href="docs/ablations.md">Ablations (Tables 2 &amp; 4)</a> ·
  <a href="configs/table1/">Table 1 Configs</a> ·
  <a href="CITATION.bib">BibTeX</a>
</p>

## 🔥 News

- **[2026.12]** Paper is live on arXiv: [*Poisson-Kernel Attention Initialization for Sparse MoE Pretraining*](https://arxiv.org/abs/2612.12933).
- **[2026.12]** Code released, including the standalone drop-in `poisson_init` module (for MHA, GQA, MLA, and partial RoPE) and one-command launchers for **Poisson Init** and all **Table 1 baselines** (`Base`, `ShortConv`, `LLAL`, `PosChannel`).

## Overview

In fine-grained ultra-sparse MoE pretraining, bias-free rotary attention (RoPE) starts at a zero-gradient positional saddle where every head averages uniformly over the causal prefix. Because shared-input energy grows with depth, deeper layers escape uniformity first and suppress shallow attention via cross-layer competition—starving upstream MoE routers and routed experts of surrounding context.

**Poisson Init** breaks this step-zero saddle across all blocks **without changing the attention operator, FlashAttention/SDPA kernels, optimizer, or training objective**:

1. **Multi-scale pre-rotation RoPE biases:** Adds a trainable per-head query bias $b^{\mathrm{q}}_{h,f} = e^{-\tau_h \theta_f}(a, 0)^\top$ and a shared trainable key bias $b^{\mathrm{k}}_f = (a, 0)^\top$ before RoPE, with $a^2 = 2\sqrt{d_{\mathrm{qk}}}\ln\rho$ and $\tau_h = \theta_{\mathrm{base}}^{h/H}$. By Frullani's log-frequency integral, head $h$'s step-zero positional attention realizes the **half-plane Poisson kernel** $\kappa_h(\Delta) \propto \tau_h / (\tau_h^2 + \Delta^2)$ with exact median lookback $\tau_h$ and zero free hyperparameters.
2. **Variance-preserving $W_o$ rescaling:** Rescales each head's initial output-projection slice $\bar{W}_{o,h}$ by $\gamma_h = \min\bigl\{1, \sqrt{N_h / N_{\mathrm{u}}}\bigr\}$ so concentrated local heads match the step-zero residual variance of uniform causal attention while delivering context and full-rank gradients from step 0.

<p align="center">
  <img src="assets/figures/fig1_poisson_windows.png" alt="Half-plane Poisson kernel multi-scale windows" width="440" hspace="10" align="middle">
  <img src="assets/figures/fig_method_arch.png" alt="Poisson Init architecture" width="380" hspace="10" align="middle">
</p>

## Acknowledgment

We thank UC Irvine, Google DeepMind, and Oracle for their support.

<p align="center">
  <a href="https://uci.edu/"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/logos/uci-light.png"><img src="assets/logos/uci.png" alt="University of California, Irvine" width="150" hspace="20" align="middle"></picture></a>
  <a href="https://deepmind.google/"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/logos/google-deepmind-wordmark-light.svg"><img src="assets/logos/google-deepmind-color.png" alt="Google DeepMind" width="216" hspace="20" align="middle"></picture></a>
  <a href="https://www.oracle.com/"><img src="assets/logos/oracle.svg" alt="Oracle" width="190" hspace="20" align="middle"></a>
</p>

## Drop-in Quickstart (15 Lines of PyTorch)

`poisson_init` depends only on `torch` and `numpy` and works identically across **MHA**, **GQA**, **MLA**, and **partial RoPE** (`split_half` or `interleaved` RoPE layouts, `[B, T, H, D]`, HuggingFace `[B, H, T, D]`, and 3D MLA `[B, T, d_rope]`):

```python
from poisson_init import apply_poisson_init, apply_rope

# 1. At model initialization (apply to EVERY attention block AFTER final standard weight init):
#    Pass full dot-product head_dim = d_nope + d_rope; rescales wo.weight in-place by gamma_h.
attn.q_pos_bias, attn.k_pos_bias, _ = apply_poisson_init(
    attn.wo.weight,
    n_heads=16,
    rope_dim=32,      # rotary dimension d_rope = 2 * P
    head_dim=96,      # full query-key dimension d_qk (equals rope_dim for full RoPE)
    max_seq_len=4096,
    rope_theta=10000.0,
)
# Exclude q_pos_bias (2D [H, d_rope]) & k_pos_bias (1D [d_rope]) from weight decay at 1x LR:
#   is_no_decay = p.ndim < 2 or "pos_bias" in name or getattr(p, "_no_weight_decay", False)

# 2. Inside forward(), immediately before RoPE (q_rope: [B, T, H, d_rope], k_rope: [B, T, (G,) d_rope]):
q_rope = apply_rope(q_rope.float() + attn.q_pos_bias.float(), cos[:T], sin[:T]).to(compute_dtype)
k_rope = apply_rope(k_rope.float() + attn.k_pos_bias.float(), cos[:T], sin[:T]).to(compute_dtype)
```

*(For HuggingFace `[B, H, T, d_rope]` head-first tensors, add `attn.q_pos_bias.float().unsqueeze(1)` or use `PoissonRotaryBias(..., head_first=True)`. See [`docs/quickstart.md`](docs/quickstart.md) for full MHA, GQA, MLA, FSDP2, and Tensor-Parallel recipes.)*

## Installation & Local Verification

```bash
git clone https://github.com/jiangLLM/Poisson-Init.git
cd Poisson-Init
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[data,dev]'

# Verify closed-form Poisson kernel discretization & W_o variance calibration:
python -m poisson_init.math_check

# Run unit tests + end-to-end Table 1 smoke test (runs offline on CPU or GPU in <1 min):
python -m pytest -q
bash scripts/smoke_test.sh
```

## Reproducing Table 1 (Poisson Init & All Baselines)

All five 20k-step 5B sparse MoE methods (`4.89B` total / `0.244B` active parameters, 32 layers, 16-head MLA, 512 routed experts with top-8 aux-loss-free sigmoid routing) have ready-to-run configs in [`configs/table1/`](configs/table1/) and can be launched via [`scripts/run_table1.sh`](scripts/run_table1.sh):

```bash
# 1. Tokenize FineWeb-Edu (sample/100BT) into uint16 shards:
DATA_DIR=/path/to/fineweb_edu bash scripts/prepare_fineweb.sh

# 2. Launch Poisson Init or any Table 1 baseline on 8xH100 (FSDP2 BF16):
DATA_DIR=/path/to/fineweb_edu bash scripts/run_table1.sh poisson      # Poisson Init (ours)
DATA_DIR=/path/to/fineweb_edu bash scripts/run_table1.sh base         # Base
DATA_DIR=/path/to/fineweb_edu bash scripts/run_table1.sh shortconv    # ShortConv (Blocks 1..19, k=3)
DATA_DIR=/path/to/fineweb_edu bash scripts/run_table1.sh llal         # LLAL (Block 1 aux loss, 4k anneal)
DATA_DIR=/path/to/fineweb_edu bash scripts/run_table1.sh poschannel   # PosChannel (Blocks 0..19)

# Or run all 5 Table 1 methods sequentially and print the comparison summary table:
DATA_DIR=/path/to/fineweb_edu bash scripts/run_table1.sh all
```

For Table 2 (6k-step structured priors: `local-shallow`, `local`, `frequency-ladder`, `cauchy`) and Table 4 (20k-step routed-expert AdamW $\epsilon$ and zeroed-$W_o$ ablations), use [`scripts/run_ablations.sh`](scripts/run_ablations.sh) and see [`docs/ablations.md`](docs/ablations.md).

## Main Results (5B Sparse MoE, 20k Steps / 5.2B Tokens)

<p align="center">
  <img src="assets/figures/fig_main_loss.png" alt="5B Sparse MoE 20k-step pretraining dynamics and layerwise breakdown" width="900">
</p>

| Method | Config | 1k ↓ | 5k ↓ | 10k ↓ | 15k ↓ | 20k ↓ | Tokens Saved ↑ | Active Attn. (/31) ↑ | Attn. Stalled (%) ↓ | Active Experts (/31) ↑ | Experts Stalled (%) ↓ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | [`base.json`](configs/table1/base.json) | 4.0916 | 3.0820 | 2.9070 | 2.8336 | 2.7863 | — | 14 | 25.0 | 28 | 45.6 |
| ShortConv | [`shortconv.json`](configs/table1/shortconv.json) | 4.1177 | 3.0685 | 2.8819 | 2.8018 | 2.7526 | 17% | 15 | 18.7 | **31** | 3.2 |
| LLAL | [`llal.json`](configs/table1/llal.json) | 4.0760 | 3.0422 | 2.8644 | 2.7844 | 2.7342 | 26% | 16 | 10.4 | 22 | **0.1** |
| PosChannel | [`poschannel.json`](configs/table1/poschannel.json) | 3.9383 | 3.0293 | 2.8531 | 2.7747 | 2.7250 | 30% | 18 | 5.2 | **31** | 4.3 |
| **Poisson Init** | [`poisson.json`](configs/table1/poisson.json) | **3.8712** | **3.0000** | **2.8278** | **2.7491** | **2.7001** | **39%** | **31** | **0.3** | **31** | 1.1 |

<p align="center">
  <img src="assets/figures/fig_attn_heatmap.png" alt="Per-block attention contribution heatmap at step 20k" width="900">
</p>

## Repository Structure

```text
Poisson-Init/
├── configs/
│   ├── table1/              # Ready-to-run 5B configs: poisson, base, shortconv, llal, poschannel
│   └── ablations/           # Table 2 (6k structured priors) & Table 4 (20k eps / W_o ablations)
├── docs/
│   ├── quickstart.md        # Drop-in integration for MHA, GQA, MLA, partial RoPE, FSDP2 & TP
│   ├── reproducing_table1.md# FineWeb-Edu preparation, 8xH100 training, and evaluation probes
│   └── ablations.md         # Reproducing Table 2 and Table 4 ablations
├── scripts/
│   ├── prepare_fineweb.sh   # Tokenize FineWeb-Edu (or generate offline synthetic shards)
│   ├── run_table1.sh        # One-command launcher for Poisson Init and all Table 1 baselines
│   ├── run_ablations.sh     # Launcher for Table 2 and Table 4 ablations
│   ├── run_method.sh        # Flexible single-method launcher (torchrun FSDP2 or single-process)
│   └── smoke_test.sh        # End-to-end local verification across all 5 Table 1 methods
├── src/poisson_init/
│   ├── kernel.py            # Standalone closed-form Algorithm 1 API & PoissonRotaryBias module
│   ├── config.py            # Model presets (5b, mid, smoke, tiny) and paper method definitions
│   ├── model.py             # Decoupled MLA + fine-grained aux-loss-free sigmoid MoE Transformer
│   ├── experts.py           # Grouped GEMM (torch._grouped_mm) + reference loop SwiGLU kernels
│   ├── data.py              # Deterministic seeded FineWeb-Edu uint16 shard batch loader
│   ├── prepare_data.py      # FineWeb-Edu parquet GPT-2 tokenizer and synthetic shard writer
│   ├── dist.py              # Single-process and FSDP2 collective helpers
│   ├── metrics.py           # Layerwise stalled parameter shares, norms, and load balance
│   ├── evaluate.py          # Validation loss and solo/joint routed-expert masking test
│   ├── train.py             # FSDP2 / single-process pretraining loop with DCP checkpointing
│   ├── analyze.py           # Offline BF16 weight snapshot evaluation
│   ├── probe.py             # Layerwise attention removal, routing overlap, and residual variance
│   ├── head_profile.py      # 512-head entropy, median lookback, and Spearman scale correlation r
│   ├── report.py            # Cross-run terminal comparison table from metrics.jsonl
│   └── math_check.py        # Numerical check of Poisson discretization TV error and gamma_h scales
└── tests/                   # Comprehensive unit and end-to-end training/resume/probe tests
```

## Citation

[Download BibTeX](CITATION.bib) · [Paper](https://arxiv.org/abs/2612.12933)

```bibtex
@misc{wu2026poissoninit,
  title         = {Poisson-Kernel Attention Initialization for Sparse {MoE} Pretraining},
  author        = {Jiang Wu and Yutong Song and Hongbo Wang and Guanghe Cao and Jeff Lei Liang},
  year          = {2026},
  eprint        = {2612.12933},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  doi           = {10.48550/arXiv.2612.12933},
  url           = {https://arxiv.org/abs/2612.12933}
}
```

## License

Released under the [MIT License](LICENSE).
