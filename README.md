<h1 align="center">Poisson-Init</h1>

<p align="center">
  <strong>Poisson-Kernel Attention Initialization for Sparse MoE Pretraining</strong>
</p>

<p align="center">
  <a href="https://jiangwu.io/Poisson-Init/"><img src="https://img.shields.io/badge/Project%20Page-Interactive-0F4C81?style=flat" alt="Interactive Project Page"></a>
  <a href="https://arxiv.org/abs/2612.12933"><img src="https://img.shields.io/badge/arXiv-2612.12933-B31B1B?style=flat&amp;logo=arxiv&amp;logoColor=white" alt="Paper on arXiv"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green?style=flat" alt="Source license: MIT"></a>
  <img src="https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB?style=flat&amp;logo=python&amp;logoColor=white" alt="Python 3.11 | 3.12">
  <img src="https://img.shields.io/badge/PyTorch-2.6%2B-EE4C2C?style=flat&amp;logo=pytorch&amp;logoColor=white" alt="PyTorch 2.6+">
</p>

<p align="center">
  <a href="https://jiangwu.io/Poisson-Init/">Project Page</a> ·
  <a href="docs/quickstart.md">Quickstart</a> ·
  <a href="docs/method.md">Method</a> ·
  <a href="docs/reproducing_table1.md">Training &amp; Evaluation</a> ·
  <a href="docs/ablations.md">Ablations</a> ·
  <a href="docs/results.md">Results</a>
</p>

## 🔥 Update

- [2026.12] Our [interactive project page](https://jiangwu.io/Poisson-Init/) is live with step-zero Poisson kernel and $W_o$ variance explorers.
- [2026.12] Our [paper](https://arxiv.org/abs/2612.12933) on Poisson Init is now available on arXiv.
- [2026.12] We have released the code for Poisson Init and the baselines evaluated in our paper. See [Getting started](#getting-started) for installation and usage.

## Overview

Poisson Init improves sparse MoE pretraining by **giving attention heads local-to-global context from initialization**. It combines multi-scale query/key biases before RoPE with variance-preserving output-weight rescaling, so attention layers and routed experts can learn from surrounding context from the start. It preserves the attention operator and training objective, and integrates with MHA, GQA, MLA, and partial RoPE.

```mermaid
flowchart LR
    F[RoPE frequencies] --> P[Poisson initialization]
    P --> A[Multi-scale attention]
    X[Token representations] --> A
    A --> E[MoE experts]
    E --> Y[Next-token prediction]
```

## What's included

- A standalone `poisson_init` module for MHA, GQA, MLA, and partial RoPE.
- FineWeb-Edu data preparation, sparse MoE pretraining, and evaluation.
- Ready-to-run configs for Poisson Init, Base, ShortConv, LLAL, and PosChannel.
- Paper ablations and tools for analyzing attention heads, routing, and expert activity.

## Getting started

Use Python 3.11 or 3.12 and PyTorch 2.6+. The paper's 5B pretraining setup uses
8 × H100 GPUs; unit tests and the synthetic smoke test also run on CPU.

```bash
git clone https://github.com/jiangLLM/Poisson-Init.git
cd Poisson-Init
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[data,dev]'
python -m pytest -q
bash scripts/smoke_test.sh
```

Follow the guides for your next step:

1. **Integrate Poisson Init** into an existing model with the [drop-in quickstart](docs/quickstart.md).
2. **Prepare data, train, and evaluate** Poisson Init and the baselines with the [Table 1 reproduction guide](docs/reproducing_table1.md).
3. **Run ablations** on initialization priors and expert optimization with the [ablation guide](docs/ablations.md).

## Results

On a 5B sparse MoE model trained for 20k steps (5.2B tokens):

- **Pretraining efficiency:** reaches Base's final validation loss with **39% fewer tokens**, and achieves **2.6953** validation loss versus Base's **2.7804** at 20k steps.
- **Layer utilization:** all **31/31 attention layers** and **31/31 routed-expert layers** are active under the paper's layer-removal criterion.

See the [full results](docs/results.md) for comparisons and figures, and the
[paper](https://arxiv.org/abs/2612.12933) for analysis.

## Acknowledgment

We thank UC Irvine, Google DeepMind, and Oracle for the computational resources that made these experiments possible.

<p align="center">
  <a href="https://uci.edu/"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/logos/uci-light.png"><img src="assets/logos/uci.png" alt="University of California, Irvine" width="150" hspace="20" align="middle"></picture></a>
  <a href="https://deepmind.google/"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/logos/google-deepmind-wordmark-light.svg"><img src="assets/logos/google-deepmind-color.png" alt="Google DeepMind" width="216" hspace="20" align="middle"></picture></a>
  <a href="https://www.oracle.com/"><img src="assets/logos/oracle.svg" alt="Oracle" width="190" hspace="20" align="middle"></a>
</p>

We thank [Larry Dial and the Marin community](https://github.com/marin-community/marin/issues/8818) and the [LLAL authors](https://alltoall.notion.site/save-lower-layer-moe-experts-llal) for their detailed analyses, which helped us understand similar behavior in our own experiments.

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

> Released under the [MIT License](LICENSE).
