# Main results

[← Overview](../README.md) · [Reproduction guide](reproducing_table1.md) · [Ablations](ablations.md)

Results reported in [Table 1 of the paper](https://arxiv.org/abs/2612.12933): a 5B sparse MoE (4.89B total / 0.244B active parameters), 8 of 512 routed experts per token, and 20k training steps / 5.2B tokens, using AdamW and MLA.

**Tokens Saved** compares the tokens each method needs to reach **Base's 20k-step validation loss**. It is not a per-step throughput metric. An attention or routed-expert layer is counted as active when removing that block's corresponding output increases validation loss by at least 0.005 nats. Counts cover the 31 MoE blocks, excluding the first dense block. Stalled parameters have second-moment scale below AdamW's epsilon (1e-8).

<p align="center">
  <img src="../assets/figures/fig_main_loss.png" alt="5B Sparse MoE 20k-step pretraining dynamics and layerwise breakdown" width="900">
</p>

| Method | Config | 1k ↓ | 5k ↓ | 10k ↓ | 15k ↓ | 20k ↓ | Tokens Saved ↑ | Active Attn. (/31) ↑ | Attn. Stalled (%) ↓ | Active Experts (/31) ↑ | Experts Stalled (%) ↓ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | [`base.json`](../configs/table1/base.json) | 4.0916 | 3.0820 | 2.9070 | 2.8336 | 2.7863 | — | 14 | 25.0 | 28 | 45.6 |
| ShortConv | [`shortconv.json`](../configs/table1/shortconv.json) | 4.1177 | 3.0685 | 2.8819 | 2.8018 | 2.7526 | 17% | 15 | 18.7 | **31** | 3.2 |
| LLAL | [`llal.json`](../configs/table1/llal.json) | 4.0760 | 3.0422 | 2.8644 | 2.7844 | 2.7342 | 26% | 16 | 10.4 | 22 | **0.1** |
| PosChannel | [`poschannel.json`](../configs/table1/poschannel.json) | 3.9383 | 3.0293 | 2.8531 | 2.7747 | 2.7250 | 30% | 18 | 5.2 | **31** | 4.3 |
| **Poisson Init** | [`poisson.json`](../configs/table1/poisson.json) | **3.8712** | **3.0000** | **2.8278** | **2.7491** | **2.7001** | **39%** | **31** | **0.3** | **31** | 1.1 |

<p align="center">
  <img src="../assets/figures/fig_attn_heatmap.png" alt="Per-block attention contribution heatmap at step 20k" width="900">
</p>

## Scope

The reported pretraining gains were evaluated on the MLA sparse MoE backbone with AdamW. The integration module also supports MHA and GQA, but the paper does not evaluate their pretraining gains or the interaction with Muon-style optimizers. The evaluated MLA backbone uses separate rotary and non-rotary query–key dimensions.
