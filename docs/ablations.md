# Reproducing Paper Ablations (Table 2 & Table 4)

All ablation configurations live in [`configs/ablations/`](../configs/ablations/) and hold the 5B sparse MoE architecture, random seed (`seed=0`), FineWeb-Edu batch order, and optimizer schedule identical to Table 1 while varying a single mechanism.

---

## 1. Table 2: Structured Attention Priors at 6,000 Steps

Table 2 compares partial-depth vs. full-depth rotary initializations and alternative step-0 kernel shapes through step `6,000` under standard AdamW ($\epsilon = 10^{-8}$):

| Method | CLI `--method` | Config File | Description |
| --- | --- | --- | --- |
| **Base** | `base` | `configs/table1/base.json` (`--stop-step 6000`) | Bias-free RoPE baseline |
| **Local (Shallow)** | `local-shallow` | `configs/ablations/table2_local_shallow.json` | 4 heads rotated to $\Delta \in \{1,2,3,4\}$ ($a^2 = 12$, $W_{o,0:4} = 0$) in Blocks `0..19` only |
| **Local** | `local` | `configs/ablations/table2_local.json` | 4 heads rotated to $\Delta \in \{1,2,3,4\}$ ($a^2 = 12$, $W_{o,0:4} = 0$) across all `32` blocks |
| **Frequency Ladder** | `frequency-ladder` | `configs/ablations/table2_frequency_ladder.json` | Hard low-pass cutoffs $\mathbf{1}[f \ge h]$ across all `16` heads ($a^2 = 12$, $W_o = 0$) |
| **Cauchy Init** | `cauchy` | `configs/ablations/table2_cauchy.json` | Shifted complex-pole kernel ($\beta = 1/\pi, \omega = 1$, peak at $\Delta = \tau_h$) + $\gamma_h \bar{W}_o$ |
| **Poisson Init** | `poisson` | `configs/table1/poisson.json` (`--stop-step 6000`) | Aligned half-plane Poisson kernel ($\mathrm{TV} = 0.10$ vs. $0.38$ in Cauchy on $h=0$) + $\gamma_h \bar{W}_o$ |

Launch all four Table 2 ablation runs with:

```bash
DATA_DIR=/path/to/fineweb_edu OUT_DIR=runs bash scripts/run_ablations.sh table2
```

Or run an individual prior:

```bash
DATA_DIR=/path/to/fineweb_edu OUT_DIR=runs bash scripts/run_ablations.sh cauchy
```

### Evaluating Step-6k 4M Validation Split & Active Attention Layers

For runs with `stop_step=6000`, step `6,000` runs the final-step `2M`-token masking pass during training. To evaluate any `step_0006000.pt` snapshot on the exact `4M`-token split (`4,194,304` tokens) reported in Table 2 and measure `Attn. Active` across `B1–19` and `B20–31`:

```bash
# 4M-token validation loss & routed-expert masking:
python -m poisson_init.analyze \
  runs/cauchy-s0/weights/step_0006000.pt \
  --data-dir /path/to/fineweb_edu \
  --mask-tokens 4194304 \
  --out runs/cauchy-s0/eval_4m.jsonl

# Solo per-block attention removal Delta L (for B1-19 and B20-31 Attn. Active counts):
python -m poisson_init.probe \
  runs/cauchy-s0/weights/step_0006000.pt \
  --data-dir /path/to/fineweb_edu \
  --out runs/cauchy-s0/probe_6k.jsonl
```

---

## 2. Table 4: AdamW Expert $\epsilon$ Scaling and $W_o$ Rescaling

Table 4 (20,000 steps) and Appendix Table 6 (6,000-step controls) isolate the effects of lowering routed-expert AdamW $\epsilon$ by $25\times$ ($\epsilon_{\mathrm{expert}} = \epsilon \cdot s_r / \sqrt{k E} \approx 3.91 \times 10^{-10}$) and zeroing $W_o$ versus variance-preserving $\gamma_h \bar{W}_o$:

| Variant | CLI `--method` | Config File | Horizon | Routed-Expert $\epsilon$ | Output Projection $W_o$ |
| --- | --- | --- | ---: | --- | --- |
| **Poisson Init** (default) | `poisson` | `configs/table1/poisson.json` | 20k | $10^{-8}$ (standard) | $\gamma_h \bar{W}_{o,h}$ |
| **$+$ Scaled expert $\epsilon$** | `poisson-scaled-eps` | `configs/ablations/table4_poisson_scaled_eps.json` | 20k | $3.91 \times 10^{-10}$ | $\gamma_h \bar{W}_{o,h}$ |
| **$+$ Scaled expert $\epsilon$, zeroed $W_o$** | `poisson-scaled-eps-zero-wo` | `configs/ablations/table4_poisson_scaled_eps_zero_wo.json` | 20k | $3.91 \times 10^{-10}$ | $0$ |
| **Poisson ($W_o = 0$)** (6k control) | `poisson-zero-wo` | `configs/ablations/table4_poisson_zero_wo.json` | 6k | $10^{-8}$ (standard) | $0$ |

Launch the two 20k-step Table 4 ablations (`poisson-scaled-eps` and `poisson-scaled-eps-zero-wo`) with:

```bash
DATA_DIR=/path/to/fineweb_edu OUT_DIR=runs bash scripts/run_ablations.sh table4
```

To also run the 6k-step standard-$\epsilon$ zeroed-$W_o$ control (`poisson-zero-wo`):

```bash
DATA_DIR=/path/to/fineweb_edu OUT_DIR=runs bash scripts/run_ablations.sh poisson-zero-wo
```

And measure step-20k `Active Attn. (/31)` via `poisson_init.probe`:

```bash
python -m poisson_init.probe \
  runs/poisson-scaled-eps-s0/weights/step_0020000.pt \
  --data-dir /path/to/fineweb_edu \
  --out runs/poisson-scaled-eps-s0/probe_20k.jsonl
```
