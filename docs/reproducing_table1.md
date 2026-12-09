# Reproducing Table 1 (5B Sparse MoE Pretraining)

This guide covers end-to-end reproduction of **Table 1** in [*Poisson-Kernel Attention Initialization for Sparse MoE Pretraining*](https://arxiv.org/abs/2612.12933): **Poisson Init** alongside all four baselines (**Base**, **ShortConv**, **LLAL**, and **PosChannel**) on the 5B ultra-sparse MoE (`4.89B` total / `0.244B` active parameters, `512` routed experts, `top-8` sigmoid routing).

---

## 1. Environment Setup

Use Python 3.11 or 3.12. Full 5B pretraining uses an `8 x H100 (80 GB)` node with PyTorch FSDP2 (`bf16` compute, `fp32` reductions and optimizer states). Local smoke tests and unit tests run on CPU or a single GPU without network access.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[data,dev]'
python -m pytest -q
```

To verify the entire training, checkpointing, offline analysis, mechanistic probing, head profiling, and reporting pipeline across **all 5 Table 1 methods** locally in under a minute:

```bash
bash scripts/smoke_test.sh
```

---

## 2. Prepare FineWeb-Edu Token Shards

All 5B experiments tokenize `HuggingFaceFW/fineweb-edu` (`sample/100BT`) with the GPT-2 `tiktoken` vocabulary (`uint16` shards, `<|endoftext|>` = `50256`). The last parquet file of the subset is reserved exclusively for validation (`val_000.bin`, 20M tokens), while training shards are written in sorted parquet order:

```bash
DATA_DIR=/path/to/fineweb_edu bash scripts/prepare_fineweb.sh
```

*(For offline cluster verification without downloading FineWeb-Edu, pass `SYNTHETIC_TOKENS=20000000 VAL_TOKENS=5000000 DATA_DIR=/path/to/synthetic bash scripts/prepare_fineweb.sh`.)*

---

## 3. Launch Table 1 Pretraining Runs

Every Table 1 method has a self-contained configuration file in [`configs/table1/`](../configs/table1/) and shares the exact same data permutation (`seed=0`), batch size (`global_batch=64`, `seq_len=4096` = `262,144` tokens/step), cosine schedule (`lr=6e-4`, `warmup_steps=2000`, `total_steps=90000`, `stop_step=20000`), and unmodified AdamW (`eps=1e-8`, `beta1=0.9`, `beta2=0.95`, `weight_decay=0.1`).

### Launch Individual Methods on `8 x H100`

```bash
# Our method: Poisson Init (configs/table1/poisson.json)
DATA_DIR=/path/to/fineweb_edu OUT_DIR=runs bash scripts/run_table1.sh poisson

# Table 1 baselines:
DATA_DIR=/path/to/fineweb_edu OUT_DIR=runs bash scripts/run_table1.sh base
DATA_DIR=/path/to/fineweb_edu OUT_DIR=runs bash scripts/run_table1.sh shortconv
DATA_DIR=/path/to/fineweb_edu OUT_DIR=runs bash scripts/run_table1.sh llal
DATA_DIR=/path/to/fineweb_edu OUT_DIR=runs bash scripts/run_table1.sh poschannel
```

### Launch All 5 Table 1 Methods Sequentially

```bash
DATA_DIR=/path/to/fineweb_edu OUT_DIR=runs bash scripts/run_table1.sh all
```

### Direct `torchrun` Invocation

You can also invoke `poisson_init.train` directly with `--method` or `--config`:

```bash
torchrun --standalone --nproc_per_node 8 -m poisson_init.train \
  --config configs/table1/poisson.json \
  --data-dir /path/to/fineweb_edu \
  --out-dir runs
```

Restarting the same command automatically resumes from the latest completed checkpoint (`runs/<run_id>/ckpt/step_XXXXXXX`) and rewinds any trailing partial logs.

---

## 4. Evaluate Table 1 & Table 3 Metrics

During training, each run automatically logs:
- Validation loss every `1,000` steps (`4M`-token split, and `2M`-token split at `mask_every=2,500` & `stop_step=20,000`),
- Solo and joint (`B1-3`, `B1-6`) routed-expert masking $\Delta\mathcal{L}$ (`active_routed_layers` counts blocks with $\operatorname{round}(\Delta\mathcal{L}_l, 3) \ge 0.005$ nats),
- Stalled parameter shares ($\sqrt{v} < 10^{-8}$) for attention projections and routed experts every `250` steps,
- Full BF16 weight snapshots in `runs/<run_id>/weights/step_XXXXXXX.pt` at steps `500, 1000, 2000, 4000, 6000, 10000, 15000, 20000`.

### Print Cross-Run Summary Table

```bash
python -m poisson_init.report \
  runs/base-s0 \
  runs/shortconv-s0 \
  runs/llal-s0 \
  runs/poschannel-s0 \
  runs/poisson-s0
```

### Measure Active Attention Layers & Mechanistic Probes (Table 1 & Figures 2, 4, 5)

Run `poisson_init.probe` on the step-20k snapshot (requires 1 GPU with 80 GB VRAM for the 5B model):

```bash
python -m poisson_init.probe \
  runs/poisson-s0/weights/step_0020000.pt \
  --data-dir /path/to/fineweb_edu \
  --out runs/poisson-s0/probe_20k.jsonl
```

The JSON output includes `ablation.active_attn_layers` (number of MoE blocks `1..31` whose solo attention removal raises validation loss by $\Delta\mathcal{L} \ge 0.005$ nats), `attn_group_removal` (`B1-2`, `B3-10`, `B11-19`, `B1-19`, `B20-31`), `token_explained` (single-token residual variance share), and `routing_determinism` (same-token top-8 routing overlap).

### Measure 512-Head Entropy & Multi-Scale Correlation $r$ (Table 3 & Figure 6)

```bash
python -m poisson_init.head_profile \
  runs/poisson-s0/weights/step_0000500.pt \
  runs/poisson-s0/weights/step_0006000.pt \
  runs/poisson-s0/weights/step_0020000.pt \
  --data-dir /path/to/fineweb_edu \
  --out runs/poisson-s0/heads.jsonl
```

Each JSON record reports `mean_entropy`, `focused_heads` ($H < 0.6$), `uniform_heads` ($H > 0.9$), per-head `median_lookback`, and block-averaged Spearman `scale_r`.
