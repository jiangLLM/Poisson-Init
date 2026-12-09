"""Evaluate saved BF16 weight snapshots offline (routed-expert masking test and expert geometry).

    python -m poisson_init.analyze runs/poisson-s0/weights/step_0020000.pt --data-dir DATA --out analysis.jsonl
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import re
import time
from pathlib import Path

import torch

from .config import PRESETS
from .data import ValBatches
from .evaluate import masking_test
from .experts import resolve_impl
from .kernel import rope_tables
from .metrics import expert_similarity, gate_similarity
from .model import Transformer


def parse_snapshot_step(path: Path) -> int:
    """Extract integer step from `step_0020000.pt` (or trailing digits), returning `0` on custom names."""
    parts = path.stem.split("_")
    if len(parts) >= 2 and parts[-1].isdigit():
        return int(parts[-1])
    matches = re.findall(r"\d+", path.stem)
    return int(matches[-1]) if matches else 0


def load_snapshot(path: Path, model_name: str, device: torch.device) -> Transformer:
    """Reconstruct a `Transformer` from a BF16 weight snapshot, auto-detecting ShortConv,
    PosChannel, shared experts, and full/partial pre-rotation RoPE biases from state-dict keys."""
    if model_name not in PRESETS:
        raise ValueError(f"unknown model preset {model_name!r}; choose from {sorted(PRESETS)}")
    base_cfg = PRESETS[model_name]
    state = torch.load(path, map_location="cpu", weights_only=True)
    state = {k.replace("_rope_bias", "_pos_bias"): v for k, v in state.items()}
    convs = {int(k.split(".")[1]): v.shape[1] for k, v in state.items() if k.endswith(".ffn_conv")}
    channels = [int(k.split(".")[1]) for k in state if k.endswith(".attn.pos_c")]
    pos_blocks = [int(k.split(".")[1]) for k in state if k.endswith(".attn.q_pos_bias")]
    has_moe = base_cfg.n_layers > base_cfg.n_dense_layers
    has_shared = any(".ffn.shared." in k for k in state)
    n_layers = base_cfg.n_layers
    n_pos = max(pos_blocks, default=-1) + 1
    cfg = dataclasses.replace(
        base_cfg,
        n_shared_experts=base_cfg.n_shared_experts if (has_shared or not has_moe) else 0,
        ffn_conv_blocks=max(convs, default=0),
        ffn_conv_kernel=next(iter(convs.values()), base_cfg.ffn_conv_kernel),
        pos_channel_blocks=max(channels, default=-1) + 1,
        pos_bias=n_pos == n_layers,
        pos_bias_blocks=n_pos if 0 < n_pos < n_layers else 0,
    )
    with torch.device("meta"):
        model = Transformer(cfg)
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model.to_empty(device=device)
    model.load_state_dict(state)
    with torch.no_grad():
        for p in model.parameters():
            p.data = p.data.to(dtype)
    cos, sin = rope_tables(cfg.qk_rope_dim, cfg.max_seq_len, cfg.rope_theta)
    model.rope_cos.copy_(cos)
    model.rope_sin.copy_(sin)
    impl, _ = resolve_impl("auto", device, dtype, (cfg.n_experts, cfg.d_model, cfg.expert_ffn_dim))
    for block in model.moe_blocks:
        block.ffn.impl = impl
    return model.eval()


def analyze(
    path: Path,
    model_name: str,
    data_dir: Path,
    seq_len: int | None,
    micro_batch: int,
    mask_tokens: int,
    device: torch.device,
) -> dict:
    model = load_snapshot(path, model_name, device)
    eff_seq_len = model.cfg.max_seq_len if seq_len is None else seq_len
    if not 1 <= eff_seq_len <= model.cfg.max_seq_len:
        raise ValueError(f"seq_len must be in [1, {model.cfg.max_seq_len}], got {eff_seq_len}")
    val = ValBatches(data_dir, eff_seq_len, micro_batch, 0, 1)
    return {
        "weights": str(path),
        "step": parse_snapshot_step(path),
        "mask": masking_test(model, val, val.n_batches(mask_tokens), device),
        "gate": gate_similarity(model),
        "similarity": expert_similarity(model),
    }


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("weights", type=Path, nargs="+")
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", default="5b", choices=sorted(PRESETS))
    p.add_argument("--seq-len", type=int, default=None, help="Evaluation sequence length (default: model max_seq_len)")
    p.add_argument("--micro-batch", type=int, default=8)
    p.add_argument("--mask-tokens", type=int, default=2_097_152)
    args = p.parse_args(argv)
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for path in args.weights:
        t0 = time.time()
        result = analyze(path, args.model, args.data_dir, args.seq_len, args.micro_batch, args.mask_tokens, device)
        with open(args.out, "a") as f:
            f.write(json.dumps(result) + "\n")
        delta = result["mask"]["delta"]
        print(
            f"{path}: val {result['mask']['loss']:.4f}, lens {result['mask']['lens_l1']:.4f}, "
            f"L1 {delta.get('L1', float('nan')):+.4f}, in {time.time() - t0:.0f} s",
            flush=True,
        )


if __name__ == "__main__":
    main()
