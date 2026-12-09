"""Attention-head specialization and multi-scale lookback profiler (Table 3 & Figure 6).

    python -m poisson_init.head_profile runs/poisson-s0/weights/step_0020000.pt --data-dir DATA --out heads.jsonl

Computes across all `L * H` attention heads (512 heads on 5B):
  - Mean normalized attention entropy `H in [0, 1]`
  - Focused heads (`H < 0.6`), Uniform heads (`H > 0.9`), Active heads (`> 0.03` output norm share),
    and purely positional Previous-token heads (`p_bar(1) >= 0.30` and `near_overlap > 0.60`)
  - Empirical median lookback distance per head (exact cumulative mass on `0 <= Delta < near`,
    log-linear interpolation across `[64, 128), ..., [2048, 4096)`)
  - `scale_r`: block-averaged Spearman rank correlation between head index `h` and median lookback
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from . import model as model_module
from .analyze import load_snapshot, parse_snapshot_step
from .config import PRESETS
from .data import ValBatches
from .kernel import apply_rope

SKIP = 64
NEAR = 64
BANDS = 6


def band_ids(t: int, skip: int, near: int, device: torch.device) -> torch.Tensor:
    q = torch.arange(skip, t, device=device)[:, None]
    k = torch.arange(t, device=device)[None, :]
    d = q - k
    band = near + (d.clamp_min(near).float() / max(near, 1)).log2().floor().long().clamp_max(BANDS - 1)
    ids = torch.where(d < near, d, band)
    return torch.where(d < 0, torch.full_like(ids, near + BANDS), ids)


def _median_lookback_from_profile(row: list[float], near: int) -> float:
    """Extract empirical median lookback distance (50% cumulative attention weight),
    using exact offsets for `0 <= Delta < near` and log-linear interpolation across log2 distance bands."""
    cum = 0.0
    for d in range(min(near, len(row))):
        w = row[d]
        if cum + w >= 0.5:
            return float(d)
        cum += w
    for b in range(BANDS):
        idx = near + b
        if idx >= len(row):
            break
        w = row[idx]
        lo = float(near * (2**b))
        hi = float(near * (2 ** (b + 1)))
        if cum + w >= 0.5 and w > 1e-12:
            frac = (0.5 - cum) / w
            return math.exp(math.log(lo) + frac * (math.log(hi) - math.log(lo)))
        cum += w
    return float(near * (2**BANDS))


def _spearman_corr(xs: list[float], ys: list[float]) -> float:
    if len(xs) < 2:
        return 0.0

    def rankdata(vals: list[float]) -> np.ndarray:
        arr = np.asarray(vals, dtype=np.float64)
        order = np.argsort(arr, kind="mergesort")
        ranks = np.empty_like(arr)
        i = 0
        while i < len(arr):
            j = i
            while j + 1 < len(arr) and arr[order[j + 1]] == arr[order[i]]:
                j += 1
            ranks[order[i : j + 1]] = 0.5 * (i + j)
            i = j + 1
        return ranks

    rx, ry = rankdata(xs), rankdata(ys)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.linalg.norm(rx) * np.linalg.norm(ry))
    return float(np.dot(rx, ry) / denom) if denom > 1e-12 else 0.0


@torch.no_grad()
def profile(model, batches: ValBatches, n_seqs: int, device: torch.device) -> tuple[list[dict], int]:
    blocks: list[dict] = []
    state: dict = {"i": 0, "t": 0, "skip": 0, "near": 0, "ids": None}
    original = model_module._attend

    def acc(i: int) -> dict:
        while len(blocks) <= i:
            blocks.append({})
        return blocks[i]

    def attend(q, k, v):
        qh, kh = q.transpose(1, 2).float(), k.transpose(1, 2).float()
        b, h, t, _ = qh.shape
        if state["t"] != t:
            skip = min(SKIP, t // 2)
            near = min(NEAR, max(1, skip))
            state.update(t=t, skip=skip, near=near, ids=band_ids(t, skip, near, q.device).reshape(-1))
        skip, near = state["skip"], state["near"]
        a = acc(state["i"])
        state["i"] += 1
        future = torch.ones(t, t, dtype=torch.bool, device=q.device).triu(1)
        visible = torch.arange(skip + 1, t + 1, device=q.device, dtype=torch.float32)
        for row in range(b):
            scores = (qh[row] @ kh[row].transpose(-1, -2)) / math.sqrt(qh.shape[-1])
            probs = scores.masked_fill(future, float("-inf")).softmax(-1)[:, skip:]
            sums = torch.zeros(h, near + BANDS + 1, device=q.device).index_add_(1, state["ids"], probs.reshape(h, -1))
            entropy = (-(probs * probs.clamp_min(1e-30).log()).sum(-1) / visible.log().clamp_min(1e-9)).mean(-1)
            near_p = torch.stack([torch.diagonal(probs, offset=skip - d, dim1=-2, dim2=-1) for d in range(near)], -1)
            a["profile"] = a.get("profile", 0) + sums[:, : near + BANDS] / probs.shape[1]
            a["h_query"] = a.get("h_query", 0) + entropy
            a["near"] = a.get("near", []) + [near_p]
            a["n"] = a.get("n", 0) + 1
        return original(q, k, v)

    def keep_out(i: int):
        def hook(module, args, output):
            a = acc(i)
            y = args[0].float()
            w = module.weight.float()
            dv = y.shape[-1] // model.cfg.n_heads
            norms = torch.stack(
                [
                    (y[..., j * dv : (j + 1) * dv] @ w[:, j * dv : (j + 1) * dv].T).norm(dim=-1).mean()
                    for j in range(model.cfg.n_heads)
                ]
            )
            a["out_norm"] = a.get("out_norm", 0) + norms
            a["attn_out_norm"] = a.get("attn_out_norm", 0) + output.float().norm(dim=-1).mean()
            a["calls"] = a.get("calls", 0) + 1

        return hook

    hooks = [blk.attn.wo.register_forward_hook(keep_out(i)) for i, blk in enumerate(model.layers)]
    model_module._attend = attend
    try:
        for i in range(n_seqs):
            state["i"] = 0
            b = batches.get(i).to(device)
            model(b.inputs, b.targets)
    finally:
        model_module._attend = original
        for hk in hooks:
            hk.remove()

    near_used = int(state["near"])
    out = []
    pos = min(1024, state["t"] - 1, model.rope_cos.shape[0] - 1)
    near_bias = min(NEAR, pos + 1)
    offsets = torch.arange(0, near_bias, device=device)
    for blk, a in zip(model.layers, blocks):
        n = a["n"]
        prof_raw = (a["profile"] / n).tolist()
        near_cat = torch.cat(a["near"], dim=1)
        mean_near = near_cat.mean(1, keepdim=True)
        overlap = torch.minimum(near_cat, mean_near).sum(-1).mean(-1) / near_cat.sum(-1).mean(-1).clamp_min(1e-9)
        medians = [_median_lookback_from_profile(row, near_used) for row in prof_raw]
        rec: dict = {
            "layer": blk.layer_id,
            "profile": [[round(x, 4) for x in row] for row in prof_raw],
            "median_lookback": [round(m, 2) for m in medians],
            "scale_r": round(_spearman_corr(list(range(len(medians))), medians), 4),
            "h_query": [round(x, 4) for x in (a["h_query"] / n).tolist()],
            "near_overlap": [round(x, 4) for x in overlap.tolist()],
            "out_norm": [round(x, 4) for x in (a["out_norm"] / a["calls"]).tolist()],
            "attn_out_norm": round(float(a["attn_out_norm"] / a["calls"]), 4),
        }
        at = blk.attn
        if at.q_pos_bias is not None:
            qb, kb = at.q_pos_bias.float().view(at.h, at.dr), at.k_pos_bias.float()
            q_norm, k_norm = qb.norm(dim=1), kb.norm()
            qb_v = qb.view(1, 1, at.h, at.dr)
            kb_v = kb.view(1, 1, 1, at.dr).expand(1, near_bias, 1, at.dr)
            qr = apply_rope(qb_v, model.rope_cos[pos : pos + 1], model.rope_sin[pos : pos + 1]).view(at.h, at.dr)
            kr = apply_rope(kb_v, model.rope_cos[pos - offsets], model.rope_sin[pos - offsets]).view(near_bias, at.dr)
            score = (qr @ kr.T) / math.sqrt(at.dn + at.dr)
            rec["bias_peak"] = score.argmax(dim=1).tolist()
            rec["bias_sel"] = [round(x, 2) for x in (score.max(dim=1).values - score.median(dim=1).values).tolist()]
            rec["bias_score"] = [[round(x, 2) for x in row] for row in score.tolist()]
            rec["q_bias_norm"] = [round(x, 3) for x in q_norm.tolist()]
            rec["k_bias_norm"] = round(float(k_norm), 3)
        out.append(rec)
    return out, near_used


def head_profile(
    path: Path,
    model_name: str,
    data_dir: Path,
    seq_len: int | None = None,
    n_seqs: int = 4,
    device: torch.device | None = None,
) -> dict:
    if n_seqs < 1:
        raise ValueError(f"n_seqs must be >= 1, got {n_seqs}")
    dev = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    model = load_snapshot(path, model_name, dev)
    eff_seq_len = model.cfg.max_seq_len if seq_len is None else seq_len
    if not 2 <= eff_seq_len <= model.cfg.max_seq_len:
        raise ValueError(f"seq_len must be in [2, {model.cfg.max_seq_len}], got {eff_seq_len}")
    val = ValBatches(data_dir, eff_seq_len, 1, 0, 1)
    blocks, near_used = profile(model, val, n_seqs, dev)
    entropies = [h for b in blocks for h in b["h_query"]]
    focused = sum(h < 0.6 for h in entropies)
    uniform = sum(h > 0.9 for h in entropies)
    active = sum(
        o > 0.03 * sum(b["out_norm"]) and sum(b["out_norm"]) > 0
        for b in blocks
        for o in b["out_norm"]
    )
    prev_heads = sum(
        (row[1] >= 0.30 if near_used > 1 else False) and ov > 0.60
        for b in blocks
        for row, ov in zip(b["profile"], b["near_overlap"])
    )
    mean_entropy = round(sum(entropies) / max(1, len(entropies)), 4)
    scale_r = round(sum(b["scale_r"] for b in blocks) / max(1, len(blocks)), 4)
    return {
        "weights": str(path),
        "step": parse_snapshot_step(path),
        "mean_entropy": mean_entropy,
        "focused_heads": focused,
        "uniform_heads": uniform,
        "active_heads": active,
        "prev_token_heads": prev_heads,
        "scale_r": scale_r,
        "blocks": blocks,
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("weights", type=Path, nargs="+")
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default="5b", choices=sorted(PRESETS))
    ap.add_argument("--seq-len", type=int, default=None, help="Sequence length (default: model max_seq_len)")
    ap.add_argument("--seqs", type=int, default=4)
    a = ap.parse_args(argv)
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    for path in a.weights:
        t0 = time.time()
        rec = head_profile(path, a.model, a.data_dir, a.seq_len, a.seqs, device)
        with open(a.out, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(
            f"{path}: entropy={rec['mean_entropy']:.2f}, focused={rec['focused_heads']}, "
            f"uniform={rec['uniform_heads']}, scale_r={rec['scale_r']:+.2f} in {time.time() - t0:.0f} s",
            flush=True,
        )
        if device.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
