"""Summarize one or more pretraining runs from `metrics.jsonl` (Table 1 metrics & layerwise breakdown).

    python -m poisson_init.report runs/base-s0 runs/shortconv-s0 runs/llal-s0 runs/poschannel-s0 runs/poisson-s0
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from .evaluate import count_active_layers


def load_records(run_dir: Path) -> dict[str, dict[int, dict]]:
    records: dict[str, dict[int, dict]] = defaultdict(dict)
    metrics_path = run_dir / "metrics.jsonl"
    if not metrics_path.exists():
        return records
    with open(metrics_path) as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            records[r["kind"]][r["step"]] = r
    return records


def at_step(records: dict, kind: str, step: int | None) -> dict | None:
    steps = [s for s in records.get(kind, {}) if step is None or s <= step]
    return records[kind][max(steps)] if steps else None


def moe_layer_ids(run_dir: Path) -> list[int]:
    model = json.loads((run_dir / "config.json").read_text())["model"]
    return list(range(model["n_dense_layers"], model["n_layers"]))


def shown_layers(ids: list[int]) -> list[int]:
    return sorted(set(ids[:6] + [ids[len(ids) // 2], ids[(3 * len(ids)) // 4], ids[-1]]))


def _fmt(x, spec: str) -> str:
    if x is not None:
        return format(x, spec)
    digits = "".join(ch for ch in spec.split(".")[0] if ch.isdigit())
    width = int(digits) if digits else 1
    return f"{'-':>{width}}"


def summarize(run_dir: Path, step: int | None = None) -> dict:
    records = load_records(run_dir)
    ids = moe_layer_ids(run_dir)
    stats = at_step(records, "stats", step)
    mask = at_step(records, "mask", step)
    ev = at_step(records, "eval", step)
    train = at_step(records, "train", step)
    cfg_info = json.loads((run_dir / "config.json").read_text())
    method = cfg_info.get("config", {}).get("method") or cfg_info.get("config", {}).get("arm") or run_dir.name

    out: dict = {
        "run": run_dir.name,
        "method": method,
        "ids": ids,
        "stats": stats,
        "mask": mask,
        "val_loss": ev["loss"] if ev else None,
        "train_loss": train["loss"] if train else None,
        "train_step": train["step"] if train else None,
    }
    rel = (stats or {}).get("norms", {}).get("median_rel_init")
    if rel:
        n_early = min(3, len(rel))
        early = sum(rel[:n_early]) / n_early
        deep = rel[len(rel) // 2 :]
        deep_mean = sum(deep) / max(1, len(deep))
        out["early_over_deep_norm"] = (early / deep_mean) if deep_mean > 0 else None
    opt = (stats or {}).get("opt", {})
    if opt.get("attn_below_1e-8"):
        out["attn_stalled_pct"] = 100.0 * sum(opt["attn_below_1e-8"]) / len(opt["attn_below_1e-8"])
    if opt.get("routed_below_1e-8"):
        out["routed_stalled_pct"] = 100.0 * sum(opt["routed_below_1e-8"]) / len(opt["routed_below_1e-8"])
        out["b1_stalled_pct"] = 100.0 * opt["routed_below_1e-8"][0]
    if mask:
        delta = mask.get("delta", {})
        out["routed_active"] = count_active_layers(delta)
        out["mask_first3"] = delta.get(f"L{ids[0]}-{ids[2]}") if len(ids) >= 3 else None
        out["mask_first6"] = delta.get(f"L{ids[0]}-{ids[5]}") if len(ids) >= 6 else None
    return out


def layer_table(s: dict) -> str:
    ids, stats, mask = s["ids"], s["stats"] or {}, s["mask"] or {}
    norms, opt, load = stats.get("norms", {}), stats.get("opt", {}), stats.get("load", {})
    grads = stats.get("grads", {})
    lines = [
        f"{s['run']} (method={s['method']}): train step {s['train_step']} loss {_fmt(s['train_loss'], '.4f')}, "
        f"val loss {_fmt(s['val_loss'], '.4f')}; stats at step {stats.get('step')}, masking at step {mask.get('step')}",
        f"{'layer':>5} {'norm/init':>9} {'mask':>8} {'routed/res':>10} {'sqrt(v)':>9} {'<1e-8':>6} "
        f"{'<eps':>6} {'|m|':>9} {'|m|shared':>9} {'grad':>9} {'gradshared':>10} {'max_vio':>7}",
    ]
    for layer in shown_layers(ids):
        j = ids.index(layer)

        def get(d, key):
            v = d.get(key)
            return v[j] if v else None

        ratio = mask.get("routed_over_resid")
        lines.append(
            f"{layer:>5} {_fmt(get(norms, 'median_rel_init'), '9.3f')} "
            f"{_fmt(mask.get('delta', {}).get(f'L{layer}'), '+8.4f')} "
            f"{_fmt(ratio[j] if ratio else None, '10.4f')} {_fmt(get(opt, 'routed_sqrt_v'), '9.2e')} "
            f"{_fmt(get(opt, 'routed_below_1e-8'), '6.1%')} {_fmt(get(opt, 'routed_below_eps'), '6.1%')} "
            f"{_fmt(get(opt, 'routed_m'), '9.2e')} {_fmt(get(opt, 'shared_m'), '9.2e')} "
            f"{_fmt(get(grads, 'routed_grad_rms'), '9.2e')} {_fmt(get(grads, 'shared_grad_rms'), '10.2e')} "
            f"{_fmt(get(load, 'max_vio'), '7.2f')}"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("runs", type=Path, nargs="+")
    p.add_argument("--step", type=int, default=None)
    args = p.parse_args(argv)
    summaries = [summarize(r, args.step) for r in args.runs]
    for s in summaries:
        print(layer_table(s), end="\n\n")
    print(
        f"{'run':<20} {'method':<14} {'step':>6} {'val loss':>9} "
        f"{'attn<1e-8':>10} {'routed act':>11} {'exp<1e-8':>9} {'B1-6 dL':>9}"
    )
    for s in summaries:
        n_moe = len(s["ids"])
        act_str = "-" if s.get("routed_active") is None else f"{s['routed_active']}/{n_moe}"
        attn_st = "-" if s.get("attn_stalled_pct") is None else f"{s['attn_stalled_pct']:.1f}%"
        exp_st = "-" if s.get("routed_stalled_pct") is None else f"{s['routed_stalled_pct']:.1f}%"
        print(
            f"{s['run']:<20} {str(s['method']):<14} {_fmt(s['train_step'], '6d')} {_fmt(s['val_loss'], '9.4f')} "
            f"{attn_st:>10} {act_str:>11} {exp_st:>9} {_fmt(s.get('mask_first6'), '+9.4f')}"
        )


if __name__ == "__main__":
    main()
