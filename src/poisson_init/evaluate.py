"""Validation loss and per-layer routed-expert masking evaluation.

The masking test zeroes the routed-expert branch in selected MoE layers (keeping residual skips
and the shared expert active) and measures the validation loss increase `Delta L`. As defined in
Appendix E.3 of the paper, a block counts as active when `round(Delta L, 3) >= 0.005` nats.
"""

from __future__ import annotations

from contextlib import contextmanager

import torch

from .dist import all_reduce_sum

WRITES = ("resid_in", "attn_out", "resid_mid", "ffn_out", "routed_out", "shared_out")


@torch.no_grad()
def val_losses(
    model,
    batches,
    n_batches: int,
    device: torch.device,
    lens_layer: int | None = None,
) -> tuple[float, float | None]:
    """Validation loss, plus early-layer readout loss after `lens_layer` when requested."""
    was_training = model.training
    model.eval()
    total = torch.zeros(3, dtype=torch.float64, device=device)
    try:
        for i in range(n_batches):
            b = batches.get(i).to(device)
            loss, lens = model(b.inputs, b.targets, aux_layer=lens_layer)
            total[0] += loss.double() * b.targets.numel()
            total[1] += b.targets.numel()
            if lens is not None:
                total[2] += lens.double() * b.targets.numel()
    finally:
        model.train(was_training)
    all_reduce_sum(total)
    return (total[0] / total[1]).item(), (total[2] / total[1]).item() if lens_layer is not None else None


def val_loss(model, batches, n_batches: int, device: torch.device) -> float:
    return val_losses(model, batches, n_batches, device)[0]


def mask_sets(model) -> dict[str, list[int]]:
    """Each MoE block individually (`L1..L31`), plus joint `L1-3` and `L1-6` groups."""
    ids = [b.layer_id for b in model.moe_blocks]
    sets = {f"L{i}": [i] for i in ids}
    for n in (3, 6):
        if len(ids) >= n:
            sets[f"L{ids[0]}-{ids[n - 1]}"] = ids[:n]
    return sets


@contextmanager
def routed_masked(model, layer_ids):
    chosen = set(layer_ids)
    blocks = [b for b in model.moe_blocks if b.layer_id in chosen]
    for b in blocks:
        b.ffn.mask_routed = True
    try:
        yield
    finally:
        for b in blocks:
            b.ffn.mask_routed = False


def _recorded_means(model, device: torch.device) -> tuple[torch.Tensor, float]:
    rows = [b.record for b in model.layers] + [model.record]
    sums = torch.zeros(len(rows), len(WRITES) + 1, dtype=torch.float64, device=device)
    for i, record in enumerate(rows):
        for j, key in enumerate(WRITES):
            if key in record:
                sums[i, j] = record[key]
        sums[i, -1] = record.get("tokens", 0)
    if "final" in model.record:
        sums[-1, 0] = model.record["final"]
    all_reduce_sum(sums)
    means = sums[:, :-1] / sums[:, -1:].clamp_min(1)
    return means[:-1], means[-1, 0].item()


def count_active_layers(deltas: list[float] | dict[str, float], threshold: float = 0.005) -> int:
    """Count MoE blocks satisfying `round(Delta L, 3) >= threshold` (Table 1 & Appendix E.3)."""
    if isinstance(deltas, dict):
        values = [v for k, v in deltas.items() if k.startswith("L") and "-" not in k]
    else:
        values = list(deltas)
    return sum(round(float(v), 3) >= threshold for v in values)


def masking_test(model, batches, n_batches: int, device: torch.device) -> dict:
    """Evaluate unmasked validation loss, Block-1 lens loss, residual-stream write norms,
    and per-layer / joint routed-expert masking `Delta L`."""
    recorders = [model, *model.layers]
    for m in recorders:
        m.recording, m.record = True, {}
    try:
        base, lens = val_losses(model, batches, n_batches, device, model.moe_blocks[0].layer_id)
    finally:
        for m in recorders:
            m.recording = False
    means, final = _recorded_means(model, device)
    col = {k: j for j, k in enumerate(WRITES)}
    moe = [i for i, b in enumerate(model.layers) if b.is_moe]
    ratios = [(means[i, col["routed_out"]] / means[i, col["resid_mid"]].clamp_min(1e-12)).item() for i in moe]
    writes = {k: means[:, j].tolist() for k, j in col.items()}
    writes["final_resid"] = final
    delta = {}
    for name, ids in mask_sets(model).items():
        with routed_masked(model, ids):
            delta[name] = val_loss(model, batches, n_batches, device) - base
    return {
        "loss": base,
        "lens_l1": lens,
        "delta": delta,
        "active_routed_layers": count_active_layers(delta),
        "routed_over_resid": ratios,
        "writes": writes,
    }
