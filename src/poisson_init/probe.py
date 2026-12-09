"""Mechanistic probing on saved weight snapshots (Table 1 Active Attention Layers, Figure 2, Figure 4, Figure 5).

Measures on one device:
  - Per-block solo attention and solo FFN removal `Delta L` (`active_attn_layers` counts MoE blocks
    with `round(Delta L, 3) >= 0.005` nats, matching the Attention Active Layers column of Table 1)
  - Joint attention group removals (`B1-2`, `B3-10`, `B11-19`, `B1-19`, `B20-31`) and lower/upper MoE removals
  - Single-token residual variance share across depth (1.0 when the residual stream carries no context)
  - Same-token top-8 routing overlap vs. shuffled-token baseline
  - Per-block shared-input positional energy, rotary offset selectivity, residual gradient flow,
    previous-token value demand, and routed-expert masking test

    python -m poisson_init.probe runs/poisson-s0/weights/step_0020000.pt --data-dir DATA --out probe.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

import torch
import torch.nn.functional as F

from . import model as model_module
from .analyze import load_snapshot, parse_snapshot_step
from .config import PRESETS
from .data import ValBatches
from .evaluate import count_active_layers, masking_test, routed_masked, val_loss
from .kernel import apply_rope
from .metrics import expert_similarity, gate_similarity


def _rms(tensors) -> float:
    sq = n = 0.0
    for t in tensors:
        if t.grad is not None:
            sq += t.grad.float().pow(2).sum().item()
            n += t.numel()
    return math.sqrt(sq / n) if n else 0.0


def _module_grads(block) -> dict[str, float]:
    attn = block.attn
    out = {
        "attn.wq": _rms([attn.wq.weight]),
        "attn.wkv_a": _rms([attn.wkv_a.weight]),
        "attn.wkv_b": _rms([attn.wkv_b.weight]),
        "attn.wo": _rms([attn.wo.weight]),
        "attn_norm": _rms([block.attn_norm.weight]),
        "ffn_norm": _rms([block.ffn_norm.weight]),
    }
    if block.is_moe:
        ffn = block.ffn
        shared_params = list(ffn.shared.parameters()) if ffn.shared is not None else []
        out.update(
            {
                "routed": _rms([ffn.w1, ffn.w3, ffn.w2]),
                "shared": _rms(shared_params),
                "router": _rms([ffn.router.weight]),
            }
        )
    else:
        out["dense"] = _rms(list(block.ffn.parameters()))
    if block.ffn_conv is not None:
        out["ffn_conv"] = _rms([block.ffn_conv])
    if attn.q_pos_bias is not None:
        out["attn.pos_bias"] = _rms([attn.q_pos_bias, attn.k_pos_bias])
    return out


def residual_gradients(model, batches: ValBatches, n_batches: int, device: torch.device) -> dict:
    was_training = model.training
    model.eval()
    states: list[torch.Tensor] = []

    def keep(module, inputs, out):
        out.retain_grad()
        states.append(out)

    hooks = [model.embed.register_forward_hook(keep)] + [b.register_forward_hook(keep) for b in model.layers]
    model.zero_grad(set_to_none=True)
    sq = cos = None
    try:
        for i in range(n_batches):
            states.clear()
            b = batches.get(i).to(device)
            loss, _ = model(b.inputs, b.targets)
            (loss / n_batches).backward()
            scale = b.targets.numel() * n_batches
            grads = [s.grad.float().reshape(-1, s.shape[-1]) * scale for s in states]
            final = grads[-1]
            batch_sq = torch.stack([g.pow(2).sum(-1).mean() for g in grads])
            batch_cos = torch.stack([F.cosine_similarity(g, final, dim=-1).mean() for g in grads])
            sq = batch_sq if sq is None else sq + batch_sq
            cos = batch_cos if cos is None else cos + batch_cos
    finally:
        for h in hooks:
            h.remove()
        model.train(was_training)
    result = {
        "resid_grad_rms": (sq / n_batches).sqrt().tolist(),
        "cos_to_final": (cos / n_batches).tolist(),
        "modules": [_module_grads(b) for b in model.layers],
    }
    model.zero_grad(set_to_none=True)
    return result


@contextmanager
def _attention_recorded(records: list[dict], skip: int = 16):
    original = model_module._attend

    def attend(q, k, v):
        qh, kh = q.transpose(1, 2).float(), k.transpose(1, 2).float()
        t = qh.shape[2]
        eff_skip = min(skip, max(1, t // 2))
        scores = (qh @ kh.transpose(-1, -2)) / math.sqrt(qh.shape[-1])
        future = torch.ones(t, t, dtype=torch.bool, device=q.device).triu(1)
        probs = scores.masked_fill(future, float("-inf")).softmax(-1)[:, :, eff_skip:]
        visible = torch.arange(eff_skip + 1, t + 1, device=q.device, dtype=torch.float32)
        entropy = -(probs * probs.clamp_min(1e-30).log()).sum(-1) / visible.log().clamp_min(1e-9)
        first = probs[..., 0]
        prev = torch.diagonal(probs, offset=eff_skip - 1, dim1=-2, dim2=-1)
        records.append(
            {
                "first": first.mean().item(),
                "prev": prev.mean().item(),
                "prev_heads": prev.mean(dim=(0, 2)),
                "self": torch.diagonal(probs, offset=eff_skip, dim1=-2, dim2=-1).mean().item(),
                "entropy": entropy.mean().item(),
                "sink_heads": (first.mean(dim=(0, 2)) > 0.5).float().mean().item(),
            }
        )
        return original(q, k, v)

    model_module._attend = attend
    try:
        yield
    finally:
        model_module._attend = original


@torch.no_grad()
def attention_stats(model, batches: ValBatches, n_batches: int, device: torch.device) -> list[dict]:
    per_batch = []
    for i in range(n_batches):
        records: list[dict] = []
        with _attention_recorded(records):
            b = batches.get(i).to(device)
            model(b.inputs, b.targets)
        per_batch.append(records)
    out = []
    for j in range(len(per_batch[0])):
        mean = {k: sum(r[j][k] for r in per_batch) / len(per_batch) for k in per_batch[0][j]}
        mean["prev_max"] = mean.pop("prev_heads").max().item()
        out.append(mean)
    return out


@torch.no_grad()
def positional_channel(
    model,
    batches: ValBatches,
    n_batches: int,
    device: torch.device,
    skip: int = 16,
) -> dict[str, list[float | None]]:
    sums: dict[int, dict[str, torch.Tensor | int]] = {}

    def keep(block):
        def pre(module, args):
            eff_skip = min(skip, max(1, args[0].shape[1] // 2))
            a, x = module, args[0][:, eff_skip:].float()
            dtype = a.wq.weight.dtype
            q = a.wq(x.to(dtype)).float().view(*x.shape[:2], a.h, a.dn + a.dr)[..., a.dn :]
            k = a.wkv_a(x.to(dtype)).float()[..., a.r :]
            parts = {"x": x.reshape(-1, x.shape[-1])}
            for suffix, biases in (("", True), ("c", False)):
                q_off, k_off = a.rope_offsets(dtype, biases)
                parts["q" + suffix] = (q if q_off is None else q + q_off).reshape(-1, a.h, a.dr)
                parts["k" + suffix] = (k if k_off is None else k + k_off).reshape(-1, a.dr)
            acc = sums.setdefault(block.layer_id, {})
            for name, v in parts.items():
                acc[f"{name}_sum"] = acc.get(f"{name}_sum", 0) + v.sum(0)
                acc[f"{name}_sq"] = acc.get(f"{name}_sq", 0) + v.pow(2).sum(dim=(0, -1))
            acc["n"] = int(acc.get("n", 0)) + x.shape[0] * x.shape[1]

        return pre

    hooks = [b.attn.register_forward_pre_hook(keep(b)) for b in model.layers]
    try:
        for i in range(n_batches):
            b = batches.get(i).to(device)
            model(b.inputs, b.targets)
    finally:
        for h in hooks:
            h.remove()

    keys = {"x": "shared_x", "q": "shared_q", "k": "shared_k", "qc": "shared_q_content", "kc": "shared_k_content"}
    out: dict[str, list[float | None]] = {key: [] for key in (*keys.values(), "pos_sel", "pos_sel_content")}
    has_bias = any(b.attn.q_pos_bias is not None for b in model.layers)
    if has_bias:
        out["pos_sel_qc_kb"], out["pos_sel_qb_kc"] = [], []
    for block in model.layers:
        a, acc = block.attn, sums[block.layer_id]
        n = int(acc["n"])
        for name, key in keys.items():
            mean = acc[f"{name}_sum"] / n
            denom = (acc[f"{name}_sq"] / n).clamp_min(1e-30)
            out[key].append((mean.pow(2).sum(-1) / denom).mean().item())
        out["pos_sel"].append(_offset_selectivity(model, a, acc["q_sum"] / n, acc["k_sum"] / n))
        out["pos_sel_content"].append(_offset_selectivity(model, a, acc["qc_sum"] / n, acc["kc_sum"] / n))
        if has_bias:
            if a.q_pos_bias is None:
                out["pos_sel_qc_kb"].append(None)
                out["pos_sel_qb_kc"].append(None)
            else:
                qb, kb = a.q_pos_bias.float().view(a.h, a.dr), a.k_pos_bias.float()
                out["pos_sel_qc_kb"].append(_offset_selectivity(model, a, acc["qc_sum"] / n, kb))
                out["pos_sel_qb_kc"].append(_offset_selectivity(model, a, qb, acc["kc_sum"] / n))
    return out


def _offset_selectivity(model, a, mq: torch.Tensor, mk: torch.Tensor) -> float:
    pos = min(512, model.rope_cos.shape[0] - 1)
    offsets = torch.arange(1, min(64, pos) + 1, device=mq.device)
    qr = apply_rope(mq.view(1, 1, a.h, a.dr), model.rope_cos[pos : pos + 1], model.rope_sin[pos : pos + 1])
    kr = apply_rope(
        mk.view(1, 1, 1, a.dr).expand(1, len(offsets), 1, a.dr),
        model.rope_cos[pos - offsets],
        model.rope_sin[pos - offsets],
    )
    scores = (qr.view(a.h, a.dr) @ kr.view(len(offsets), a.dr).T) / math.sqrt(a.dn + a.dr)
    if scores.shape[1] <= 1:
        return scores[:, 0].max().item()
    return (scores[:, 0] - scores[:, 1:].median(dim=1).values).max().item()


@torch.no_grad()
def bias_selectivity(model) -> list[float | None] | None:
    if not any(b.attn.q_pos_bias is not None for b in model.layers):
        return None
    return [
        None
        if b.attn.q_pos_bias is None
        else _offset_selectivity(
            model,
            b.attn,
            b.attn.q_pos_bias.float().view(b.attn.h, b.attn.dr),
            b.attn.k_pos_bias.float(),
        )
        for b in model.layers
    ]


@torch.enable_grad()
def value_demand(model, batches: ValBatches, n_batches: int, device: torch.device) -> dict[str, list[float]]:
    was_training = model.training
    model.eval()
    n_layers, n_heads = len(model.layers), model.cfg.n_heads
    a_prev = [torch.zeros(n_heads, device=device, requires_grad=True) for _ in range(n_layers)]
    a_self = [torch.zeros(n_heads, device=device, requires_grad=True) for _ in range(n_layers)]
    calls: list[int] = []
    original = model_module._attend

    def attend(q, k, v):
        layer = len(calls)
        calls.append(layer)
        o, vf = original(q, k, v).float(), v.float()
        to_prev = torch.cat([torch.zeros_like(vf[:, :1]), vf[:, :-1] - o[:, 1:]], dim=1)
        o = o + a_prev[layer].view(1, 1, -1, 1) * to_prev + a_self[layer].view(1, 1, -1, 1) * (vf - o)
        return o.to(v.dtype)

    grads = [torch.zeros(n_heads, device=device) for _ in range(2 * n_layers)]
    model_module._attend = attend
    try:
        for i in range(n_batches):
            calls.clear()
            b = batches.get(i).to(device)
            loss, _ = model(b.inputs, b.targets)
            for g, d in zip(grads, torch.autograd.grad(loss, a_prev + a_self)):
                g -= d / n_batches
    finally:
        model_module._attend = original
        model.train(was_training)
    prev, own = grads[:n_layers], grads[n_layers:]
    return {
        "prev_max": [g.max().item() for g in prev],
        "prev_mean": [g.mean().item() for g in prev],
        "self_max": [g.max().item() for g in own],
    }


@contextmanager
def _removed(block, part: str):
    module = block.attn if part == "attn" else block.ffn
    if part == "attn":
        module.forward = lambda x, cos, sin: torch.zeros_like(x)
    elif block.is_moe:
        module.forward = lambda h: (torch.zeros_like(h), None)
    else:
        module.forward = lambda h: torch.zeros_like(h)
    try:
        yield
    finally:
        del module.forward


@torch.no_grad()
def block_ablations(model, batches: ValBatches, n_batches: int, device: torch.device) -> dict:
    base = val_loss(model, batches, n_batches, device)
    out: dict[str, object] = {"attn": [], "ffn": []}
    for block in model.layers:
        for part in ("attn", "ffn"):
            with _removed(block, part):
                cast_list = out[part]
                assert isinstance(cast_list, list)
                cast_list.append(val_loss(model, batches, n_batches, device) - base)
    moe_attn_deltas = [out["attn"][b.layer_id] for b in model.moe_blocks]  # type: ignore[index]
    out["active_attn_layers"] = count_active_layers(moe_attn_deltas)
    return out


MIN_OCCURRENCES = 20


def _frequent(counts: torch.Tensor) -> torch.Tensor:
    frequent = (counts >= MIN_OCCURRENCES).nonzero().flatten()
    if len(frequent) == 0:
        raise ValueError(f"no token occurs {MIN_OCCURRENCES} times; probe more tokens")
    return frequent


@torch.no_grad()
def token_explained(model, batches: ValBatches, n_batches: int, device: torch.device) -> list[float]:
    counts = torch.bincount(torch.cat([batches.get(i).inputs.reshape(-1) for i in range(n_batches)]))
    frequent = _frequent(counts)
    index = torch.full_like(counts, -1)
    index[frequent] = torch.arange(len(frequent))
    index = index.to(device)
    n_states = len(model.layers) + 1
    sums = torch.zeros(n_states, len(frequent), model.cfg.d_model, dtype=torch.float64, device=device)
    sq = torch.zeros(n_states, dtype=torch.float64, device=device)
    state: dict = {}

    def keep(module, inputs, out):
        h = out.reshape(-1, out.shape[-1])[state["rows"]].double()
        sums[state["pos"]].index_add_(0, state["ids"], h)
        sq[state["pos"]] += h.pow(2).sum()
        state["pos"] += 1

    hooks = [model.embed.register_forward_hook(keep)] + [b.register_forward_hook(keep) for b in model.layers]
    try:
        for i in range(n_batches):
            b = batches.get(i).to(device)
            ids = index[b.inputs.reshape(-1)]
            state.update(rows=ids >= 0, ids=ids[ids >= 0], pos=0)
            model(b.inputs, b.targets)
    finally:
        for h in hooks:
            h.remove()
    n = counts[frequent].to(device, torch.float64)
    mean_part = sums.sum(1).pow(2).sum(-1) / n.sum()
    between = (sums.pow(2).sum(-1) / n).sum(-1) - mean_part
    denom = sq - mean_part
    explained = torch.where(denom > 1e-30, between / denom.clamp_min(1e-30), torch.ones_like(denom))
    return explained.tolist()


@torch.no_grad()
def routing_determinism(model, batches: ValBatches, n_batches: int, device: torch.device) -> dict[str, list[float]]:
    picks: dict[int, list[torch.Tensor]] = {b.layer_id: [] for b in model.moe_blocks}

    def hook(layer_id):
        def pre(module, args):
            scores = torch.sigmoid(F.linear(args[0].float(), module.router.weight.float()))
            picks[layer_id].append(torch.topk(scores + module.expert_bias, module.top_k, dim=-1).indices.cpu())

        return pre

    tokens = []
    hooks = [b.ffn.register_forward_pre_hook(hook(b.layer_id)) for b in model.moe_blocks]
    try:
        for i in range(n_batches):
            b = batches.get(i).to(device)
            tokens.append(b.inputs.reshape(-1).cpu())
            model(b.inputs, b.targets)
    finally:
        for h in hooks:
            h.remove()
    tok = torch.cat(tokens)
    frequent = _frequent(torch.bincount(tok))
    shuffled = tok[torch.randperm(len(tok), generator=torch.Generator().manual_seed(0))]
    out: dict[str, list[float]] = {"real": [], "shuffled": []}
    top_n = min(8, model.cfg.n_experts)
    for chunks in picks.values():
        idx = torch.cat(chunks)
        for key, labels in (("real", tok), ("shuffled", shuffled)):
            hist = torch.zeros(int(tok.max()) + 1, model.cfg.n_experts)
            hist.index_put_(
                (labels.repeat_interleave(idx.shape[1]), idx.reshape(-1)),
                torch.ones(idx.numel()),
                accumulate=True,
            )
            top_mass = hist.topk(top_n, dim=1).values.sum(1)
            out[key].append((top_mass[frequent] / hist[frequent].sum(1)).mean().item())
    return out


@contextmanager
def _shared_removed(blocks):
    patched = []
    try:
        for b in blocks:
            if b.ffn.shared is not None:
                b.ffn.shared.forward = lambda x: torch.zeros_like(x)
                patched.append(b)
        yield
    finally:
        for b in patched:
            del b.ffn.shared.forward


@torch.no_grad()
def group_removals(model, batches: ValBatches, n_batches: int, device: torch.device, split: int) -> dict[str, float]:
    base = val_loss(model, batches, n_batches, device)
    out = {}
    for name, blocks in (
        ("lower", [b for b in model.moe_blocks if b.layer_id <= split]),
        ("upper", [b for b in model.moe_blocks if b.layer_id > split]),
    ):
        with routed_masked(model, [b.layer_id for b in blocks]):
            out[f"{name}_routed"] = val_loss(model, batches, n_batches, device) - base
        with _shared_removed(blocks):
            out[f"{name}_shared"] = val_loss(model, batches, n_batches, device) - base
    return out


ATTENTION_GROUPS = {"B1-2": (1, 2), "B3-10": (3, 10), "B11-19": (11, 19), "B1-19": (1, 19), "B20-31": (20, 31)}


@torch.no_grad()
def attention_group_removals(model, batches: ValBatches, n_batches: int, device: torch.device) -> dict[str, float]:
    base = val_loss(model, batches, n_batches, device)
    out = {}
    for name, (lo, hi) in ATTENTION_GROUPS.items():
        blocks = [b for b in model.layers if lo <= b.layer_id <= hi]
        if blocks:
            with ExitStack() as stack:
                for b in blocks:
                    stack.enter_context(_removed(b, "attn"))
                out[name] = val_loss(model, batches, n_batches, device) - base
    return out


def probe(
    path: Path,
    model_name: str,
    data_dir: Path,
    seq_len: int | None,
    micro_batch: int,
    mask_tokens: int,
    grad_tokens: int,
    attn_tokens: int,
    ablation_tokens: int,
    device: torch.device,
    context_tokens: int = 65_536,
    routing_tokens: int = 131_072,
    removal_tokens: int = 262_144,
    split: int = 19,
) -> dict:
    model = load_snapshot(path, model_name, device)
    eff_seq_len = model.cfg.max_seq_len if seq_len is None else seq_len
    if not 2 <= eff_seq_len <= model.cfg.max_seq_len:
        raise ValueError(f"seq_len must be in [2, {model.cfg.max_seq_len}], got {eff_seq_len}")
    val = ValBatches(data_dir, eff_seq_len, micro_batch, 0, 1)
    small = ValBatches(data_dir, eff_seq_len, 1, 0, 1)
    out: dict = {
        "weights": str(path),
        "step": parse_snapshot_step(path),
        "gate": gate_similarity(model),
        "similarity": expert_similarity(model),
    }
    if grad_tokens:
        out["grads"] = residual_gradients(model, small, small.n_batches(grad_tokens), device)
        out["value_demand"] = value_demand(model, small, small.n_batches(grad_tokens), device)
    if attn_tokens:
        out["attention"] = attention_stats(model, small, small.n_batches(attn_tokens), device)
        out["positional"] = positional_channel(model, small, small.n_batches(attn_tokens), device)
        bs = bias_selectivity(model)
        if bs is not None:
            out["bias_sel"] = bs
    if ablation_tokens:
        out["ablation"] = block_ablations(model, val, val.n_batches(ablation_tokens), device)
    if context_tokens:
        out["token_explained"] = token_explained(model, val, val.n_batches(context_tokens), device)
    if routing_tokens:
        out["routing_determinism"] = routing_determinism(model, val, val.n_batches(routing_tokens), device)
    if removal_tokens:
        out["group_removal"] = group_removals(model, val, val.n_batches(removal_tokens), device, split)
        out["attn_group_removal"] = attention_group_removals(model, val, val.n_batches(removal_tokens), device)
    if mask_tokens:
        out["mask"] = masking_test(model, val, val.n_batches(mask_tokens), device)
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("weights", type=Path, nargs="+")
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", default="5b", choices=sorted(PRESETS))
    p.add_argument("--seq-len", type=int, default=None, help="Probe sequence length (default: model max_seq_len)")
    p.add_argument("--micro-batch", type=int, default=8)
    p.add_argument("--mask-tokens", type=int, default=2_097_152)
    p.add_argument("--grad-tokens", type=int, default=65_536)
    p.add_argument("--attn-tokens", type=int, default=16_384)
    p.add_argument("--ablation-tokens", type=int, default=524_288)
    p.add_argument("--context-tokens", type=int, default=65_536)
    p.add_argument("--routing-tokens", type=int, default=131_072)
    p.add_argument("--removal-tokens", type=int, default=262_144)
    p.add_argument("--split", type=int, default=19, help="Last MoE block of the shallow-to-middle group")
    args = p.parse_args(argv)
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for path in args.weights:
        t0 = time.time()
        result = probe(
            path,
            args.model,
            args.data_dir,
            args.seq_len,
            args.micro_batch,
            args.mask_tokens,
            args.grad_tokens,
            args.attn_tokens,
            args.ablation_tokens,
            device,
            args.context_tokens,
            args.routing_tokens,
            args.removal_tokens,
            args.split,
        )
        with open(args.out, "a") as f:
            f.write(json.dumps(result) + "\n")
        print(f"{path}: {sorted(result)} in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
