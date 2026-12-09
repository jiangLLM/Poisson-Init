"""Layerwise routed-expert and attention diagnostics from weights, AdamW second moments, and routing counts."""

from __future__ import annotations

import torch

from .dist import all_reduce_sum, gather_rows, local

DEFAULT_EPS = 1e-8


def _routed(block) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    moe = block.ffn
    return moe.w1, moe.w3, moe.w2


def attn_weights(block) -> list[torch.Tensor]:
    """Attention projection weights excluding pre-rotation biases so attention metrics compare identical tensors."""
    return [p for name, p in block.attn.named_parameters() if not name.endswith("_pos_bias")]


@torch.no_grad()
def expert_norms(model) -> torch.Tensor:
    """`[moe_layers, experts]` float32 on CPU: joint Frobenius norm of each routed expert's `(w1, w3, w2)`."""
    rows = []
    for block in model.moe_blocks:
        sq = sum(local(w).float().pow(2).sum(dim=(1, 2)) for w in _routed(block))
        rows.append(gather_rows(sq).sqrt())
    return torch.stack(rows).cpu()


@torch.no_grad()
def _norm(params) -> float:
    params = list(params)
    if not params:
        return 0.0
    sq = sum(local(p).float().pow(2).sum() for p in params)
    return all_reduce_sum(sq).sqrt().item()


@torch.no_grad()
def _mean(p: torch.Tensor) -> float:
    acc = torch.stack(
        [
            local(p).float().sum().double(),
            torch.tensor(float(local(p).numel()), dtype=torch.float64, device=local(p).device),
        ]
    )
    all_reduce_sum(acc)
    return (acc[0] / acc[1].clamp_min(1)).item()


@torch.no_grad()
def _column_rms(p: torch.Tensor) -> list[float]:
    return (all_reduce_sum(local(p).float().pow(2).sum(0)) / p.shape[0]).sqrt().tolist()


@torch.no_grad()
def module_norms(model) -> dict[str, list]:
    """Per-MoE-layer parameter norms for shared expert, router, attention projections, RMSNorm gains,
    ShortConv taps (if enabled), and rotary bias norms (if enabled)."""
    out: dict[str, list] = {"shared": [], "router": [], "attn": [], "attn_norm_gain": [], "ffn_norm_gain": []}
    convs = any(block.ffn_conv is not None for block in model.moe_blocks)
    if convs:
        out["ffn_conv_rms"] = []
    for block in model.moe_blocks:
        moe = block.ffn
        out["shared"].append(_norm(moe.shared.parameters()) if moe.shared is not None else 0.0)
        out["router"].append(_norm(moe.router.parameters()))
        out["attn"].append(_norm(attn_weights(block)))
        out["attn_norm_gain"].append(_mean(block.attn_norm.weight))
        out["ffn_norm_gain"].append(_mean(block.ffn_norm.weight))
        if convs:
            out["ffn_conv_rms"].append(_column_rms(block.ffn_conv) if block.ffn_conv is not None else [])
    if any(b.attn.q_pos_bias is not None for b in model.layers):
        out["q_pos_bias_norm"] = [
            _norm([b.attn.q_pos_bias]) if b.attn.q_pos_bias is not None else 0.0 for b in model.layers
        ]
        out["k_pos_bias_norm"] = [
            _norm([b.attn.k_pos_bias]) if b.attn.k_pos_bias is not None else 0.0 for b in model.layers
        ]
    return out


def _top_eig(gram: torch.Tensor, iters: int = 100) -> torch.Tensor:
    """Largest eigenvalue of each PSD matrix in `[batch, n, n]` via batched power iteration."""
    v = torch.ones(*gram.shape[:2], 1, dtype=gram.dtype, device=gram.device)
    for _ in range(iters):
        v = torch.nn.functional.normalize(gram @ v, dim=1)
    return (v.transpose(1, 2) @ gram @ v).flatten()


@torch.no_grad()
def gate_similarity(model) -> dict[str, list[float]]:
    """Per-MoE-layer routed-expert gate `w1` collinearity and rank-1 singular-energy share."""
    out: dict[str, list[float]] = {"gate_cos_median": [], "gate_cos_above_0.3": [], "gate_rank1_energy": []}
    for block in model.moe_blocks:
        w = local(block.ffn.w1).float()
        rank1 = gather_rows(_top_eig(w @ w.transpose(1, 2)) / w.pow(2).sum(dim=(1, 2)).clamp_min(1e-30))
        flat = gather_rows(w.flatten(1))
        flat = flat / flat.norm(dim=1, keepdim=True).clamp_min(1e-30)
        cos = flat @ flat.T
        pairs = cos[torch.triu_indices(*cos.shape, offset=1, device=cos.device).unbind()]
        out["gate_cos_median"].append(pairs.median().item())
        out["gate_cos_above_0.3"].append((pairs > 0.3).float().mean().item())
        out["gate_rank1_energy"].append(rank1.median().item())
    return out


@torch.no_grad()
def expert_similarity(model) -> dict[str, list[float]]:
    """Per-MoE-layer mean pairwise `|cos|` and top-1 Gram trace share across flattened `(w1, w3, w2)`."""
    out: dict[str, list[float]] = {"cos_abs": [], "top1_energy": []}
    for block in model.moe_blocks:
        x = torch.cat([local(w).float().flatten(1) for w in _routed(block)], dim=1)
        gram = (x @ x.T).double()
        n = gram.diagonal().clamp_min(1e-300).sqrt()
        cos = (gram / (n[:, None] * n[None, :])).abs()
        k = cos.shape[0]
        cos_abs = (cos.sum() - cos.diagonal().sum()) / max(k * (k - 1), 1)
        top1 = torch.linalg.eigvalsh(gram)[-1] / gram.diagonal().sum().clamp_min(1e-300)
        acc = torch.stack([cos_abs, top1, torch.ones_like(top1)])
        all_reduce_sum(acc)
        out["cos_abs"].append((acc[0] / acc[2]).item())
        out["top1_energy"].append((acc[1] / acc[2]).item())
    return out


def norm_summary(norms: torch.Tensor, init: torch.Tensor) -> dict[str, list[float]]:
    q = torch.quantile(norms, torch.tensor([0.1, 0.5, 0.9]), dim=1)
    return {
        "p10": q[0].tolist(),
        "median": q[1].tolist(),
        "p90": q[2].tolist(),
        "min": norms.min(1).values.tolist(),
        "median_rel_init": (q[1] / torch.quantile(init, 0.5, dim=1)).tolist(),
    }


@torch.no_grad()
def grad_stats(model) -> dict[str, list[float]]:
    """Per-MoE-layer pre-clip gradient RMS for routed experts, shared expert, attention, and rotary biases."""
    out: dict[str, list[float]] = {"routed_grad_rms": [], "shared_grad_rms": [], "attn_grad_rms": []}
    for block in model.moe_blocks:
        moe = block.ffn
        for key, params in (
            ("routed_grad_rms", _routed(block)),
            ("shared_grad_rms", list(moe.shared.parameters()) if moe.shared is not None else []),
            ("attn_grad_rms", attn_weights(block)),
        ):
            acc = torch.zeros(2, dtype=torch.float64, device=moe.expert_bias.device)
            for p in params:
                if p.grad is not None:
                    g = local(p.grad).float()
                    acc[0] += g.pow(2).sum().double()
                    acc[1] += g.numel()
            all_reduce_sum(acc)
            out[key].append((acc[0] / acc[1].clamp_min(1)).sqrt().item())
    if any(b.attn.q_pos_bias is not None for b in model.layers):
        out["pos_bias_grad_rms"] = []
        dev = local(model.layers[0].attn_norm.weight).device
        for b in model.layers:
            acc = torch.zeros(2, dtype=torch.float64, device=dev)
            if b.attn.q_pos_bias is not None:
                for p in (b.attn.q_pos_bias, b.attn.k_pos_bias):
                    if p.grad is not None:
                        g = local(p.grad).float()
                        acc[0] += g.pow(2).sum().double()
                        acc[1] += g.numel()
            all_reduce_sum(acc)
            out["pos_bias_grad_rms"].append((acc[0] / acc[1].clamp_min(1)).sqrt().item())
    return out


@torch.no_grad()
def optimizer_stats(model, optimizer, eps: float) -> dict[str, list[float]] | None:
    """Per-MoE-layer AdamW moment statistics and stalled parameter shares (`sqrt(v) < 1e-8` and `< eps`)."""
    out: dict[str, list[float]] = {
        k: []
        for k in (
            "routed_m",
            "routed_sqrt_v",
            "routed_below_1e-8",
            "routed_below_eps",
            "shared_m",
            "shared_sqrt_v",
            "attn_m",
            "attn_sqrt_v",
            "shared_below_1e-8",
            "attn_below_1e-8",
        )
    }
    for block in model.moe_blocks:
        m_sum = v_sum = below_default = below_eps = 0
        per_expert = 0
        for w in _routed(block):
            state = optimizer.state.get(w)
            if not state or "exp_avg" not in state:
                return None
            m = local(state["exp_avg"]).float()
            sv = local(state["exp_avg_sq"]).float().sqrt()
            m_sum = m_sum + m.abs().sum(dim=(1, 2))
            v_sum = v_sum + sv.sum(dim=(1, 2))
            below_default = below_default + (sv < DEFAULT_EPS).sum().double()
            below_eps = below_eps + (sv < eps).sum().double()
            per_expert += m[0].numel()
        m_e, v_e = gather_rows(m_sum) / per_expert, gather_rows(v_sum) / per_expert
        below = all_reduce_sum(torch.stack([below_default, below_eps])) / (per_expert * m_e.numel())
        out["routed_m"].append(m_e.median().item())
        out["routed_sqrt_v"].append(v_e.median().item())
        out["routed_below_1e-8"].append(below[0].item())
        out["routed_below_eps"].append(below[1].item())

        shared = None if block.ffn.shared is None else list(block.ffn.shared.parameters())
        for name, params in (("shared", shared), ("attn", attn_weights(block))):
            if params is None:
                for key in ("m", "sqrt_v", "below_1e-8"):
                    out[f"{name}_{key}"].append(0.0)
                continue
            acc = torch.zeros(4, dtype=torch.float64, device=block.ffn.expert_bias.device)
            for p in params:
                state = optimizer.state.get(p)
                if not state or "exp_avg" not in state:
                    continue
                sv = local(state["exp_avg_sq"]).float().sqrt()
                acc[0] += local(state["exp_avg"]).float().abs().sum().double()
                acc[1] += sv.sum().double()
                acc[2] += sv.numel()
                acc[3] += (sv < DEFAULT_EPS).sum().double()
            all_reduce_sum(acc)
            out[f"{name}_m"].append((acc[0] / acc[2].clamp_min(1)).item())
            out[f"{name}_sqrt_v"].append((acc[1] / acc[2].clamp_min(1)).item())
            out[f"{name}_below_1e-8"].append((acc[3] / acc[2].clamp_min(1)).item())
    return out


def load_stats(counts: torch.Tensor) -> dict[str, list[float]]:
    """Router load violation `max_i (c_i - mean) / mean` and idle expert count per MoE layer."""
    c = counts.float().cpu()
    mean = c.mean(dim=1)
    return {
        "max_vio": ((c.max(dim=1).values - mean) / mean.clamp_min(1e-9)).tolist(),
        "idle": (c == 0).sum(dim=1).tolist(),
    }
