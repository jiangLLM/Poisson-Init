"""Closed-form Poisson-kernel attention initialization (Algorithm 1).

Implements standalone, dependency-minimal (`torch` only) helpers for adding
multi-scale pre-rotation RoPE biases and variance-preserving W_o rescaling to
MHA, GQA, and MLA rotary attention blocks without modifying RoPE or FlashAttention/SDPA.
"""

from __future__ import annotations

import math
from typing import Literal

import torch
import torch.nn as nn

try:
    from torch.distributed.tensor import DTensor, Replicate, Shard
except ImportError:  # pragma: no cover - builds without torch.distributed
    DTensor = ()  # type: ignore[assignment,misc]
    Replicate = None  # type: ignore[assignment,misc]
    Shard = None  # type: ignore[assignment,misc]

RopeLayout = Literal["split_half", "interleaved"]


def _validate_rope_args(
    n_heads: int,
    rope_dim: int,
    head_dim: int | None,
    rope_theta: float,
    rope_layout: str,
) -> int:
    if n_heads < 1:
        raise ValueError(f"n_heads must be >= 1, got {n_heads}")
    if rope_dim < 2 or rope_dim % 2 != 0:
        raise ValueError(f"rope_dim must be a positive even integer, got {rope_dim}")
    d_qk = rope_dim if head_dim is None else head_dim
    if d_qk < rope_dim:
        raise ValueError(f"head_dim ({d_qk}) must be >= rope_dim ({rope_dim})")
    if rope_theta <= 1.0:
        raise ValueError(f"rope_theta must be > 1.0, got {rope_theta}")
    if rope_layout not in ("split_half", "interleaved"):
        raise ValueError(f"rope_layout must be 'split_half' or 'interleaved', got {rope_layout!r}")
    return d_qk


def _validate_tp_args(n_heads: int, tp_rank: int, tp_size: int) -> tuple[int, int]:
    if tp_size < 1:
        raise ValueError(f"tp_size must be >= 1, got {tp_size}")
    if not 0 <= tp_rank < tp_size:
        raise ValueError(f"tp_rank must be in [0, {tp_size}), got {tp_rank}")
    if n_heads % tp_size != 0:
        raise ValueError(f"n_heads ({n_heads}) must be divisible by tp_size ({tp_size})")
    local_heads = n_heads // tp_size
    return tp_rank * local_heads, (tp_rank + 1) * local_heads


def _resolve_device(device: torch.device | str | None) -> torch.device:
    return torch.empty(0).device if device is None else torch.device(device)


def _pack_planes(x_cos: torch.Tensor, x_sin: torch.Tensor, rope_layout: RopeLayout) -> torch.Tensor:
    """Pack planar `(x, y)` coordinates into `split_half` `[x_0..x_{P-1}, y_0..y_{P-1}]`
    or `interleaved` `[x_0, y_0, ..., x_{P-1}, y_{P-1}]` layout."""
    if rope_layout == "split_half":
        return torch.cat([x_cos, x_sin], dim=-1)
    return torch.stack([x_cos, x_sin], dim=-1).flatten(-2)


def _copy_into_param_(param: torch.Tensor, full_value: torch.Tensor) -> None:
    """Copy a full unsharded tensor into `param` (plain `Tensor` or FSDP2/TP `DTensor`)."""
    if isinstance(param, DTensor):
        local_p = param.to_local()
        mesh = param.device_mesh
        rep = DTensor.from_local(
            full_value.to(device=local_p.device, dtype=local_p.dtype),
            mesh,
            [Replicate()] * mesh.ndim,
            run_check=False,
        )
        local_p.copy_(rep.redistribute(mesh, param.placements).to_local())
    else:
        param.copy_(full_value.to(device=param.device, dtype=param.dtype))


def rope_tables(dim: int, max_len: int, theta: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute `(cos, sin)` tables of shape `[max_len, dim // 2]` in float32."""
    if dim < 2 or dim % 2 != 0:
        raise ValueError(f"RoPE dim must be a positive even integer, got {dim}")
    if max_len < 0:
        raise ValueError(f"max_len must be >= 0, got {max_len}")
    inv = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    freqs = torch.outer(torch.arange(max_len, dtype=torch.float32), inv)
    return freqs.cos(), freqs.sin()


def apply_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    rope_layout: RopeLayout = "split_half",
    head_first: bool = False,
) -> torch.Tensor:
    """Apply rotary position embeddings to 4D or 3D rotary query/key tensors.

    Supported shapes:
      - 4D `[batch, seq, heads, rope_dim]` (`head_first=False`, default)
      - 4D `[batch, heads, seq, rope_dim]` (`head_first=True`, HuggingFace / PyTorch SDPA layout)
      - 3D `[batch, seq, rope_dim]` (shared decoupled MLA rotary key)
    `cos` and `sin` may have shape `[seq, rope_dim // 2]` or `[batch, seq, rope_dim // 2]`.
    """
    if rope_layout not in ("split_half", "interleaved"):
        raise ValueError(f"rope_layout must be 'split_half' or 'interleaved', got {rope_layout!r}")
    if x.ndim not in (3, 4):
        raise ValueError(f"apply_rope expects a 3D or 4D tensor, got shape {tuple(x.shape)}")
    if cos.shape != sin.shape or cos.ndim not in (2, 3):
        raise ValueError(
            f"cos and sin must have matching 2D or 3D shapes, got {tuple(cos.shape)} vs {tuple(sin.shape)}"
        )
    half_dim = cos.shape[-1]
    if x.shape[-1] != 2 * half_dim:
        raise ValueError(f"x.shape[-1]={x.shape[-1]} must equal 2 * cos.shape[-1]={2 * half_dim}")

    seq_axis = 2 if (x.ndim == 4 and head_first) else 1
    seq_len = x.shape[seq_axis]
    if cos.shape[-2] != seq_len:
        hint = (
            " (pass head_first=True for [batch, heads, seq, rope_dim] tensors)"
            if (x.ndim == 4 and not head_first and x.shape[2] == cos.shape[-2])
            else ""
        )
        raise ValueError(
            f"sequence length mismatch: x.shape[{seq_axis}]={seq_len} vs cos.shape[-2]={cos.shape[-2]}{hint}"
        )
    if cos.ndim == 3 and cos.shape[0] not in (1, x.shape[0]):
        raise ValueError(f"batch size mismatch: x.shape[0]={x.shape[0]} vs cos.shape[0]={cos.shape[0]}")

    xf = x.float()
    cf, sf = cos.float(), sin.float()
    if x.ndim == 3:
        cos_b = cf[None, :, :] if cf.ndim == 2 else cf
        sin_b = sf[None, :, :] if sf.ndim == 2 else sf
    elif head_first:
        cos_b = cf[None, None, :, :] if cf.ndim == 2 else cf[:, None, :, :]
        sin_b = sf[None, None, :, :] if sf.ndim == 2 else sf[:, None, :, :]
    else:
        cos_b = cf[None, :, None, :] if cf.ndim == 2 else cf[:, :, None, :]
        sin_b = sf[None, :, None, :] if sf.ndim == 2 else sf[:, :, None, :]

    if rope_layout == "split_half":
        x1, x2 = xf.chunk(2, dim=-1)
        out = torch.cat([x1 * cos_b - x2 * sin_b, x1 * sin_b + x2 * cos_b], dim=-1)
    else:
        x1 = xf[..., 0::2]
        x2 = xf[..., 1::2]
        out = torch.stack([x1 * cos_b - x2 * sin_b, x1 * sin_b + x2 * cos_b], dim=-1).flatten(-2)
    return out.type_as(x)


def poisson_rotary_biases(
    n_heads: int,
    rope_dim: int,
    head_dim: int | None = None,
    *,
    rope_theta: float = 10000.0,
    rope_layout: RopeLayout = "split_half",
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute closed-form Poisson-kernel pre-rotation RoPE biases (Algorithm 1, lines 1-2 & 5).

    Args:
        n_heads: Number of query attention heads `H`.
        rope_dim: Rotary subspace dimension `d_rope = 2 * P` per head.
        head_dim: Full query-key dot-product dimension `d_qk` used in `1 / sqrt(d_qk)`
            attention scaling. Defaults to `rope_dim` (full RoPE); pass `qk_nope_dim + qk_rope_dim`
            for partial RoPE or decoupled MLA.
        rope_theta: RoPE base period `theta_base` (default: `10000.0`).
        rope_layout: `"split_half"` (`x.chunk(2, dim=-1)`, HuggingFace Llama/Qwen/Mistral & MLA)
            or `"interleaved"` (`x.view(..., P, 2)`).
        device: Target device for the returned tensors (supports CPU, CUDA, MPS, Meta).
        dtype: Target floating-point dtype (default: `torch.float32`).

    Returns:
        `(q_bias, k_bias)` with shapes `[n_heads, rope_dim]` and `[rope_dim]`.
        Because head-specific damping `exp(-tau_h * theta_f)` enters only `q_bias`,
        `k_bias` is shared across all heads in MHA, GQA, and MLA.
    """
    d_qk = _validate_rope_args(n_heads, rope_dim, head_dim, rope_theta, rope_layout)
    target_device = _resolve_device(device)
    if target_device.type == "meta":
        return (
            torch.empty((n_heads, rope_dim), device="meta", dtype=dtype),
            torch.empty((rope_dim,), device="meta", dtype=dtype),
        )

    # Compute closed-form kernel weights in IEEE float64 on CPU (compatible with MPS/CUDA/CPU).
    n_planes = rope_dim // 2
    ln_rho = math.log(rope_theta) / n_planes
    amp = math.sqrt(2.0 * math.sqrt(d_qk) * ln_rho)

    theta = rope_theta ** (-torch.arange(n_planes, dtype=torch.float64) / n_planes)
    tau = rope_theta ** (torch.arange(n_heads, dtype=torch.float64) / n_heads)
    q_mag = amp * torch.exp(-tau[:, None] * theta[None, :])

    q_bias = _pack_planes(q_mag, torch.zeros_like(q_mag), rope_layout).to(device=target_device, dtype=dtype)
    k_first = torch.full((n_planes,), amp, dtype=torch.float64)
    k_bias = _pack_planes(k_first, torch.zeros_like(k_first), rope_layout).to(device=target_device, dtype=dtype)
    return q_bias, k_bias


def structured_rotary_biases(
    kind: str,
    n_heads: int,
    rope_dim: int,
    head_dim: int | None = None,
    *,
    rope_theta: float = 10000.0,
    local_heads: int = 0,
    local_amp: float = 12.0,
    rope_layout: RopeLayout = "split_half",
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute structured pre-rotation RoPE biases for `poisson` and paper ablation priors.

    Supported `kind` values:
      - `"poisson"`: Half-plane Poisson kernel `kappa_h(Delta) ~ tau_h / (tau_h^2 + Delta^2)`
        with `tau_h = rope_theta^(h / H)` and `a^2 = 2 * sqrt(d_qk) * ln(rho)`.
      - `"cauchy"`: Phase-shifted complex-pole Frullani kernel (`beta = 1 / pi, omega = 1`)
        peaking near `Delta = tau_h` (Table 2 & Section 4.5).
      - `"offsets"`: First `local_heads` heads rotated to integer offsets `Delta in {1..local_heads}`
        at squared amplitude `local_amp` (`Local` and `Local (Shallow)` in Table 2).
      - `"ladder"`: Hard low-pass plane cutoffs across `local_heads` (all `n_heads` when `local_heads <= 0`)
        at squared amplitude `local_amp` (`Frequency Ladder` in Table 2).
    """
    d_qk = _validate_rope_args(n_heads, rope_dim, head_dim, rope_theta, rope_layout)
    if kind == "poisson":
        return poisson_rotary_biases(
            n_heads,
            rope_dim,
            d_qk,
            rope_theta=rope_theta,
            rope_layout=rope_layout,
            device=device,
            dtype=dtype,
        )
    if kind not in ("cauchy", "offsets", "ladder"):
        raise ValueError(
            f"unknown structured bias kind {kind!r}; expected 'poisson', 'cauchy', 'offsets', or 'ladder'"
        )
    if kind in ("offsets", "ladder") and local_amp <= 0:
        raise ValueError(f"local_amp must be > 0, got {local_amp}")

    target_device = _resolve_device(device)
    if target_device.type == "meta":
        return (
            torch.empty((n_heads, rope_dim), device="meta", dtype=dtype),
            torch.empty((rope_dim,), device="meta", dtype=dtype),
        )

    n_planes = rope_dim // 2
    theta = rope_theta ** (-torch.arange(n_planes, dtype=torch.float64) / n_planes)

    if kind == "cauchy":
        ln_rho = math.log(rope_theta) / n_planes
        amp = math.sqrt(2.0 * math.sqrt(d_qk) * ln_rho)
        tau = rope_theta ** (torch.arange(n_heads, dtype=torch.float64) / n_heads)
        u = tau[:, None] * theta[None, :]
        mag = amp * torch.exp((-1.0 / math.pi) * u)
        q_bias = _pack_planes(mag * u.cos(), -mag * u.sin(), rope_layout).to(device=target_device, dtype=dtype)
        k_first = torch.full((n_planes,), amp, dtype=torch.float64)
        k_bias = _pack_planes(k_first, torch.zeros_like(k_first), rope_layout).to(device=target_device, dtype=dtype)
        return q_bias, k_bias

    amp = math.sqrt(local_amp)
    k_first = torch.full((n_planes,), amp, dtype=torch.float64)
    k_bias = _pack_planes(k_first, torch.zeros_like(k_first), rope_layout).to(device=target_device, dtype=dtype)

    q_cos = torch.zeros((n_heads, n_planes), dtype=torch.float64)
    q_sin = torch.zeros((n_heads, n_planes), dtype=torch.float64)
    default_heads = n_heads if kind == "ladder" else max(1, n_heads // 4)
    active_heads = min(local_heads if local_heads > 0 else default_heads, n_heads)
    for j in range(active_heads):
        if kind == "offsets":
            angle = theta * (j + 1)
            q_cos[j] = amp * angle.cos()
            q_sin[j] = -amp * angle.sin()
        else:
            q_cos[j, (j * n_planes // active_heads) : n_planes] = amp
    q_bias = _pack_planes(q_cos, q_sin, rope_layout).to(device=target_device, dtype=dtype)
    return q_bias, k_bias


def wo_variance_scales(
    n_heads: int,
    rope_dim: int,
    head_dim: int | None = None,
    *,
    max_seq_len: int = 4096,
    rope_theta: float = 10000.0,
    q_bias: torch.Tensor | None = None,
    k_bias: torch.Tensor | None = None,
    rope_layout: RopeLayout = "split_half",
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Compute per-head output-projection rescaling factors `gamma_h in (0, 1]` (Algorithm 1, lines 3 & 6-8).

    Evaluates each head's step-zero effective token count `N_h = 1 / sum_{Delta=0}^{t_mid - 1} p_h(Delta)^2`
    at mid-context `t_mid = floor(T / 2) + 1` and matches concentrated heads to the sequence-averaged
    variance of uniform causal attention (`N_u = T / sum_{t=1}^T (1 / t)`):

        gamma_h = min(1, sqrt(N_h / N_u))
    """
    d_qk = _validate_rope_args(n_heads, rope_dim, head_dim, rope_theta, rope_layout)
    if max_seq_len < 1:
        raise ValueError(f"max_seq_len must be >= 1, got {max_seq_len}")
    if (q_bias is None) != (k_bias is None):
        raise ValueError("pass both q_bias and k_bias, or neither (to use default Poisson biases)")

    if q_bias is None:
        target_device = _resolve_device(device)
        if target_device.type == "meta":
            return torch.empty((n_heads,), device="meta", dtype=dtype)
        q_cpu, k_cpu = poisson_rotary_biases(
            n_heads,
            rope_dim,
            d_qk,
            rope_theta=rope_theta,
            rope_layout=rope_layout,
            device="cpu",
            dtype=torch.float64,
        )
    else:
        assert k_bias is not None
        if isinstance(q_bias, DTensor):
            q_bias = q_bias.full_tensor()
        if isinstance(k_bias, DTensor):
            k_bias = k_bias.full_tensor()
        if tuple(q_bias.shape) != (n_heads, rope_dim):
            raise ValueError(f"q_bias must have shape {(n_heads, rope_dim)}, got {tuple(q_bias.shape)}")
        if tuple(k_bias.shape) != (rope_dim,):
            raise ValueError(f"k_bias must have shape {(rope_dim,)}, got {tuple(k_bias.shape)}")
        target_device = q_bias.device if device is None else _resolve_device(device)
        if target_device.type == "meta" or q_bias.device.type == "meta" or k_bias.device.type == "meta":
            return torch.empty((n_heads,), device="meta", dtype=dtype)
        q_cpu = q_bias.detach().to(device="cpu", dtype=torch.float64)
        k_cpu = k_bias.detach().to(device="cpu", dtype=torch.float64)

    if max_seq_len == 1:
        return torch.ones(n_heads, device=target_device, dtype=dtype)

    # Evaluate on CPU in IEEE float64/float32 without CUDA TF32 drift, matching Algorithm 1 across all backends.
    t = max_seq_len
    mid = t // 2  # 0-indexed position mid corresponds to 1-indexed t_mid = floor(T / 2) + 1 visible keys
    inv = 1.0 / (rope_theta ** (torch.arange(0, rope_dim, 2, dtype=torch.float64) / rope_dim))
    freqs = torch.outer(torch.arange(mid + 1, dtype=torch.float64), inv)
    cos, sin = freqs.cos(), freqs.sin()

    def _rotate_f64(vec: torch.Tensor, c: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        if rope_layout == "split_half":
            v1, v2 = vec.chunk(2, dim=-1)
            return torch.cat([v1 * c - v2 * s, v1 * s + v2 * c], dim=-1)
        v1, v2 = vec[..., 0::2], vec[..., 1::2]
        return torch.stack([v1 * c - v2 * s, v1 * s + v2 * c], dim=-1).flatten(-2)

    qr = _rotate_f64(q_cpu, cos[mid : mid + 1], sin[mid : mid + 1])  # [H, d_rope]
    kr = _rotate_f64(k_cpu.unsqueeze(0).expand(mid + 1, rope_dim), cos[: mid + 1], sin[: mid + 1])  # [mid + 1, d_rope]
    scores = (qr @ kr.T) / math.sqrt(d_qk)
    chi_h = scores.softmax(dim=-1).pow(2).sum(dim=-1).sqrt()
    harmonic = torch.reciprocal(torch.arange(1, t + 1, dtype=torch.float64)).sum().item()
    chi_unif = math.sqrt(harmonic / t)
    gamma = (chi_unif / chi_h).clamp_max(1.0)
    return gamma.to(device=target_device, dtype=dtype)


@torch.no_grad()
def rescale_wo_heads_(
    wo_weight: torch.Tensor,
    scales: torch.Tensor,
    *,
    v_head_dim: int | None = None,
    head_axis: int = 1,
) -> torch.Tensor:
    """Multiply each head's slice of an output projection matrix `W_o` in-place by `gamma_h`.

    Supports plain `torch.Tensor` weights as well as FSDP2 (`Shard(0)`), Tensor-Parallel (`Shard(1)`),
    and 2D FSDP2+TP `(Shard(0), Shard(1))` `DTensor` weights.

    Args:
        wo_weight: Output projection weight tensor (or `DTensor`). Standard `nn.Linear(H * d_v, d_model)`
            stores shape `[d_model, H * d_v]` (`head_axis=1`), where columns `h * d_v : (h + 1) * d_v`
            belong to head `h`. Pass `head_axis=0` for transposed `[H * d_v, d_model]` layouts.
        scales: 1D tensor of shape `[H]` containing per-head factors `gamma_h`.
        v_head_dim: Per-head value dimension `d_v`. Inferred from `wo_weight.shape[head_axis] // H` when omitted.
        head_axis: Axis of `wo_weight` concatenating the `H` head outputs (`1` for `nn.Linear`, `0` for Conv1D/transposed).

    Returns:
        `wo_weight` (rescaled in-place).
    """
    if isinstance(scales, DTensor):
        scales = scales.full_tensor()
    if scales.ndim != 1 or scales.numel() < 1:
        raise ValueError(f"scales must be a non-empty 1D tensor, got shape {tuple(scales.shape)}")
    if head_axis not in (0, 1) or wo_weight.ndim != 2:
        raise ValueError(
            f"wo_weight must be 2D and head_axis in (0, 1), got ndim={wo_weight.ndim}, head_axis={head_axis}"
        )

    n_heads = scales.numel()
    concat_dim = wo_weight.shape[head_axis]
    if v_head_dim is None:
        if concat_dim % n_heads != 0:
            raise ValueError(f"wo_weight.shape[{head_axis}]={concat_dim} is not divisible by n_heads={n_heads}")
        v_head_dim = concat_dim // n_heads
    elif n_heads * v_head_dim != concat_dim:
        raise ValueError(
            f"n_heads * v_head_dim ({n_heads * v_head_dim}) != wo_weight.shape[{head_axis}] ({concat_dim})"
        )

    local_w = wo_weight.to_local() if isinstance(wo_weight, DTensor) else wo_weight
    if local_w.device.type == "meta":
        return wo_weight

    col_scales = scales.to(device=local_w.device, dtype=torch.float32).repeat_interleave(v_head_dim)
    scale_2d = col_scales.reshape(1, -1) if head_axis == 1 else col_scales.reshape(-1, 1)
    if isinstance(wo_weight, DTensor) and local_w.shape[head_axis] != concat_dim:
        mesh = wo_weight.device_mesh
        target_placements = [
            p if (isinstance(p, Shard) and p.dim == head_axis) else Replicate()
            for p in wo_weight.placements
        ]
        scale_2d = (
            DTensor.from_local(scale_2d, mesh, [Replicate()] * mesh.ndim, run_check=False)
            .redistribute(mesh, target_placements)
            .to_local()
        )

    if local_w.dtype == torch.float32:
        local_w.mul_(scale_2d)
    else:
        local_w.copy_((local_w.float() * scale_2d).to(local_w.dtype))
    return wo_weight


def apply_poisson_init(
    wo_weight: torch.Tensor,
    n_heads: int,
    rope_dim: int,
    head_dim: int | None = None,
    *,
    max_seq_len: int = 4096,
    rope_theta: float = 10000.0,
    rope_layout: RopeLayout = "split_half",
    v_head_dim: int | None = None,
    head_axis: int = 1,
    bias_dtype: torch.dtype = torch.float32,
    tp_rank: int = 0,
    tp_size: int = 1,
) -> tuple[nn.Parameter, nn.Parameter, torch.Tensor]:
    """One-call Algorithm 1 helper for an existing rotary attention layer.

    Call **after** `wo_weight` has received its final standard initialization (e.g. after `post_init()`).
    Creates trainable `(q_pos_bias, k_pos_bias)` `nn.Parameter`s initialized to the multi-scale
    half-plane Poisson kernel and rescales `wo_weight` in-place by `gamma_h`.
    Train the returned bias parameters at `1x` learning rate with `weight_decay = 0.0`.

    For non-`DTensor` tensor-parallel frameworks (e.g. Megatron-LM `RowParallelLinear`), pass global
    `n_heads` alongside `tp_rank` and `tp_size`: this computes the global `n_heads` lookback ladder
    and returns/rescales the local `n_heads // tp_size` head slice `[lo:hi]`.
    """
    lo, hi = _validate_tp_args(n_heads, tp_rank, tp_size)
    local_w = wo_weight.to_local() if isinstance(wo_weight, DTensor) else wo_weight
    q_full, k_bias = poisson_rotary_biases(
        n_heads,
        rope_dim,
        head_dim,
        rope_theta=rope_theta,
        rope_layout=rope_layout,
        device=local_w.device,
        dtype=bias_dtype,
    )
    gamma_full = wo_variance_scales(
        n_heads,
        rope_dim,
        head_dim,
        max_seq_len=max_seq_len,
        rope_theta=rope_theta,
        q_bias=q_full,
        k_bias=k_bias,
        rope_layout=rope_layout,
        device=local_w.device,
        dtype=torch.float32,
    )
    q_local = q_full[lo:hi].contiguous() if tp_size > 1 else q_full
    gamma_local = gamma_full[lo:hi].contiguous() if tp_size > 1 else gamma_full
    rescale_wo_heads_(wo_weight, gamma_local, v_head_dim=v_head_dim, head_axis=head_axis)

    q_param = nn.Parameter(q_local)
    k_param = nn.Parameter(k_bias)
    q_param._no_weight_decay = True  # type: ignore[attr-defined]
    k_param._no_weight_decay = True  # type: ignore[attr-defined]
    return q_param, k_param, gamma_local


class PoissonRotaryBias(nn.Module):
    """Drop-in `nn.Module` adding pre-rotation Poisson biases before RoPE in MHA, GQA, or MLA.

    Example::

        self.poisson_bias = PoissonRotaryBias(n_heads=16, rope_dim=32, head_dim=96)
        # After final weight initialization of self.wo:
        self.poisson_bias.rescale_wo_(self.wo.weight, max_seq_len=4096)

        # Inside forward(), immediately before applying RoPE:
        q_rope, k_rope = self.poisson_bias(q_rope, k_rope)
        q_rope = apply_rope(q_rope, cos[:T], sin[:T]).to(compute_dtype)
        k_rope = apply_rope(k_rope, cos[:T], sin[:T]).to(compute_dtype)
    """

    def __init__(
        self,
        n_heads: int,
        rope_dim: int,
        head_dim: int | None = None,
        *,
        rope_theta: float = 10000.0,
        rope_layout: RopeLayout = "split_half",
        head_first: bool = False,
        tp_rank: int = 0,
        tp_size: int = 1,
    ) -> None:
        super().__init__()
        lo, hi = _validate_tp_args(n_heads, tp_rank, tp_size)
        self.n_heads = n_heads
        self.local_heads = hi - lo
        self.tp_rank = tp_rank
        self.tp_size = tp_size
        self.rope_dim = rope_dim
        self.head_dim = rope_dim if head_dim is None else head_dim
        self.rope_theta = rope_theta
        self.rope_layout: RopeLayout = rope_layout
        self.head_first = head_first

        q_init, k_init = poisson_rotary_biases(
            n_heads,
            rope_dim,
            self.head_dim,
            rope_theta=rope_theta,
            rope_layout=rope_layout,
        )
        q_slice = q_init[lo:hi].contiguous() if tp_size > 1 else q_init
        self.q_pos_bias = nn.Parameter(q_slice)
        self.k_pos_bias = nn.Parameter(k_init)
        self.q_pos_bias._no_weight_decay = True  # type: ignore[attr-defined]
        self.k_pos_bias._no_weight_decay = True  # type: ignore[attr-defined]

    @torch.no_grad()
    def reset_parameters(self) -> None:
        lo, hi = _validate_tp_args(self.n_heads, self.tp_rank, self.tp_size)
        local_q = self.q_pos_bias.to_local() if isinstance(self.q_pos_bias, DTensor) else self.q_pos_bias
        q_init, k_init = poisson_rotary_biases(
            self.n_heads,
            self.rope_dim,
            self.head_dim,
            rope_theta=self.rope_theta,
            rope_layout=self.rope_layout,
            device=local_q.device,
            dtype=local_q.dtype,
        )
        q_slice = q_init[lo:hi].contiguous() if self.tp_size > 1 else q_init
        _copy_into_param_(self.q_pos_bias, q_slice)
        _copy_into_param_(self.k_pos_bias, k_init)

    def wo_scales(self, max_seq_len: int = 4096) -> torch.Tensor:
        lo, hi = _validate_tp_args(self.n_heads, self.tp_rank, self.tp_size)
        local_q = self.q_pos_bias.to_local() if isinstance(self.q_pos_bias, DTensor) else self.q_pos_bias
        if self.tp_size == 1:
            return wo_variance_scales(
                self.n_heads,
                self.rope_dim,
                self.head_dim,
                max_seq_len=max_seq_len,
                rope_theta=self.rope_theta,
                q_bias=self.q_pos_bias.detach(),
                k_bias=self.k_pos_bias.detach(),
                rope_layout=self.rope_layout,
                device=local_q.device,
            )
        gamma_full = wo_variance_scales(
            self.n_heads,
            self.rope_dim,
            self.head_dim,
            max_seq_len=max_seq_len,
            rope_theta=self.rope_theta,
            rope_layout=self.rope_layout,
            device=local_q.device,
        )
        return gamma_full[lo:hi].contiguous()

    def rescale_wo_(self, wo_weight: torch.Tensor, max_seq_len: int = 4096, **kwargs) -> torch.Tensor:
        return rescale_wo_heads_(wo_weight, self.wo_scales(max_seq_len=max_seq_len), **kwargs)

    def forward(self, q_rope: torch.Tensor, k_rope: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Add `q_pos_bias` and `k_pos_bias` in float32 prior to position rotation.

        Supports:
          - `q_rope` of shape `[B, T, H_local, d_rope]` or packed 3D `[N_tok, H_local, d_rope]` (`head_first=False`)
          - `q_rope` of shape `[B, H_local, T, d_rope]` (`head_first=True`, HuggingFace / SDPA layout)
          - `k_rope` of shape `[B, T, d_rope]` / `[N_tok, d_rope]` (shared MLA key),
            `[B, T, G, d_rope]`, or `[B, G, T, d_rope]` (MHA / GQA).
        """
        head_axis = -3 if self.head_first else -2
        min_q_ndim = 3 if not self.head_first else 3
        if q_rope.ndim < min_q_ndim or q_rope.shape[head_axis] != self.local_heads or q_rope.shape[-1] != self.rope_dim:
            alt_axis = -2 if self.head_first else -3
            hint = (
                f" (got shape {tuple(q_rope.shape)}; pass head_first={not self.head_first}?)"
                if (q_rope.ndim >= 3 and q_rope.shape[alt_axis] == self.local_heads)
                else f" (got shape {tuple(q_rope.shape)})"
            )
            raise ValueError(
                f"q_rope must have {self.local_heads} heads at axis {head_axis} and rope_dim={self.rope_dim} at axis -1{hint}"
            )
        if k_rope.ndim < 2 or k_rope.shape[-1] != self.rope_dim:
            raise ValueError(f"k_rope must have rope_dim={self.rope_dim} at axis -1, got shape {tuple(k_rope.shape)}")

        qb = self.q_pos_bias.full_tensor() if isinstance(self.q_pos_bias, DTensor) else self.q_pos_bias
        kb = self.k_pos_bias.full_tensor() if isinstance(self.k_pos_bias, DTensor) else self.k_pos_bias
        qb_f = qb.float()
        qb_view = qb_f.reshape(self.local_heads, 1, self.rope_dim) if self.head_first else qb_f.reshape(self.local_heads, self.rope_dim)
        return q_rope.float() + qb_view, k_rope.float() + kb.float()
