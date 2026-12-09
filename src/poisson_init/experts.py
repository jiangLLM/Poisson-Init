"""SwiGLU execution over token rows sorted by expert for fine-grained MoE layers.

Weights are stacked per expert in `nn.Linear` layout: `w1, w3 [experts, ffn, d]` and `w2 [experts, d, ffn]`.
- `grouped`: three `torch._grouped_mm` calls with zero-padding to `ALIGN`-row multiples and a static upper-bound buffer.
- `grouped_exact`: exact padded buffer size fallback when a backend rejects trailing unused rows.
- `loop`: per-expert reference implementation (used automatically on CPU when `moe_impl="auto"`).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

ALIGN = 16


def expert_swiglu(
    xs: torch.Tensor,
    counts: torch.Tensor,
    w1: torch.Tensor,
    w3: torch.Tensor,
    w2: torch.Tensor,
    impl: str,
) -> torch.Tensor:
    """`xs` `[rows, d]` sorted by expert, `counts` `[experts]` rows per expert. Returns `[rows, d]`."""
    if impl == "grouped":
        return _grouped(xs, counts, w1, w3, w2, static=True)
    if impl == "grouped_exact":
        return _grouped(xs, counts, w1, w3, w2, static=False)
    if impl == "loop":
        return _loop(xs, counts, w1, w3, w2)
    raise ValueError(f"unknown expert implementation {impl!r}")


def _loop(xs: torch.Tensor, counts: torch.Tensor, w1: torch.Tensor, w3: torch.Tensor, w2: torch.Tensor) -> torch.Tensor:
    outs = []
    start = 0
    for e, n in enumerate(counts.tolist()):
        if n:
            x = xs[start : start + n]
            outs.append((F.silu(x @ w1[e].t()) * (x @ w3[e].t())) @ w2[e].t())
            start += n
    if not outs:
        return xs.new_zeros(0, w2.shape[1])
    return torch.cat(outs)


def _grouped(
    xs: torch.Tensor,
    counts: torch.Tensor,
    w1: torch.Tensor,
    w3: torch.Tensor,
    w2: torch.Tensor,
    static: bool = True,
) -> torch.Tensor:
    rows = xs.shape[0]
    experts = torch.arange(counts.numel(), device=xs.device)
    padded = torch.clamp_min((counts + ALIGN - 1) // ALIGN * ALIGN, ALIGN)
    ends = torch.cumsum(padded, 0)
    expert_of_row = torch.repeat_interleave(experts, counts, output_size=rows)
    rank_in_group = torch.arange(rows, device=xs.device) - (torch.cumsum(counts, 0) - counts)[expert_of_row]
    dest = (ends - padded)[expert_of_row] + rank_in_group
    size = rows + counts.numel() * ALIGN if static else int(ends[-1])
    xp = xs.new_zeros(size, xs.shape[1]).index_copy(0, dest, xs)
    offs = ends.to(torch.int32)
    h = F.silu(torch._grouped_mm(xp, w1.transpose(-2, -1), offs=offs)) * torch._grouped_mm(
        xp, w3.transpose(-2, -1), offs=offs
    )
    return torch._grouped_mm(h, w2.transpose(-2, -1), offs=offs).index_select(0, dest)


def check_impl(
    impl: str,
    device: torch.device,
    dtype: torch.dtype,
    shape: tuple[int, int, int] = (8, 64, 32),
) -> str | None:
    """Validate `impl` forward and backward against `loop` on uneven expert counts (every 7th expert empty).

    Returns `None` if accurate within tolerance, otherwise a diagnostic string.
    """
    g = torch.Generator().manual_seed(0)
    n_exp, d, f = shape
    counts = torch.randint(0, 64, (n_exp,), generator=g)
    counts[::7] = 0
    xs = torch.randn(int(counts.sum()), d, generator=g)
    ws = [
        torch.randn(n_exp, f, d, generator=g) * (d**-0.5),
        torch.randn(n_exp, f, d, generator=g) * (d**-0.5),
        torch.randn(n_exp, d, f, generator=g) * (f**-0.5),
    ]
    results = []
    for name in (impl, "loop"):
        leaves = [t.to(device, dtype).requires_grad_() for t in (xs, *ws)]
        try:
            out = expert_swiglu(leaves[0], counts.to(device), *leaves[1:], name)
            grads = torch.autograd.grad(out.float().square().sum(), leaves)
        except Exception as exc:  # noqa: BLE001 - any kernel failure marks this backend unavailable
            return f"{name} failed: {type(exc).__name__}: {exc}"
        results.append([out, *grads])
    for name, a, b in zip(("out", "dx", "dw1", "dw3", "dw2"), *results):
        err = ((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-12)).item()
        if not err < 2e-2:
            return f"{impl} and loop differ in {name}: relative error {err:.3g}"
    return None


def resolve_impl(
    requested: str,
    device: torch.device,
    dtype: torch.dtype,
    shape: tuple[int, int, int] = (8, 64, 32),
) -> tuple[str, str]:
    """Select an expert kernel for `(device, dtype)`.

    - `"loop"`: always selects the reference loop.
    - `"grouped"`: requires `grouped` or `grouped_exact` to pass `check_impl`, raising `RuntimeError` otherwise.
    - `"auto"`: uses `grouped` / `grouped_exact` whenever available (e.g. CUDA H100s) and falls back cleanly
      to `loop` on devices without `torch._grouped_mm` support (such as CPU).
    """
    if requested == "loop":
        return "loop", "requested"
    if requested not in ("auto", "grouped"):
        raise ValueError(f"unknown requested expert implementation {requested!r}")
    problems = []
    for impl in ("grouped", "grouped_exact"):
        problem = check_impl(impl, device, dtype, shape)
        if problem is None:
            return impl, "self-check passed" + (f" after {problems[0]}" if problems else "")
        problems.append(problem)
    if requested == "auto":
        return "loop", f"auto fallback on {device.type} ({dtype})"
    raise RuntimeError(f"grouped experts unusable: {'; '.join(problems)}; pass --moe-impl loop to run without them")
