"""Standalone numerical verification of Algorithm 1 (Poisson-kernel discretization and W_o variance matching).

    python -m poisson_init.math_check
    python -m poisson_init.math_check --n-heads 32 --rope-dim 64 --head-dim 128 --max-seq-len 8192

Validates on the 5B RoPE configuration (`H = 16`, `P = 16`, `d_qk = 96`, `theta_base = 10000`, `T = 4096`)
or any custom rotary attention geometry:
  1. Discretization accuracy of the `P`-plane log-frequency Riemann sum against the continuous half-plane
     Poisson kernel `kappa_h(Delta) ~ tau_h / (tau_h^2 + Delta^2)`.
  2. Median lookback calibration `tau_h = theta_base^(h / H)` enabled by the critical factor `alpha = 2`.
  3. Step-zero pooled-value variance matching via `gamma_h = min(1, sqrt(N_h / N_u))` at `t_mid = floor(T/2) + 1`.
"""

from __future__ import annotations

import argparse
import math

import torch

from .kernel import apply_rope, poisson_rotary_biases, rope_tables, wo_variance_scales


def verify_poisson_init(
    n_heads: int = 16,
    rope_dim: int = 32,
    head_dim: int | None = 96,
    rope_theta: float = 10000.0,
    max_seq_len: int = 4096,
) -> dict[str, object]:
    d_qk = rope_dim if head_dim is None else head_dim
    n_planes = rope_dim // 2
    rho = rope_theta ** (1.0 / n_planes)
    q_bias, k_bias = poisson_rotary_biases(
        n_heads=n_heads,
        rope_dim=rope_dim,
        head_dim=d_qk,
        rope_theta=rope_theta,
        dtype=torch.float64,
    )
    gamma = wo_variance_scales(
        n_heads=n_heads,
        rope_dim=rope_dim,
        head_dim=d_qk,
        max_seq_len=max_seq_len,
        rope_theta=rope_theta,
        dtype=torch.float64,
    )

    cos, sin = rope_tables(rope_dim, max_seq_len, rope_theta)
    qr = apply_rope(
        q_bias.float().view(1, 1, n_heads, rope_dim),
        cos[max_seq_len - 1 : max_seq_len],
        sin[max_seq_len - 1 : max_seq_len],
    ).double()
    kr = apply_rope(
        k_bias.float().view(1, 1, 1, rope_dim).expand(1, max_seq_len, 1, rope_dim),
        cos,
        sin,
    ).double()
    scores = ((qr.view(n_heads, rope_dim) @ kr.view(max_seq_len, rope_dim).T) / math.sqrt(d_qk)).flip(-1)
    probs = scores.softmax(dim=-1)

    d = torch.arange(max_seq_len, dtype=torch.float64)
    mid = max_seq_len // 2
    n_unif = max_seq_len / torch.reciprocal(torch.arange(1, max_seq_len + 1, dtype=torch.float64)).sum().item()

    rows = []
    for h in range(n_heads):
        tau = rope_theta ** (h / n_heads)
        exact = 1.0 / (tau * tau + d * d)
        exact = exact / exact.sum()
        tv = 0.5 * float((probs[h] - exact).abs().sum().item())
        median_d = int((probs[h].cumsum(0) >= 0.5).nonzero()[0].item())

        scores_mid = scores[h, : mid + 1]
        p_mid = scores_mid.softmax(dim=-1)
        n_eff = float(1.0 / p_mid.pow(2).sum().item())
        unscaled_var_ratio = n_unif / n_eff
        rescaled_var_ratio = (float(gamma[h].item()) ** 2) * unscaled_var_ratio
        rows.append(
            {
                "head": h,
                "tau": tau,
                "median": median_d,
                "tv": tv,
                "n_eff": n_eff,
                "gamma": float(gamma[h].item()),
                "unscaled_var_ratio": unscaled_var_ratio,
                "rescaled_var_ratio": rescaled_var_ratio,
            }
        )
    return {
        "n_heads": n_heads,
        "n_planes": n_planes,
        "head_dim": d_qk,
        "rope_theta": rope_theta,
        "max_seq_len": max_seq_len,
        "rho": rho,
        "a_sq": 2.0 * math.sqrt(d_qk) * math.log(rho),
        "n_unif": n_unif,
        "heads": rows,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--n-heads", type=int, default=16, help="Number of query attention heads H (default: 16)")
    parser.add_argument("--rope-dim", type=int, default=32, help="Rotary dimension d_rope = 2*P (default: 32)")
    parser.add_argument(
        "--head-dim",
        type=int,
        default=None,
        help="Full query-key dot-product dimension d_qk (default: 96 when rope_dim=32 & n_heads=16, else rope_dim)",
    )
    parser.add_argument("--rope-theta", type=float, default=10000.0, help="RoPE base period theta_base (default: 10000)")
    parser.add_argument("--max-seq-len", type=int, default=4096, help="Context length T (default: 4096)")
    args = parser.parse_args(argv)

    head_dim = args.head_dim
    if head_dim is None:
        head_dim = 96 if (args.n_heads == 16 and args.rope_dim == 32) else args.rope_dim

    res = verify_poisson_init(
        n_heads=args.n_heads,
        rope_dim=args.rope_dim,
        head_dim=head_dim,
        rope_theta=args.rope_theta,
        max_seq_len=args.max_seq_len,
    )
    print(
        f"Poisson Init verification (H={res['n_heads']}, P={res['n_planes']}, d_qk={res['head_dim']}, "
        f"theta_base={res['rope_theta']:g}, T={res['max_seq_len']}): "
        f"rho={res['rho']:.4f}, a^2={res['a_sq']:.3f}, N_u={res['n_unif']:.1f}"
    )
    print(
        f"{'head':>4} {'tau_h':>8} {'emp_med':>8} {'TV_err':>8} {'N_h(mid)':>9} "
        f"{'gamma_h':>8} {'var_raw':>9} {'var_scaled':>11}"
    )
    for r in res["heads"]:  # type: ignore[union-attr]
        assert isinstance(r, dict)
        print(
            f"{r['head']:>4d} {r['tau']:>8.2f} {r['median']:>8d} {r['tv']:>8.4f} {r['n_eff']:>9.2f} "
            f"{r['gamma']:>8.4f} {r['unscaled_var_ratio']:>8.2f}x {r['rescaled_var_ratio']:>10.3f}x"
        )


if __name__ == "__main__":
    main()
