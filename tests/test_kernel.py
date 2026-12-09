from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn

from poisson_init import (
    PoissonRotaryBias,
    apply_poisson_init,
    apply_rope,
    poisson_rotary_biases,
    rescale_wo_heads_,
    rope_tables,
    structured_rotary_biases,
    wo_variance_scales,
)
from poisson_init.math_check import main as math_check_main, verify_poisson_init


def test_5b_poisson_discretization_and_variance_calibration():
    res = verify_poisson_init(n_heads=16, rope_dim=32, head_dim=96, rope_theta=10000.0, max_seq_len=4096)
    heads = res["heads"]
    assert len(heads) == 16
    for h, row in enumerate(heads):
        # Paper Section 3.1 & Appendix D.2: TV <= 0.105 on h=0 (~0.098) and <= 0.045 on all h >= 1.
        assert row["tv"] <= (0.105 if h == 0 else 0.045)
        if row["n_eff"] < res["n_unif"]:
            assert row["gamma"] < 1.0
            assert row["rescaled_var_ratio"] == pytest.approx(1.0, rel=5e-5)
        else:
            assert row["gamma"] == pytest.approx(1.0)
            assert row["rescaled_var_ratio"] <= 1.0001


def test_split_half_and_interleaved_layouts_produce_identical_logits_and_scales():
    H, d_rope, d_qk, T = 8, 16, 48, 256
    cos, sin = rope_tables(d_rope, T, theta=10000.0)
    scores_by_layout = {}
    gammas_by_layout = {}
    for layout in ("split_half", "interleaved"):
        qb, kb = poisson_rotary_biases(H, d_rope, d_qk, rope_layout=layout)
        gammas_by_layout[layout] = wo_variance_scales(
            H, d_rope, d_qk, max_seq_len=T, q_bias=qb, k_bias=kb, rope_layout=layout
        )
        qr = apply_rope(qb.view(1, 1, H, d_rope), cos[T - 1 : T], sin[T - 1 : T], rope_layout=layout)
        kr = apply_rope(kb.view(1, 1, 1, d_rope).expand(1, T, 1, d_rope), cos, sin, rope_layout=layout)
        scores_by_layout[layout] = (qr.view(H, d_rope) @ kr.view(T, d_rope).T) / math.sqrt(d_qk)

    torch.testing.assert_close(scores_by_layout["split_half"], scores_by_layout["interleaved"], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(gammas_by_layout["split_half"], gammas_by_layout["interleaved"], rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("batch_size", [1, 12])  # includes B == 1 and B == T == 12 broadcast-trap cases
def test_apply_rope_supports_3d_mla_and_head_first_layouts(batch_size):
    torch.manual_seed(0)
    T, H, d_rope = 12, 4, 16
    cos, sin = rope_tables(d_rope, T)

    # 3D shared MLA key [B, T, d_rope] must match 4D [B, T, 1, d_rope].squeeze(2)
    k_3d = torch.randn(batch_size, T, d_rope)
    out_3d = apply_rope(k_3d, cos, sin)
    out_4d = apply_rope(k_3d.unsqueeze(2), cos, sin).squeeze(2)
    assert out_3d.shape == (batch_size, T, d_rope)
    torch.testing.assert_close(out_3d, out_4d)

    # 4D head_first [B, H, T, d_rope] must match transposed [B, T, H, d_rope]
    q_bthd = torch.randn(batch_size, T, H, d_rope)
    q_bhtd = q_bthd.transpose(1, 2)
    rot_bthd = apply_rope(q_bthd, cos, sin, head_first=False)
    rot_bhtd = apply_rope(q_bhtd, cos, sin, head_first=True)
    torch.testing.assert_close(rot_bhtd, rot_bthd.transpose(1, 2))

    # 3D per-batch position_ids cos/sin [B, T, d_rope // 2]
    cos_3d = cos.unsqueeze(0).expand(batch_size, T, d_rope // 2)
    sin_3d = sin.unsqueeze(0).expand(batch_size, T, d_rope // 2)
    torch.testing.assert_close(apply_rope(q_bhtd, cos_3d, sin_3d, head_first=True), rot_bhtd)

    # Forgetting head_first=True on [B, H, T, D] raises a clear hint
    with pytest.raises(ValueError, match="head_first=True"):
        apply_rope(q_bhtd, cos, sin, head_first=False)


@pytest.mark.parametrize("kv_heads", [1, 4, 16])
@pytest.mark.parametrize("head_first", [False, True])
def test_poisson_rotary_bias_module_supports_mla_gqa_mha_and_varlen(kv_heads, head_first):
    torch.manual_seed(0)
    B, T, H, d_rope, d_qk, d_v, d_model = 2, 12, 16, 32, 96, 64, 128
    mod = PoissonRotaryBias(H, d_rope, head_dim=d_qk, head_first=head_first)
    assert getattr(mod.q_pos_bias, "_no_weight_decay", False) is True
    assert getattr(mod.k_pos_bias, "_no_weight_decay", False) is True

    wo = nn.Linear(H * d_v, d_model, bias=False)
    orig_wo = wo.weight.detach().clone()
    mod.rescale_wo_(wo.weight, max_seq_len=512, v_head_dim=d_v)
    scales = mod.wo_scales(max_seq_len=512)
    assert scales[0].item() < 0.25 and scales[-1].item() == pytest.approx(1.0)
    torch.testing.assert_close(wo.weight[:, :d_v], orig_wo[:, :d_v] * scales[0])

    if head_first:
        q = torch.randn(B, H, T, d_rope, dtype=torch.bfloat16, requires_grad=True)
        k = (
            torch.randn(B, T, d_rope, dtype=torch.bfloat16, requires_grad=True)
            if kv_heads == 1
            else torch.randn(B, kv_heads, T, d_rope, dtype=torch.bfloat16, requires_grad=True)
        )
    else:
        q = torch.randn(B, T, H, d_rope, dtype=torch.bfloat16, requires_grad=True)
        k = (
            torch.randn(B, T, d_rope, dtype=torch.bfloat16, requires_grad=True)
            if kv_heads == 1
            else torch.randn(B, T, kv_heads, d_rope, dtype=torch.bfloat16, requires_grad=True)
        )

    q_out, k_out = mod(q, k)
    assert q_out.dtype == torch.float32 and k_out.dtype == torch.float32
    assert q_out.shape == q.shape and k_out.shape == k.shape
    (q_out.square().sum() + k_out.square().sum()).backward()
    assert mod.q_pos_bias.grad is not None and mod.q_pos_bias.grad.abs().sum() > 0
    assert mod.k_pos_bias.grad is not None and mod.k_pos_bias.grad.abs().sum() > 0

    # Unpadded 3D varlen FlashAttention [N_tok, H, d_rope] must stay 3D without rank inflation
    if not head_first:
        q_varlen = torch.randn(B * T, H, d_rope, dtype=torch.bfloat16)
        k_varlen = torch.randn(B * T, d_rope, dtype=torch.bfloat16)
        qv_out, kv_out = mod(q_varlen, k_varlen)
        assert qv_out.shape == (B * T, H, d_rope) and kv_out.shape == (B * T, d_rope)

    # Wrong layout raises ValueError even when T == 1 (KV-cache decode step)
    bad_q = torch.randn(B, 1, H, d_rope) if head_first else torch.randn(B, H, 1, d_rope)
    with pytest.raises(ValueError, match="head_first"):
        mod(bad_q, torch.randn(B, 1, d_rope))


def test_apply_poisson_init_transposed_wo_and_tensor_parallel_slicing():
    H, d_rope, d_v, d_model = 8, 16, 24, 64
    w_full = torch.ones(d_model, H * d_v)
    qb_full, kb_full, gamma_full = apply_poisson_init(w_full, n_heads=H, rope_dim=d_rope, max_seq_len=256, v_head_dim=d_v)
    assert getattr(qb_full, "_no_weight_decay", False) and getattr(kb_full, "_no_weight_decay", False)

    # 2-way Tensor Parallel slicing must match global initialization exactly
    tp_qs, tp_ws, tp_gammas = [], [], []
    for tp_rank in range(2):
        w_shard = torch.ones(d_model, (H // 2) * d_v)
        qb_s, kb_s, g_s = apply_poisson_init(
            w_shard, n_heads=H, rope_dim=d_rope, max_seq_len=256, v_head_dim=d_v, tp_rank=tp_rank, tp_size=2
        )
        torch.testing.assert_close(kb_s.data, kb_full.data)
        tp_qs.append(qb_s.data)
        tp_ws.append(w_shard)
        tp_gammas.append(g_s)
    torch.testing.assert_close(torch.cat(tp_qs, dim=0), qb_full.data)
    torch.testing.assert_close(torch.cat(tp_ws, dim=1), w_full)
    torch.testing.assert_close(torch.cat(tp_gammas, dim=0), gamma_full)

    # Transposed W_o [H * d_v, d_model]
    w_transposed = torch.ones(H * d_v, d_model)
    rescale_wo_heads_(w_transposed, gamma_full, v_head_dim=d_v, head_axis=0)
    for h in range(H):
        torch.testing.assert_close(
            w_transposed[h * d_v : (h + 1) * d_v, :], torch.full((d_v, d_model), gamma_full[h].item())
        )

    # reset_parameters restores exact initial biases
    mod = PoissonRotaryBias(H, d_rope, tp_rank=1, tp_size=2)
    expected_q = mod.q_pos_bias.detach().clone()
    with torch.no_grad():
        mod.q_pos_bias.zero_()
    mod.reset_parameters()
    torch.testing.assert_close(mod.q_pos_bias.data, expected_q)


def test_kernel_edge_cases_and_math_check_cli(capsys):
    assert torch.equal(wo_variance_scales(4, 8, max_seq_len=1), torch.ones(4))
    assert poisson_rotary_biases(4, 8, device="meta")[0].device.type == "meta"
    assert wo_variance_scales(4, 8, device="meta").device.type == "meta"
    qb_l, _ = structured_rotary_biases("ladder", n_heads=4, rope_dim=8)
    assert qb_l.shape == (4, 8) and (qb_l[0, :4] > 0).all() and (qb_l[3, :3] == 0).all() and qb_l[3, 3] > 0

    math_check_main(["--n-heads", "4", "--rope-dim", "16", "--head-dim", "32", "--max-seq-len", "128"])
    out = capsys.readouterr().out
    assert "H=4, P=8, d_qk=32" in out

    with pytest.raises(ValueError, match="even"):
        poisson_rotary_biases(4, 7)
    with pytest.raises(ValueError, match="head_dim"):
        poisson_rotary_biases(4, 16, head_dim=8)
    with pytest.raises(ValueError, match="rope_theta"):
        poisson_rotary_biases(4, 16, rope_theta=1.0)
    with pytest.raises(ValueError, match="both q_bias and k_bias"):
        wo_variance_scales(4, 16, q_bias=torch.zeros(4, 16))
