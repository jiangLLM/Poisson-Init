from __future__ import annotations

import dataclasses

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from poisson_init import experts as experts_module, model as model_module
from poisson_init.analyze import load_snapshot, parse_snapshot_step
from poisson_init.config import PRESETS, build_train_config
from poisson_init.data import TokenShards
from poisson_init.evaluate import count_active_layers
from poisson_init.experts import resolve_impl
from poisson_init.metrics import module_norms
from poisson_init.model import MoE, Transformer, param_counts, past_conv

TINY = PRESETS["tiny"]


def _model(cfg=TINY, seed: int = 0) -> Transformer:
    m = Transformer(cfg)
    m.init_weights(seed)
    return m


def _moe(seed: int = 0, impl: str = "loop") -> MoE:
    torch.manual_seed(seed)
    moe = MoE(TINY)
    for w in (moe.w1, moe.w3, moe.w2):
        torch.nn.init.normal_(w, std=0.1)
    moe.impl = impl
    return moe


def _reference_moe(moe: MoE, x: torch.Tensor) -> torch.Tensor:
    scores = torch.sigmoid(x @ moe.router.weight.t())
    idx = torch.topk(scores + moe.expert_bias, moe.top_k, dim=-1).indices
    out = moe.shared(x).clone()
    for t in range(x.shape[0]):
        g = scores[t, idx[t]]
        g = g / g.sum() * moe.route_scale
        for gate, e in zip(g, idx[t]):
            h = F.silu(moe.w1[e] @ x[t]) * (moe.w3[e] @ x[t])
            out[t] += gate * (moe.w2[e] @ h)
    return out


def test_moe_reference_bias_steering_and_masking():
    torch.manual_seed(0)
    moe = _moe(impl="loop")
    x = torch.randn(19, TINY.d_model)
    out, routed = moe(x)
    assert routed is not None
    torch.testing.assert_close(out, _reference_moe(moe, x), rtol=1e-4, atol=1e-5)
    assert int(moe.last_counts.sum()) == 19 * TINY.top_k

    with torch.no_grad():
        moe.expert_bias[3] = 100.0
    out_biased, _ = moe(x)
    assert int(moe.last_counts[3]) == 19
    torch.testing.assert_close(out_biased, _reference_moe(moe, x), rtol=1e-4, atol=1e-5)

    moe.mask_routed = True
    masked_out, masked_routed = moe(x)
    assert masked_routed is None
    torch.testing.assert_close(masked_out, moe.shared(x))


def test_resolve_impl_auto_falls_back_on_cpu_and_cuda_fp32(monkeypatch):
    impl, note = resolve_impl("auto", torch.device("cpu"), torch.float32)
    assert impl in ("loop", "grouped", "grouped_exact")
    if impl == "loop":
        assert "auto fallback" in note

    # Simulate single-process CUDA FP32 (where torch._grouped_mm rejects float32):
    # "auto" must fall back to "loop", while explicit "grouped" must raise RuntimeError.
    monkeypatch.setattr(experts_module, "check_impl", lambda *args, **kwargs: "grouped_mm requires bf16")
    impl_cuda, note_cuda = resolve_impl("auto", torch.device("cuda"), torch.float32)
    assert impl_cuda == "loop" and "auto fallback on cuda" in note_cuda
    with pytest.raises(RuntimeError, match="grouped experts unusable"):
        resolve_impl("grouped", torch.device("cuda"), torch.float32)


def test_multi_shard_boundary_reads_and_empty_shard_handling(tmp_path):
    s0, s1, s_empty = tmp_path / "s0.bin", tmp_path / "s1.bin", tmp_path / "empty.bin"
    np.arange(0, 10, dtype=np.uint16).tofile(s0)
    s_empty.write_bytes(b"")
    np.arange(10, 25, dtype=np.uint16).tofile(s1)

    shards = TokenShards([s0, s_empty, s1])
    assert len(shards) == 25
    assert shards.read(7, 8).tolist() == list(range(7, 15))
    with pytest.raises(IndexError):
        shards.read(20, 10)


def test_no_shared_expert_snapshot_roundtrip_and_custom_filename(tmp_path):
    torch.manual_seed(0)
    cfg = dataclasses.replace(TINY, n_shared_experts=0, pos_bias=True, pos_bias_init="poisson", wo_isometric=True)
    m = _model(cfg)
    norms = module_norms(m)
    assert norms["shared"] == [0.0, 0.0, 0.0]

    custom_path = tmp_path / "final.pt"
    torch.save({k: v.to(torch.bfloat16) if v.is_floating_point() else v for k, v in m.state_dict().items()}, custom_path)
    assert parse_snapshot_step(custom_path) == 0
    assert parse_snapshot_step(tmp_path / "step_0020000.pt") == 20_000

    loaded = load_snapshot(custom_path, "tiny", torch.device("cpu"))
    assert loaded.cfg.n_shared_experts == 0 and loaded.cfg.pos_bias is True
    tokens = torch.randint(0, TINY.vocab_size, (1, 8))
    assert loaded(tokens).shape == (1, 8, TINY.vocab_size)


@pytest.mark.parametrize(
    "method",
    ["base", "shortconv", "llal", "poschannel", "poisson", "local-shallow", "local", "frequency-ladder", "cauchy"],
)
def test_causality_and_backbone_seed_invariance_across_methods(method):
    torch.manual_seed(0)
    tcfg = build_train_config(method, model="tiny", seq_len=32, global_batch=4, micro_batch=2)
    mcfg = tcfg.model_config
    base_model = _model(TINY, seed=7).eval()
    model = _model(mcfg, seed=7).eval()

    model_params = dict(model.named_parameters())
    for name, bp in base_model.named_parameters():
        if name.endswith(".attn.wo.weight") and (mcfg.wo_isometric or mcfg.local_zero_out):
            continue
        assert torch.equal(bp, model_params[name]), f"seed drift in {name} under {method}"

    tokens = torch.randint(0, TINY.vocab_size, (2, 16))
    changed = tokens.clone()
    changed[:, 9] = (changed[:, 9] + 1) % TINY.vocab_size
    with torch.no_grad():
        a, b = model(tokens), model(changed)
    torch.testing.assert_close(a[:, :9], b[:, :9])
    assert not torch.allclose(a[:, 9:], b[:, 9:])


def test_shortconv_past_conv_llal_readout_and_activation_checkpointing(monkeypatch):
    torch.manual_seed(0)
    conv_cfg = dataclasses.replace(TINY, ffn_conv_blocks=2, ffn_conv_kernel=3)
    conv = _model(conv_cfg)
    h = torch.randn(1, 6, conv_cfg.d_model)
    w = conv.layers[1].ffn_conv
    expected = sum(w[:, 3 - j] * F.pad(h, (0, 0, j, 0))[:, :6] for j in range(1, 4))
    torch.testing.assert_close(past_conv(h, w), expected)
    assert torch.all(past_conv(h, w)[:, 0] == 0)
    assert param_counts(conv_cfg)["total"] == param_counts(TINY)["total"] + 2 * 3 * conv_cfg.d_model

    tokens = torch.randint(0, TINY.vocab_size, (2, 12))
    with torch.no_grad():
        conv.eval()
        _, aux = conv(tokens, tokens, aux_layer=1)
        x = conv.embed(tokens)
        for blk in conv.layers[:2]:
            x = blk(x, conv.rope_cos[:12], conv.rope_sin[:12])
        ref_aux = F.cross_entropy(conv.head(conv.norm(x)).view(-1, TINY.vocab_size), tokens.view(-1))
    torch.testing.assert_close(aux, ref_aux)

    grads = []
    for ac, chunk in ((False, 10**9), (True, 5)):
        monkeypatch.setattr(model_module, "LOSS_CHUNK", chunk)
        m = _model(build_train_config("poisson", model="tiny").model_config)
        m.activation_checkpointing = ac
        loss, aux_l = m(tokens, tokens, aux_layer=1)
        (loss + 0.1 * aux_l).backward()
        grads.append([p.grad.clone() for p in m.parameters()])
    for g1, g2 in zip(*grads):
        torch.testing.assert_close(g1, g2)


def test_active_layer_threshold_matches_paper_rounding_convention():
    deltas = {"L1": 0.0044, "L2": 0.0046, "L3": 0.0050, "L1-3": 0.25}
    assert count_active_layers(deltas) == 2
