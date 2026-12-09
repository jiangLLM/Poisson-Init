from __future__ import annotations

from pathlib import Path

import pytest

from poisson_init.config import (
    METHOD_ALIASES,
    METHODS,
    PRESETS,
    TABLE1_METHODS,
    TABLE2_METHODS,
    TABLE4_METHODS,
    TrainConfig,
    build_train_config,
    parse_train_config,
)
from poisson_init.model import param_counts

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_table1_paper_configs_and_exact_5b_parameter_counts():
    assert TABLE1_METHODS == ("base", "shortconv", "llal", "poschannel", "poisson")

    expected_totals = {
        "base": 4_890_125_056,
        "shortconv": 4_890_168_832,
        "llal": 4_890_125_056,
        "poschannel": 4_890_125_056,
        "poisson": 4_890_142_464,
    }
    for method in TABLE1_METHODS:
        cfg_file = REPO_ROOT / "configs" / "table1" / f"{method}.json"
        assert cfg_file.exists(), f"missing {cfg_file}"
        from_json = parse_train_config(["--config", str(cfg_file)])
        from_flag = parse_train_config(["--method", method])
        from_json.validate(world=8)
        from_flag.validate(world=8)

        assert from_json == from_flag
        assert from_json.global_batch == 64
        assert from_json.micro_batch == 8
        assert from_json.seq_len == 4096
        assert from_json.stop_step == 20_000
        assert from_json.total_steps == 90_000
        assert from_json.warmup_steps == 2_000
        assert from_json.eps == 1e-8
        assert from_json.effective_expert_eps == 1e-8

        counts = param_counts(from_json.model_config)
        assert counts["total"] == expected_totals[method]

    p = build_train_config("poisson")
    assert p.pos_bias is True
    assert p.pos_bias_init == "poisson"
    assert p.wo_isometric is True
    assert p.local_zero_out is False
    assert p.scale_expert_eps is False
    assert p.pos_bias_lr_mult == 1.0


def test_table2_and_table4_ablation_configs_and_aliases():
    for m in (*TABLE2_METHODS, *TABLE4_METHODS):
        assert m in METHODS
        cfg = build_train_config(m)
        cfg.validate(world=8)

    for alias, target in METHOD_ALIASES.items():
        assert parse_train_config(["--method", alias]).method == target

    # Validate all 7 JSON files in configs/ablations/
    ablation_files = sorted((REPO_ROOT / "configs" / "ablations").glob("*.json"))
    assert len(ablation_files) == 7
    for path in ablation_files:
        c = parse_train_config(["--config", str(path)])
        c.validate(world=8)

    ls = parse_train_config(["--config", str(REPO_ROOT / "configs/ablations/table2_local_shallow.json")])
    assert not ls.pos_bias and ls.pos_bias_blocks == 20 and ls.local_zero_out and ls.stop_step == 6000
    assert param_counts(ls.model_config)["total"] == 4_890_135_936

    loc = parse_train_config(["--config", str(REPO_ROOT / "configs/ablations/table2_local.json")])
    assert loc.pos_bias and loc.pos_bias_init == "offsets" and loc.local_zero_out and loc.stop_step == 6000

    fl = parse_train_config(["--config", str(REPO_ROOT / "configs/ablations/table2_frequency_ladder.json")])
    assert fl.pos_bias and fl.pos_bias_init == "ladder" and fl.model_config.local_heads == 16 and fl.local_zero_out

    c = parse_train_config(["--config", str(REPO_ROOT / "configs/ablations/table2_cauchy.json")])
    assert c.pos_bias and c.pos_bias_init == "cauchy" and c.wo_isometric and c.pos_bias_lr_mult == 1.0

    ps = parse_train_config(["--config", str(REPO_ROOT / "configs/ablations/table4_poisson_scaled_eps.json")])
    assert ps.wo_isometric and ps.scale_expert_eps
    assert ps.effective_expert_eps == pytest.approx(1e-8 * 2.5 / (8 * 512) ** 0.5)

    psz = parse_train_config(["--config", str(REPO_ROOT / "configs/ablations/table4_poisson_scaled_eps_zero_wo.json")])
    assert psz.local_zero_out and not psz.wo_isometric and psz.scale_expert_eps

    pz = parse_train_config(["--config", str(REPO_ROOT / "configs/ablations/table4_poisson_zero_wo.json")])
    assert pz.local_zero_out and not pz.wo_isometric and not pz.scale_expert_eps and pz.stop_step == 6000


@pytest.mark.parametrize("preset", ["5b", "mid", "smoke", "tiny"])
@pytest.mark.parametrize("method", sorted(METHODS))
def test_all_methods_validate_across_all_presets_without_manual_seq_len(preset, method):
    world = 8 if preset == "5b" else 1
    cfg = parse_train_config(
        [
            "--method",
            method,
            "--model",
            preset,
            "--global-batch",
            str(8 * world),
            "--micro-batch",
            "8",
        ]
    )
    cfg.validate(world=world)
    assert cfg.seq_len == min(4096, PRESETS[preset].max_seq_len)


def test_config_and_method_precedence_and_positive_bounds():
    # Overriding --method on top of a different method's --config JSON must cleanly switch method presets
    switched = parse_train_config(
        ["--config", str(REPO_ROOT / "configs/table1/poisson.json"), "--method", "base"]
    )
    switched.validate(world=8)
    assert switched.method == "base" and not switched.pos_bias and not switched.wo_isometric

    switched_zero = parse_train_config(
        ["--config", str(REPO_ROOT / "configs/table1/poisson.json"), "--method", "poisson-zero-wo"]
    )
    switched_zero.validate(world=8)
    assert switched_zero.local_zero_out and not switched_zero.wo_isometric

    cfg = parse_train_config(
        [
            "--config",
            str(REPO_ROOT / "configs/table1/shortconv.json"),
            "--model",
            "tiny",
            "--global-batch",
            "4",
            "--micro-batch",
            "2",
            "--stop-step",
            "5",
        ]
    )
    cfg.validate(world=1)
    assert cfg.model == "tiny" and cfg.seq_len == 128 and cfg.ffn_conv_blocks == 2 and cfg.stop_step == 5

    # Explicit invalid overrides must raise clean ValueErrors
    for bad_kwargs, pattern in (
        ({"model": "tiny", "seq_len": 4096, "global_batch": 4, "micro_batch": 2}, "seq_len"),
        ({"micro_batch": 0}, "micro_batch"),
        ({"global_batch": 0}, "global_batch"),
        ({"eval_every": 0}, "eval_every"),
        ({"keep_ckpts": 0}, "keep_ckpts"),
        ({"model": "tiny", "seq_len": 32, "global_batch": 4, "micro_batch": 2, "ffn_conv_blocks": 10}, "ffn_conv_blocks"),
        ({"pos_bias": True, "pos_bias_init": "poisson", "wo_isometric": True, "local_zero_out": True}, "local_zero_out"),
    ):
        with pytest.raises(ValueError, match=pattern):
            TrainConfig(**bad_kwargs).validate(world=1)

    # LR and LLAL schedules
    s = build_train_config("llal")
    assert s.lr_at(0) == pytest.approx(6e-4 / 2000)
    assert s.lr_at(1999) == pytest.approx(6e-4)
    assert s.lr_at(90_000) == pytest.approx(6e-5)
    assert s.llal_at(0) == pytest.approx(0.1) and s.llal_at(2000) == pytest.approx(0.05) and s.llal_at(4000) == 0.0
