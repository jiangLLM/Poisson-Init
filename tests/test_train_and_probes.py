from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from poisson_init.analyze import analyze
from poisson_init.config import TABLE1_METHODS, parse_train_config
from poisson_init.head_profile import head_profile
from poisson_init.probe import probe
from poisson_init.report import layer_table, summarize
from poisson_init.train import run, update_expert_bias

REPO_ROOT = Path(__file__).resolve().parent.parent

TINY_ARGS = [
    "--model",
    "tiny",
    "--seq-len",
    "32",
    "--global-batch",
    "4",
    "--micro-batch",
    "2",
    "--total-steps",
    "20",
    "--warmup-steps",
    "2",
    "--log-every",
    "1",
    "--stats-every",
    "2",
    "--eval-every",
    "2",
    "--mask-every",
    "4",
    "--mask-steps",
    "",
    "--ckpt-every",
    "2",
    "--eval-tokens",
    "256",
    "--mask-tokens",
    "256",
]


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")


def _train_losses(run_dir: Path) -> dict[int, float]:
    out = {}
    for line in (run_dir / "metrics.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["kind"] == "train":
            out[r["step"]] = r["loss"]
    return out


def test_update_expert_bias_direction():
    class DummyBlock:
        def __init__(self):
            self.ffn = type("F", (), {"expert_bias": torch.zeros(3)})()

    model = type("M", (), {"moe_blocks": [DummyBlock()]})()
    update_expert_bias(model, torch.tensor([[1.0, 5.0, 3.0]]), 0.01)
    assert model.moe_blocks[0].ffn.expert_bias.tolist() == pytest.approx([0.01, -0.01, 0.0])


@pytest.mark.parametrize("method", TABLE1_METHODS)
def test_end_to_end_train_resume_analyze_probe_head_profile_and_report(tmp_path, data_dir, method):
    common = [
        *TINY_ARGS,
        "--method",
        method,
        "--llal-steps",
        "4",
        "--data-dir",
        str(data_dir),
        "--snapshot-steps",
        "4",
    ]
    run(parse_train_config([*common, "--out-dir", str(tmp_path / "resumed"), "--stop-step", "2"]))
    run(parse_train_config([*common, "--out-dir", str(tmp_path / "resumed"), "--stop-step", "4"]))
    run(parse_train_config([*common, "--out-dir", str(tmp_path / "direct"), "--stop-step", "4"]))

    run_a = tmp_path / "resumed" / f"{method}-s0"
    run_b = tmp_path / "direct" / f"{method}-s0"
    losses_a, losses_b = _train_losses(run_a), _train_losses(run_b)
    assert sorted(losses_b) == [1, 2, 3, 4]
    assert losses_a == losses_b

    snap = run_b / "weights" / "step_0000004.pt"
    assert snap.exists()

    # Offline tools also work when seq_len=None (auto-resolving to model max_seq_len)
    ana = analyze(snap, "tiny", data_dir, seq_len=None, micro_batch=2, mask_tokens=256, device=torch.device("cpu"))
    assert ana["step"] == 4 and "active_routed_layers" in ana["mask"]

    dense_data = shutil.copytree(data_dir, tmp_path / f"dense_{method}")
    val_bin = dense_data / json.loads((dense_data / "meta.json").read_text())["val"][0]
    (np.fromfile(val_bin, dtype=np.uint16) % 32).tofile(val_bin)

    pr = probe(
        snap,
        "tiny",
        dense_data,
        seq_len=32,
        micro_batch=2,
        mask_tokens=128,
        grad_tokens=64,
        attn_tokens=64,
        ablation_tokens=128,
        device=torch.device("cpu"),
        context_tokens=2048,
        routing_tokens=2048,
        removal_tokens=128,
        split=2,
    )
    assert "active_attn_layers" in pr["ablation"]
    assert 0 <= pr["ablation"]["active_attn_layers"] <= 3
    assert len(pr["token_explained"]) == 5
    assert len(pr["routing_determinism"]["real"]) == 3

    hp = head_profile(snap, "tiny", dense_data, seq_len=32, n_seqs=2, device=torch.device("cpu"))
    assert len(hp["blocks"]) == 4
    assert 0.0 <= hp["mean_entropy"] <= 1.0001
    assert -1.0001 <= hp["scale_r"] <= 1.0001
    if method == "poisson":
        assert all("bias_peak" in b for b in hp["blocks"])

    rep = summarize(run_b)
    assert rep["method"] == method and rep["train_step"] == 4 and rep["val_loss"] is not None
    assert rep["attn_stalled_pct"] is not None and rep["routed_stalled_pct"] is not None
    assert f"{method}-s0" in layer_table(rep)


def test_mirror_priority_log_rewind_and_scaled_expert_eps(tmp_path, data_dir):
    mirror_dir = tmp_path / "mirror"
    common = [
        *TINY_ARGS,
        "--method",
        "poisson-scaled-eps",
        "--data-dir",
        str(data_dir),
        "--out-dir",
        str(tmp_path / "runs"),
        "--ckpt-mirror",
        str(mirror_dir),
        "--ckpt-mirror-every",
        "4",
        "--keep-ckpts",
        "1",
    ]
    run(parse_train_config([*common, "--stop-step", "4"]))
    run_dir = tmp_path / "runs" / "poisson-scaled-eps-s0"
    info = json.loads((run_dir / "config.json").read_text())
    assert info["effective_expert_eps"] == pytest.approx(1e-8 * 2.5 / (4 * 16) ** 0.5)
    # keep_ckpts=1 keeps only step_0000004 locally and mirrors step_0000004
    assert sorted(p.name for p in (run_dir / "ckpt").iterdir()) == ["step_0000004"]
    assert sorted(p.name for p in (mirror_dir / "poisson-scaled-eps-s0").iterdir()) == ["step_0000004"]

    # Place an older local checkpoint (step 2) while mirror holds newer step 4: latest() must pick step 4!
    fake_old = run_dir / "ckpt" / "step_0000002"
    shutil.copytree(run_dir / "ckpt" / "step_0000004", fake_old)
    shutil.rmtree(run_dir / "ckpt" / "step_0000004")
    run(parse_train_config([*common, "--stop-step", "6"]))
    resumed_info = json.loads((run_dir / "config.json").read_text())
    assert resumed_info["resumed_from"].endswith("step_0000004")
    assert sorted(_train_losses(run_dir)) == [1, 2, 3, 4, 5, 6]


def test_resume_rejects_mismatched_optimizer_settings(tmp_path, data_dir):
    common = [*TINY_ARGS, "--method", "poisson", "--data-dir", str(data_dir), "--out-dir", str(tmp_path)]
    run(parse_train_config([*common, "--stop-step", "2"]))
    with pytest.raises(ValueError, match="lr_mult"):
        run(parse_train_config([*common, "--stop-step", "4", "--pos-bias-lr-mult", "10.0"]))


def test_shell_launcher_cli_seed_precedence_and_preflight_validation(tmp_path, data_dir):
    env = {
        **os.environ,
        "PYTHON": sys.executable,
        "DATA_DIR": str(data_dir),
        "OUT_DIR": str(tmp_path / "runs"),
        "MODEL": "tiny",
        "NO_TORCHRUN": "1",
        "NPROC": "1",
    }
    # 1. Invalid method typo must fail before creating any garbage directory
    bad = subprocess.run(
        ["bash", str(REPO_ROOT / "scripts/run_method.sh"), "poission"],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
    )
    assert bad.returncode != 0
    assert not (tmp_path / "runs" / "poission-s0").exists()

    # 2. Passing `--seed 1` via CLI in run_table1.sh must resolve run_id to `poisson-s1` (not `poisson-s0`)
    ok = subprocess.run(
        [
            "bash",
            str(REPO_ROOT / "scripts/run_table1.sh"),
            "poisson",
            "--",
            "--seed",
            "1",
            "--seq-len",
            "32",
            "--global-batch",
            "4",
            "--micro-batch",
            "2",
            "--total-steps",
            "10",
            "--stop-step",
            "2",
            "--warmup-steps",
            "1",
            "--stats-every",
            "2",
            "--eval-every",
            "2",
            "--mask-every",
            "2",
            "--mask-steps",
            "",
            "--eval-tokens",
            "128",
            "--mask-tokens",
            "128",
            "--ckpt-every",
            "2",
            "--snapshot-steps",
            "",
        ],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    assert ok.returncode == 0, ok.stdout + "\n" + ok.stderr
    assert (tmp_path / "runs" / "poisson-s1" / "config.json").is_file()
    assert not (tmp_path / "runs" / "poisson-s0").exists()
    saved_cfg = json.loads((tmp_path / "runs" / "poisson-s1" / "config.json").read_text())["config"]
    assert saved_cfg["seed"] == 1 and saved_cfg["run_id"] == "poisson-s1"


@pytest.mark.skipif(
    shutil.which("torchrun") is None and not Path(sys.executable).with_name("torchrun").exists(),
    reason="torchrun not found",
)
def test_fsdp2_two_ranks_bf16_poisson_resume(tmp_path, data_dir):
    torchrun = str(Path(sys.executable).with_name("torchrun"))
    if not Path(torchrun).exists():
        torchrun = shutil.which("torchrun") or "torchrun"

    repo_src = str(REPO_ROOT / "src")
    env = {**os.environ, "OMP_NUM_THREADS": "1", "PYTHONPATH": repo_src}
    common = [
        *TINY_ARGS,
        "--method",
        "poisson",
        "--param-dtype",
        "bf16",
        "--moe-impl",
        "loop",
        "--snapshot-steps",
        "2",
        "--data-dir",
        str(data_dir),
    ]

    def launch(out_dir: Path, stop: int) -> None:
        cmd = [
            torchrun,
            "--standalone",
            "--nproc_per_node",
            "2",
            "-m",
            "poisson_init.train",
            *common,
            "--out-dir",
            str(out_dir),
            "--stop-step",
            str(stop),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=300)
        assert res.returncode == 0, res.stderr[-3000:]

    launch(tmp_path / "a", 2)
    launch(tmp_path / "a", 4)
    launch(tmp_path / "b", 4)
    assert _train_losses(tmp_path / "a" / "poisson-s0") == _train_losses(tmp_path / "b" / "poisson-s0")
