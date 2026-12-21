"""Tests for Mithril Spot HuggingFace sync, 90k configs, legacy `_rope_bias` DCP resume, and downstream scoring."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest
import torch
import torch.distributed.checkpoint as dcp

from poisson_init.config import parse_train_config
from poisson_init.data import ValBatches
from poisson_init.downstream import (
    _extract_summary_metrics,
    encode_context_continuation,
    greedy_generate_until,
    score_rolling_sequences,
    score_token_pairs,
)
from poisson_init.evaluate import routed_masked
from poisson_init.hf_sync import (
    HFSyncer,
    LEGACY_20K_RUN_DIRS,
    bootstrap_data_from_hf,
    bootstrap_run_from_hf,
    resolve_source_prefix,
    upload_data_to_hf,
)
from poisson_init.model import Transformer
from poisson_init.prepare_data import EOT, synthetic
from poisson_init.train import _remap_state_bias_keys, build_optimizer, check_group_settings, run

REPO_ROOT = Path(__file__).resolve().parents[1]


class FakeHFHub:
    """In-memory / local-directory mock of HuggingFace Hub API for offline testing."""

    def __init__(self, root: Path):
        self.root = root

    def repo_dir(self, repo_id: str, repo_type: str) -> Path:
        return self.root / repo_type / repo_id.replace("/", "__")

    def create_repo(self, repo_id: str, repo_type: str = "dataset", private: bool = True, exist_ok: bool = True):
        d = self.repo_dir(repo_id, repo_type)
        d.mkdir(parents=True, exist_ok=exist_ok)

    def list_repo_files(self, repo_id: str, repo_type: str = "dataset") -> list[str]:
        d = self.repo_dir(repo_id, repo_type)
        if not d.exists():
            return []
        return sorted(str(p.relative_to(d)) for p in d.rglob("*") if p.is_file())

    def upload_file(self, *, repo_id: str, repo_type: str, path_or_fileobj, path_in_repo: str, commit_message: str):
        d = self.repo_dir(repo_id, repo_type)
        dest = d / path_in_repo.strip("/")
        dest.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(path_or_fileobj, (bytes, bytearray)):
            dest.write_bytes(bytes(path_or_fileobj))
        else:
            shutil.copy2(path_or_fileobj, dest)

    def upload_folder(
        self,
        *,
        repo_id: str,
        repo_type: str,
        folder_path: str,
        path_in_repo: str,
        ignore_patterns: list[str] | None = None,
        commit_message: str = "",
    ):
        d = self.repo_dir(repo_id, repo_type) / path_in_repo.strip("/")
        d.mkdir(parents=True, exist_ok=True)
        ignored = set(ignore_patterns or [])
        src = Path(folder_path)
        for p in src.rglob("*"):
            if p.is_dir():
                continue
            rel = p.relative_to(src)
            if rel.name in ignored or any(part == "_cache" for part in rel.parts) or rel.name.endswith(".tmp"):
                continue
            dest = d / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dest)

    def create_commit(self, *, repo_id: str, repo_type: str, operations: list, commit_message: str = ""):
        from huggingface_hub import CommitOperationAdd, CommitOperationDelete

        d = self.repo_dir(repo_id, repo_type)
        d.mkdir(parents=True, exist_ok=True)
        for op in operations:
            if isinstance(op, CommitOperationDelete):
                target = d / op.path_in_repo.strip("/")
                if op.is_folder:
                    shutil.rmtree(target, ignore_errors=True)
                else:
                    target.unlink(missing_ok=True)
            elif isinstance(op, CommitOperationAdd):
                dest = d / op.path_in_repo.strip("/")
                dest.parent.mkdir(parents=True, exist_ok=True)
                src = op.path_or_fileobj
                if isinstance(src, (bytes, bytearray)):
                    dest.write_bytes(bytes(src))
                elif hasattr(src, "read"):
                    dest.write_bytes(src.read())
                else:
                    shutil.copy2(src, dest)

    def snapshot_download(self, *, repo_id: str, repo_type: str, allow_patterns: list[str], local_dir: str, token=None):
        import fnmatch

        d = self.repo_dir(repo_id, repo_type)
        out = Path(local_dir)
        for rel in self.list_repo_files(repo_id, repo_type):
            if any(fnmatch.fnmatch(rel, pat) for pat in allow_patterns):
                dest = out / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(d / rel, dest)
        return str(out)

    def hf_hub_download(self, *, repo_id: str, filename: str, repo_type: str, local_dir: str, token=None):
        d = self.repo_dir(repo_id, repo_type)
        src = d / filename.strip("/")
        dest = Path(local_dir) / filename.strip("/")
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)
        return str(dest)


@pytest.fixture()
def fake_hf(tmp_path, monkeypatch):
    import huggingface_hub
    import poisson_init.hf_sync as hf_mod

    hub = FakeHFHub(tmp_path / "fake_hf")
    monkeypatch.setattr(hf_mod, "_get_api", lambda token=None: (hub, "fake_tok"))
    monkeypatch.setattr(huggingface_hub, "snapshot_download", hub.snapshot_download)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", hub.hf_hub_download)
    return hub


def test_all_90k_configs_parse_and_validate_8gpu():
    for method in ("poisson", "base", "llal", "poschannel", "shortconv"):
        cfg_path = REPO_ROOT / "configs" / "table1_90k" / f"{method}.json"
        assert cfg_path.is_file()
        cfg = parse_train_config(["--config", str(cfg_path)])
        cfg.validate(8)
        assert cfg.method == method
        assert cfg.total_steps == 90_000 and cfg.stop_step == 90_000
        assert cfg.checkpoint_on_signal is True
        assert cfg.eval_every == 2_500 and cfg.stats_every == 2_500
        assert cfg.hf_sync_every == 5_000


def test_hf_bootstrap_from_legacy_20k_and_rolling_ckpt_pruning(tmp_path, fake_hf):
    repo = "user/starve-ckpt"
    legacy_dir = LEGACY_20K_RUN_DIRS["poisson"]
    # Seed fake 20k checkpoint in the legacy archive folder.
    fake_20k = tmp_path / "seed_20k"
    fake_20k.mkdir()
    (fake_20k / "state.pt").write_bytes(b"ckpt-20k-bytes")
    (fake_20k / "DONE").write_text("20000")
    fake_hf.upload_folder(
        repo_id=repo,
        repo_type="dataset",
        folder_path=str(fake_20k),
        path_in_repo=f"{legacy_dir}/ckpt/step_0020000",
    )

    files = fake_hf.list_repo_files(repo, "dataset")
    assert resolve_source_prefix(files, "poisson", "poisson-s0", seed=0) == legacy_dir

    run_dir = tmp_path / "runs" / "poisson-s0"
    boot1 = bootstrap_run_from_hf(
        run_dir=run_dir,
        method="poisson",
        run_id="poisson-s0",
        seed=0,
        stop_step=90_000,
        hf_sync_repo=repo,
        hf_sync_prefix="resume90k",
        hf_source_repo=repo,
    )
    assert boot1["status"] == "bootstrapped_from_source" and boot1["step"] == 20_000
    assert (run_dir / "ckpt" / "step_0020000" / "DONE").read_text() == "20000"
    assert (run_dir / "ckpt" / "step_0020000" / "state.pt").read_bytes() == b"ckpt-20k-bytes"

    # Simulate Spot node saving & uploading step 25,000, then step 30,000 -> step 25,000 must be pruned on HF,
    # while original legacy 20k archive remains untouched!
    syncer = HFSyncer(repo, "poisson-s0", prefix="resume90k", repo_type="dataset")
    (run_dir / "metrics.jsonl").write_text('{"kind":"eval","step":25000,"loss":2.65}\n')
    (run_dir / "config.json").write_text('{"step":25000}')
    for s in (25_000, 30_000):
        cdir = run_dir / "ckpt" / f"step_{s:07d}"
        cdir.mkdir(parents=True)
        (cdir / "state.pt").write_bytes(f"ckpt-{s}".encode())
        (cdir / "DONE").write_text(str(s))
        syncer.sync_checkpoint(cdir, run_dir, s, blocking=True, prune_older=True)

    remote_files = set(fake_hf.list_repo_files(repo, "dataset"))
    assert f"{legacy_dir}/ckpt/step_0020000/DONE" in remote_files
    assert "resume90k/poisson-s0/ckpt/step_0025000/DONE" not in remote_files
    assert "resume90k/poisson-s0/ckpt/step_0030000/DONE" in remote_files
    assert "resume90k/poisson-s0/metrics.jsonl" in remote_files

    # Simulate Spot eviction & respawn on a brand-new empty node -> must restore step 30,000 + metrics.jsonl!
    fresh_node_run = tmp_path / "node2_runs" / "poisson-s0"
    boot2 = bootstrap_run_from_hf(
        run_dir=fresh_node_run,
        method="poisson",
        run_id="poisson-s0",
        seed=0,
        stop_step=90_000,
        hf_sync_repo=repo,
        hf_sync_prefix="resume90k",
        hf_source_repo=repo,
    )
    assert boot2["status"] == "resumed_from_sync" and boot2["step"] == 30_000
    assert (fresh_node_run / "ckpt" / "step_0030000" / "state.pt").read_bytes() == b"ckpt-30000"
    assert "25000" in (fresh_node_run / "metrics.jsonl").read_text()


def test_hf_data_shard_cache_roundtrip(tmp_path, fake_hf):
    src_data = tmp_path / "data_src"
    synthetic(src_data, train_tokens=4096, val_tokens=1024, seed=0)
    upload_data_to_hf(data_dir=src_data, hf_repo="user/starve-ckpt", hf_data_prefix=" shards_test ")

    dst_data = tmp_path / "data_dst"
    ok = bootstrap_data_from_hf(
        data_dir=dst_data,
        hf_repo="user/starve-ckpt",
        hf_data_prefix="shards_test",
        min_train_tokens=4000,
    )
    assert ok is True
    assert (dst_data / "train_00000.bin").read_bytes() == (src_data / "train_00000.bin").read_bytes()


def test_legacy_rope_bias_key_remap_and_default_lr_mult_compat(tmp_path):
    data_dir = tmp_path / "data"
    synthetic(data_dir, train_tokens=2048, val_tokens=512, seed=0)
    base_args = [
        "--model",
        "tiny",
        "--method",
        "poisson",
        "--seq-len",
        "32",
        "--global-batch",
        "4",
        "--micro-batch",
        "2",
        "--total-steps",
        "10",
        "--warmup-steps",
        "1",
        "--stats-every",
        "2",
        "--eval-every",
        "2",
        "--mask-every",
        "10",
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
        "--data-dir",
        str(data_dir),
        "--out-dir",
        str(tmp_path / "runs"),
    ]
    run(parse_train_config([*base_args, "--stop-step", "2"]))
    state_pt = tmp_path / "runs" / "poisson-s0" / "ckpt" / "step_0000002" / "state.pt"
    saved = torch.load(state_pt, weights_only=True)
    # Rewrite checkpoint keys to legacy `_rope_bias` and strip `lr_mult=1.0` from param_groups!
    saved["model"] = {k.replace("_pos_bias", "_rope_bias"): v for k, v in saved["model"].items()}
    for g in saved["optim"]["param_groups"]:
        if g.get("lr_mult") == 1.0:
            g.pop("lr_mult")
    torch.save(saved, state_pt)

    # Resuming to step 4 must load cleanly without key or lr_mult errors!
    run(parse_train_config([*base_args, "--stop-step", "4"]))
    # Also test `_remap_state_bias_keys` roundtrip directly for DCP structures.
    msd = {"layers.0.attn.q_pos_bias": 1, "embed.weight": 2}
    osd = {
        "state": {"layers.0.attn.q_pos_bias": {"step": 2}},
        "param_groups": [{"params": ["layers.0.attn.q_pos_bias"], "weight_decay": 0.0}],
    }
    r_msd, r_osd = _remap_state_bias_keys(msd, osd, "_pos_bias", "_rope_bias")
    assert "layers.0.attn.q_rope_bias" in r_msd
    assert "layers.0.attn.q_rope_bias" in r_osd["state"]
    assert r_osd["param_groups"][0]["params"] == ["layers.0.attn.q_rope_bias"]
    b_msd, b_osd = _remap_state_bias_keys(r_msd, r_osd, "_rope_bias", "_pos_bias")
    assert b_msd == msd and b_osd == osd


def test_downstream_scoring_and_prefix_lesions():
    cfg = parse_train_config(["--model", "tiny", "--method", "poisson"]).model_config
    model = Transformer(cfg)
    model.init_weights(0)
    model.eval()
    device = torch.device("cpu")

    ctx, cont = encode_context_continuation(lambda s: [ord(c) for c in s], "Hello   ", "world", eot_token=EOT)
    assert ctx == [ord(c) for c in "Hello"]
    assert cont == [ord(c) for c in "   world"]

    pairs = [([10, 11, 12], [13, 14]), ([EOT], [5, 6, 7])]
    res = score_token_pairs(model, pairs, device, batch_size=2)
    assert len(res) == 2 and all(ll < 0.0 and isinstance(g, bool) for ll, g in res)

    with routed_masked(model, [1, 2]):
        masked_res = score_token_pairs(model, pairs, device, batch_size=2)
    assert masked_res[0][0] != pytest.approx(res[0][0])

    rolling = score_rolling_sequences(model, [list(range(1, 50))], device, batch_size=2, max_seq_len=16)
    assert len(rolling) == 1 and rolling[0] < 0.0

    gen = greedy_generate_until(
        model,
        lambda s: [min(99, ord(c)) for c in s],
        lambda ids: "".join(chr(max(32, min(126, i))) for i in ids),
        [("Hi", ["\n"], 4)],
        device,
    )
    assert len(gen) == 1 and isinstance(gen[0], str)

    summary = _extract_summary_metrics({"results": {"hellaswag": {"acc,none": 0.45, "acc_norm,none": 0.56}}})
    assert summary["hellaswag"]["primary_metric_value"] == pytest.approx(0.56)


def test_mithril_worker_shell_syntax_and_help():
    script = REPO_ROOT / "scripts" / "mithril_worker.sh"
    chk = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
    assert chk.returncode == 0, chk.stderr
    hlp = subprocess.run(["bash", str(script), "--help"], capture_output=True, text=True)
    assert hlp.returncode == 0 and "--slot" in hlp.stdout
