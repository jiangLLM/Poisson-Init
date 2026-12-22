"""Tests for Mithril Spot HuggingFace sync, 90k configs, legacy DCP resume, Mithril signal, and downstream."""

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
from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict

from poisson_init.config import parse_train_config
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
    acquire_remote_lock,
    bootstrap_data_from_hf,
    bootstrap_run_from_hf,
    main as hf_sync_main,
    release_remote_lock,
    resolve_source_prefix,
    upload_data_to_hf,
    verify_remote_completion,
)
from poisson_init.model import Transformer
from poisson_init.prepare_data import EOT, synthetic
from poisson_init.train import (
    PREEMPTED_EXIT_CODE,
    _align_optim_param_groups_for_dcp,
    _remap_state_bias_keys,
    _restore_optim_param_group_defaults,
    build_optimizer,
    check_group_settings,
    run,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class FakeHFHub:
    """Branch-aware local-directory mock of HuggingFace Hub API for offline testing."""

    def __init__(self, root: Path):
        self.root = root
        self.squashed_branches: list[tuple[str, str]] = []

    def branch_dir(self, repo_id: str, repo_type: str, revision: str = "main") -> Path:
        rev = revision or "main"
        return self.root / repo_type / repo_id.replace("/", "__") / rev

    def create_repo(self, repo_id: str, repo_type: str = "dataset", private: bool = True, exist_ok: bool = True):
        self.branch_dir(repo_id, repo_type, "main").mkdir(parents=True, exist_ok=exist_ok)

    def create_branch(
        self,
        repo_id: str,
        *,
        branch: str,
        revision: str | None = None,
        repo_type: str = "dataset",
        exist_ok: bool = False,
    ):
        bdir = self.branch_dir(repo_id, repo_type, branch)
        if bdir.exists() and not exist_ok:
            raise FileExistsError(branch)
        bdir.mkdir(parents=True, exist_ok=True)

    def super_squash_history(
        self,
        repo_id: str,
        *,
        branch: str | None = None,
        commit_message: str | None = None,
        repo_type: str = "dataset",
    ):
        self.squashed_branches.append((repo_id, branch or "main"))

    def list_repo_files(self, repo_id: str, repo_type: str = "dataset", revision: str = "main") -> list[str]:
        d = self.branch_dir(repo_id, repo_type, revision)
        if not d.exists():
            return []
        return sorted(str(p.relative_to(d)) for p in d.rglob("*") if p.is_file())

    def upload_file(
        self,
        *,
        repo_id: str,
        repo_type: str,
        path_or_fileobj,
        path_in_repo: str,
        commit_message: str = "",
        revision: str = "main",
    ):
        d = self.branch_dir(repo_id, repo_type, revision)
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
        revision: str = "main",
    ):
        d = self.branch_dir(repo_id, repo_type, revision) / path_in_repo.strip("/")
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

    def create_commit(
        self,
        *,
        repo_id: str,
        repo_type: str,
        operations: list,
        commit_message: str = "",
        revision: str = "main",
    ):
        from huggingface_hub import CommitOperationAdd, CommitOperationDelete

        d = self.branch_dir(repo_id, repo_type, revision)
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

    def snapshot_download(
        self,
        *,
        repo_id: str,
        repo_type: str,
        allow_patterns: list[str],
        local_dir: str,
        token=None,
        revision: str = "main",
    ):
        import fnmatch

        d = self.branch_dir(repo_id, repo_type, revision)
        out = Path(local_dir)
        for rel in self.list_repo_files(repo_id, repo_type, revision=revision):
            if any(fnmatch.fnmatch(rel, pat) for pat in allow_patterns):
                dest = out / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(d / rel, dest)
        return str(out)

    def hf_hub_download(
        self,
        *,
        repo_id: str,
        filename: str,
        repo_type: str,
        local_dir: str,
        token=None,
        revision: str = "main",
    ):
        d = self.branch_dir(repo_id, repo_type, revision)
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
        assert cfg.hf_sync_every == 2_500
        assert cfg.verify_20k_loss_tol == pytest.approx(0.0)
        assert cfg.skip_resume_checks is True
        assert cfg.moe_impl == "grouped" and cfg.param_dtype == "bf16"
        assert cfg.expect_25b_perm is True


def test_bootstrap_stdout_is_pure_json_and_branch_squash_and_needs_finalize(tmp_path, fake_hf, capsys):
    src_repo = "user/starve-ckpt"
    sync_repo = "user/starve-ckpt-90k"
    legacy_dir = LEGACY_20K_RUN_DIRS["poisson"]

    fake_20k = tmp_path / "seed_20k"
    fake_20k.mkdir()
    (fake_20k / "state.pt").write_bytes(b"ckpt-20k-bytes")
    (fake_20k / "DONE").write_text("20000")
    fake_hf.upload_folder(
        repo_id=src_repo,
        repo_type="dataset",
        revision="main",
        folder_path=str(fake_20k),
        path_in_repo=f"{legacy_dir}/ckpt/step_0020000",
    )

    # #1: CLI `bootstrap` stdout MUST be pure single-line JSON even during first 59GB download!
    json_out = tmp_path / "boot.json"
    hf_sync_main(
        [
            "bootstrap",
            "--method",
            "poisson",
            "--out-dir",
            str(tmp_path / "runs"),
            "--stop-step",
            "90000",
            "--hf-source-repo",
            src_repo,
            "--hf-sync-repo",
            sync_repo,
            "--json-out",
            str(json_out),
        ]
    )
    captured = capsys.readouterr()
    parsed_stdout = json.loads(captured.out)
    assert parsed_stdout["status"] == "bootstrapped_from_source" and parsed_stdout["step"] == 20_000
    assert json.loads(json_out.read_text()) == parsed_stdout
    assert "[HF-Sync] Downloaded" in captured.err

    # #13 & #15: Rolling checkpoints push to `sync-poisson-s0` branch, prune older steps, and squash LFS history!
    run_dir = tmp_path / "runs" / "poisson-s0"
    syncer = HFSyncer(sync_repo, "poisson-s0", prefix="resume90k", branch="auto", repo_type="dataset")
    (run_dir / "metrics.jsonl").write_text('{"kind":"eval","step":25000,"loss":2.65}\n')
    (run_dir / "config.json").write_text('{"step":25000}')
    for s in (25_000, 90_000):
        cdir = run_dir / "ckpt" / f"step_{s:07d}"
        cdir.mkdir(parents=True)
        (cdir / "state.pt").write_bytes(f"ckpt-{s}".encode())
        (cdir / "DONE").write_text(str(s))
        syncer.sync_checkpoint(cdir, run_dir, s, blocking=False, prune_older=True)
    syncer.wait()

    assert (sync_repo, "sync-poisson-s0") in fake_hf.squashed_branches
    branch_files = set(fake_hf.list_repo_files(sync_repo, "dataset", revision="sync-poisson-s0"))
    assert "resume90k/poisson-s0/ckpt/step_0025000/DONE" not in branch_files
    assert "resume90k/poisson-s0/ckpt/step_0090000/DONE" in branch_files

    # #6 & #12: At step 90,000 WITHOUT exported `weights/step_0090000.pt`, verify_remote is False and
    # bootstrap on a fresh node returns `needs_finalize` (NOT `completed`)!
    v_missing = verify_remote_completion(hf_sync_repo=sync_repo, run_id="poisson-s0", step=90_000)
    assert v_missing["verified"] is False and v_missing["has_ckpt_done"] is True and v_missing["has_weights"] is False

    node2_run = tmp_path / "node2" / "poisson-s0"
    boot_finalize = bootstrap_run_from_hf(
        run_dir=node2_run,
        method="poisson",
        run_id="poisson-s0",
        stop_step=90_000,
        hf_sync_repo=sync_repo,
        hf_source_repo=src_repo,
    )
    assert boot_finalize["status"] == "needs_finalize"
    assert (node2_run / "ckpt" / "step_0090000" / "DONE").is_file()

    # Once `weights/step_0090000.pt` is uploaded, both `verify_remote` and `bootstrap` report completed!
    w_pt = run_dir / "weights" / "step_0090000.pt"
    w_pt.parent.mkdir(parents=True, exist_ok=True)
    w_pt.write_bytes(b"bf16-weights")
    syncer.sync_file(w_pt, "weights/step_0090000.pt", "final weights", blocking=True)

    v_ok = verify_remote_completion(hf_sync_repo=sync_repo, run_id="poisson-s0", step=90_000)
    assert v_ok["verified"] is True

    node3_run = tmp_path / "node3" / "poisson-s0"
    boot_done = bootstrap_run_from_hf(
        run_dir=node3_run,
        method="poisson",
        run_id="poisson-s0",
        stop_step=90_000,
        hf_sync_repo=sync_repo,
        hf_source_repo=src_repo,
    )
    assert boot_done["status"] == "completed"
    assert (node3_run / "weights" / "step_0090000.pt").read_bytes() == b"bf16-weights"


def test_remote_lease_lock_collision_and_release(fake_hf, monkeypatch):
    import socket

    repo = "user/sync-locks"
    monkeypatch.setattr(socket, "gethostname", lambda: "mithril-node-0")
    r0 = acquire_remote_lock(hf_sync_repo=repo, run_id="poisson-s0")
    assert r0["acquired"] is True

    # Another host attempting to claim the same run_id within TTL must be blocked (#14)!
    monkeypatch.setattr(socket, "gethostname", lambda: "mithril-node-3")
    r1 = acquire_remote_lock(hf_sync_repo=repo, run_id="poisson-s0")
    assert r1["acquired"] is False and r1["holder"] == "mithril-node-0"

    # Releasing allows takeover cleanly.
    release_remote_lock(hf_sync_repo=repo, run_id="poisson-s0")
    r2 = acquire_remote_lock(hf_sync_repo=repo, run_id="poisson-s0")
    assert r2["acquired"] is True and r2["holder"] == "mithril-node-3"


def test_dcp_load_handles_missing_scalar_param_group_keys_and_legacy_rope_bias(tmp_path):
    """#2: Real `dcp.save` -> `dcp.load` test when checkpoint lacks `lr_mult` & `decoupled_weight_decay`
    and uses legacy `_rope_bias` parameter FQNs."""
    cfg = parse_train_config(["--model", "tiny", "--method", "poisson"])
    m1 = Transformer(cfg.model_config)
    m1.init_weights(0)
    opt1 = build_optimizer(m1, cfg)
    x = torch.randint(0, 100, (2, 16))
    loss, _ = m1(x, x)
    loss.backward()
    opt1.step()

    msd1, osd1 = get_state_dict(m1, opt1)
    # Simulate legacy checkpoint: `_rope_bias` names + stripped `lr_mult` & `decoupled_weight_decay`!
    msd_legacy, osd_legacy = _remap_state_bias_keys(msd1, osd1, "_pos_bias", "_rope_bias")
    for g in osd_legacy["param_groups"]:
        g.pop("lr_mult", None)
        g.pop("decoupled_weight_decay", None)
    ckpt_dir = tmp_path / "legacy_dcp"
    dcp.save({"model": msd_legacy, "optim": osd_legacy}, checkpoint_id=str(ckpt_dir))

    # Load into fresh model + fresh PyTorch 2.8 optimizer (which has `lr_mult` and `decoupled_weight_decay`)!
    m2 = Transformer(cfg.model_config)
    m2.init_weights(1)
    opt2 = build_optimizer(m2, cfg)
    msd2, osd2 = get_state_dict(m2, opt2)
    meta_keys = set(dcp.FileSystemReader(str(ckpt_dir)).read_metadata().state_dict_metadata.keys())
    msd2, osd2 = _remap_state_bias_keys(msd2, osd2, "_pos_bias", "_rope_bias")
    saved_defaults = _align_optim_param_groups_for_dcp(osd2, meta_keys)
    state = {"model": msd2, "optim": osd2}
    dcp.load(state, checkpoint_id=str(ckpt_dir))
    _restore_optim_param_group_defaults(state["optim"], saved_defaults)
    state["model"], state["optim"] = _remap_state_bias_keys(state["model"], state["optim"], "_rope_bias", "_pos_bias")
    set_state_dict(m2, opt2, model_state_dict=state["model"], optim_state_dict=state["optim"])

    check_group_settings(opt2, build_optimizer(m2, cfg))
    assert torch.allclose(m1.layers[0].attn.q_pos_bias, m2.layers[0].attn.q_pos_bias)
    # Must still reject actual intentional lr_mult != 1.0 mismatch!
    cfg_bad = parse_train_config(["--model", "tiny", "--method", "poisson", "--pos-bias-lr-mult", "5.0"])
    with pytest.raises(ValueError, match="lr_mult"):
        check_group_settings(opt2, build_optimizer(m2, cfg_bad))


def test_mithril_signal_file_triggers_clean_preemption_save(tmp_path):
    """#4: Writing `STATUS_PREEMPTING` to `MITHRIL_SIGNAL_FILE` saves checkpoint and exits with code 75."""
    data_dir = tmp_path / "data"
    synthetic(data_dir, train_tokens=2048, val_tokens=512, seed=0)
    sig_file = tmp_path / "MITHRIL_SIGNAL.yml"
    sig_file.write_text("status: STATUS_PREEMPTING\nend_time: 1799999999\n")

    cfg = parse_train_config(
        [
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
            "--stop-step",
            "4",
            "--warmup-steps",
            "1",
            "--checkpoint-on-signal",
            "--mithril-signal-file",
            str(sig_file),
            "--data-dir",
            str(data_dir),
            "--out-dir",
            str(tmp_path / "runs"),
        ]
    )
    res = run(cfg)
    assert res["preempted"] is True and res["exit_code"] == PREEMPTED_EXIT_CODE
    assert (tmp_path / "runs" / "poisson-s0" / "preemption.json").is_file()
    assert (tmp_path / "runs" / "poisson-s0" / "ckpt" / "step_0000000" / "DONE").is_file()


def test_expect_25b_perm_rejects_wrong_shard_size(tmp_path):
    """#7: `expect_25b_perm` guards against altered `n_rows` permutation on non-25B token directories."""
    data_dir = tmp_path / "tiny_data"
    synthetic(data_dir, train_tokens=2048, val_tokens=512, seed=0)
    cfg = parse_train_config(
        [
            "--model",
            "tiny",
            "--method",
            "base",
            "--seq-len",
            "32",
            "--global-batch",
            "4",
            "--micro-batch",
            "2",
            "--stop-step",
            "2",
            "--expect-25b-perm",
            "--data-dir",
            str(data_dir),
            "--out-dir",
            str(tmp_path / "runs"),
        ]
    )
    with pytest.raises(ValueError, match="expect_25b_perm"):
        run(cfg)


def test_hf_data_shard_cache_roundtrip(tmp_path, fake_hf):
    src_data = tmp_path / "data_src"
    synthetic(src_data, train_tokens=4096, val_tokens=1024, seed=0)
    upload_data_to_hf(data_dir=src_data, hf_repo="user/starve-ckpt-90k", hf_data_prefix=" shards_test ")

    dst_data = tmp_path / "data_dst"
    ok = bootstrap_data_from_hf(
        data_dir=dst_data,
        hf_repo="user/starve-ckpt-90k",
        hf_data_prefix="shards_test",
        min_train_tokens=4000,
        max_train_tokens=5000,
    )
    assert ok is True
    assert (dst_data / "train_00000.bin").read_bytes() == (src_data / "train_00000.bin").read_bytes()

    # Also test root-level pre-tokenized shard repository (`hf_data_prefix=""`, no READY sentinel).
    fake_hf.upload_folder(
        repo_id="user/starve-data",
        repo_type="dataset",
        revision="main",
        folder_path=str(src_data),
        path_in_repo="",
    )
    dst_root = tmp_path / "data_dst_root"
    ok_root = bootstrap_data_from_hf(
        data_dir=dst_root,
        hf_repo="user/starve-data",
        hf_data_prefix="",
        min_train_tokens=4000,
        max_train_tokens=5000,
    )
    assert ok_root is True
    assert (dst_root / "train_00000.bin").read_bytes() == (src_data / "train_00000.bin").read_bytes()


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


def test_mithril_worker_and_service_installer_shell_syntax():
    for rel in (
        "scripts/mithril_worker.sh",
        "scripts/install_mithril_service.sh",
        "scripts/together_slurm_submit.sh",
    ):
        script = REPO_ROOT / rel
        chk = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
        assert chk.returncode == 0, f"{rel}: {chk.stderr}"
        hlp = subprocess.run(["bash", str(script), "--help"], capture_output=True, text=True)
        assert hlp.returncode == 0
    sbatch_chk = subprocess.run(
        ["bash", "-n", str(REPO_ROOT / "scripts/together_job_90k.sbatch")],
        capture_output=True,
        text=True,
    )
    assert sbatch_chk.returncode == 0, sbatch_chk.stderr
