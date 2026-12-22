"""HuggingFace Hub checkpoint bootstrap and Spot/preemption synchronization.

Designed for ephemeral multi-GPU Spot/Bid instances (e.g. Mithril `8 x H100` nodes):
  1. All human-readable progress logs go strictly to `sys.stderr`; CLI JSON output supports `--json-out`.
  2. Per-run isolated sync branches (`branch="auto"` -> `sync-<run_id>`) eliminate multi-node commit conflicts
     and invoke `HfApi.super_squash_history` after rolling checkpoint pruning so Git LFS storage never bloats.
  3. `bootstrap_run_from_hf` restores telemetry and pulls the newest completed checkpoint (`DONE` written last),
     returning `needs_finalize` when `step == stop_step` still lacks exported `weights/step_XXXXXXX.pt`.
  4. `verify_remote_completion` confirms remote `DONE` and `.pt` artifacts exist before local `ckpt/` cleanup,
     and `acquire_remote_lock` / `release_remote_lock` prevent accidental multi-node collisions on the same run.
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import shutil
import socket
import sys
import threading
import time
from pathlib import Path

from .config import resolve_method_name

# Exact verified directory names of the 20,000-step FSDP2 + AdamW checkpoints in the 20k archive dataset repo.
LEGACY_20K_RUN_DIRS: dict[str, str] = {
    "poisson": "poisson-20261202-poisson-woiso-eps1e8-s0-20k",
    "base": "base-b64-diag-s0",
    "llal": "llal-b64-diag-s0",
    "poschannel": "poschan-b64-diag-s0-20k",
    "shortconv": "conv-b64-diag-s0-20k",
    "poisson-scaled-eps": "poisson-20261119-poisson-woiso-s0-20k",
    "poisson-scaled-eps-zero-wo": "poisson-b64-diag-s0",
}


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def resolve_sync_branch(branch: str, run_id: str) -> str:
    b = (branch or "auto").strip()
    if b == "auto":
        return f"sync-{run_id}"
    return b


def _lock_payload(run_id: str, step: int | None = None) -> bytes:
    info = {
        "run_id": run_id,
        "host": socket.gethostname(),
        "pid": os.getpid(),
        "timestamp": time.time(),
    }
    if step is not None:
        info["step"] = step
    return (json.dumps(info, indent=2) + "\n").encode()


def _step_of_name(name: str) -> int:
    parts = name.split("_")
    return int(parts[1]) if len(parts) == 2 and parts[0] == "step" and parts[1].isdigit() else -1


def _local_complete_steps(ckpt_root: Path) -> list[int]:
    if not ckpt_root.is_dir():
        return []
    steps = []
    for p in ckpt_root.iterdir():
        s = _step_of_name(p.name)
        if s >= 0 and (p / "DONE").is_file():
            steps.append(s)
    return sorted(steps)


def _remote_complete_steps(files: list[str], ckpt_prefix: str) -> list[int]:
    """Return sorted step numbers that have `<ckpt_prefix>/step_XXXXXXX/DONE` on HuggingFace."""
    prefix = ckpt_prefix.strip().strip("/") + "/"
    steps = []
    for f in files:
        if not f.startswith(prefix):
            continue
        rest = f[len(prefix) :]
        parts = rest.split("/")
        if len(parts) == 2 and parts[1] == "DONE":
            s = _step_of_name(parts[0])
            if s >= 0:
                steps.append(s)
    return sorted(set(steps))


def _get_api(token: str | None = None):
    from huggingface_hub import HfApi

    tok = token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None
    return HfApi(token=tok), tok


def _list_repo_files_safe(api, repo_id: str, repo_type: str, revision: str = "main") -> list[str]:
    from huggingface_hub.utils import HfHubHTTPError, RepositoryNotFoundError, RevisionNotFoundError

    try:
        return list(api.list_repo_files(repo_id=repo_id, repo_type=repo_type, revision=revision))
    except (RepositoryNotFoundError, RevisionNotFoundError):
        return []
    except HfHubHTTPError as exc:
        if getattr(exc.response, "status_code", None) == 404:
            return []
        raise


def _ensure_repo_and_branch(api, repo_id: str, repo_type: str, branch: str, private: bool = True) -> None:
    api.create_repo(repo_id=repo_id, repo_type=repo_type, private=private, exist_ok=True)
    if branch and branch != "main":
        api.create_branch(repo_id=repo_id, repo_type=repo_type, branch=branch, exist_ok=True)


def _atomic_download_checkpoint(
    repo_id: str,
    repo_type: str,
    remote_ckpt_prefix: str,
    local_ckpt_dir: Path,
    token: str | None,
    revision: str = "main",
) -> Path:
    """Download `<remote_ckpt_prefix>/*` into `local_ckpt_dir` atomically, writing `DONE` last."""
    from huggingface_hub import snapshot_download

    remote_prefix = remote_ckpt_prefix.strip().strip("/")
    step_name = remote_prefix.split("/")[-1]
    local_ckpt_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = local_ckpt_dir.parent / f".download_{step_name}_{os.getpid()}"
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    try:
        snapshot_download(
            repo_id=repo_id,
            repo_type=repo_type,
            revision=revision,
            allow_patterns=[f"{remote_prefix}/*"],
            local_dir=str(staging),
            token=token,
        )
        downloaded = staging / remote_prefix
        done_file = downloaded / "DONE"
        if not done_file.is_file():
            raise RuntimeError(f"Downloaded checkpoint {repo_id}@{revision}:{remote_prefix} is missing DONE marker")
        done_text = done_file.read_text()
        done_file.unlink()
        if local_ckpt_dir.exists():
            shutil.rmtree(local_ckpt_dir)
        os.replace(downloaded, local_ckpt_dir)
        (local_ckpt_dir / "DONE").write_text(done_text)
        _log(f"[HF-Sync] Downloaded {repo_id}@{revision}:{remote_prefix} -> {local_ckpt_dir} in {time.time() - t0:.1f}s")
        return local_ckpt_dir
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def _download_single_file(
    repo_id: str,
    repo_type: str,
    remote_path: str,
    local_dest: Path,
    token: str | None,
    revision: str = "main",
) -> None:
    from huggingface_hub import hf_hub_download

    staging = local_dest.parent / f".hf_dl_{local_dest.name}_{os.getpid()}"
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True, exist_ok=True)
    try:
        fetched = Path(
            hf_hub_download(
                repo_id=repo_id,
                filename=remote_path.strip().strip("/"),
                repo_type=repo_type,
                revision=revision,
                local_dir=str(staging),
                token=token,
            )
        )
        local_dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = local_dest.with_suffix(local_dest.suffix + ".tmp")
        shutil.copy2(fetched, tmp)
        os.replace(tmp, local_dest)
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def resolve_source_prefix(
    files: list[str],
    method: str,
    run_id: str,
    seed: int = 0,
    explicit_prefix: str = "",
) -> str | None:
    """Resolve the run prefix inside `hf_source_repo` holding `ckpt/step_XXXXXXX/DONE`."""
    candidates: list[str] = []
    if explicit_prefix:
        candidates.append(explicit_prefix.strip().strip("/"))
    else:
        candidates.append(run_id)
        canonical = resolve_method_name(method)
        if seed == 0 and canonical in LEGACY_20K_RUN_DIRS:
            candidates.append(LEGACY_20K_RUN_DIRS[canonical])
    for cand in candidates:
        if _remote_complete_steps(files, f"{cand}/ckpt"):
            return cand
    return None


def bootstrap_run_from_hf(
    *,
    run_dir: Path,
    method: str,
    run_id: str,
    seed: int = 0,
    stop_step: int = 90_000,
    hf_sync_repo: str = "",
    hf_sync_prefix: str = "resume90k",
    hf_sync_branch: str = "auto",
    hf_source_repo: str = "",
    hf_source_prefix: str = "",
    hf_repo_type: str = "dataset",
    token: str | None = None,
) -> dict:
    """Ensure `run_dir` holds the newest completed checkpoint and telemetry across local disk,
    `hf_sync_repo` (`revision=sync_branch`), and `hf_source_repo` (`revision="main"`)."""
    api, tok = _get_api(token)
    sync_rev = resolve_sync_branch(hf_sync_branch, run_id)
    ckpt_root = run_dir / "ckpt"
    local_steps = _local_complete_steps(ckpt_root)
    best_local = local_steps[-1] if local_steps else -1

    sync_files: list[str] = []
    remote_sync_prefix = f"{hf_sync_prefix.strip().strip('/')}/{run_id}".strip("/")
    best_sync = -1
    if hf_sync_repo:
        sync_files = _list_repo_files_safe(api, hf_sync_repo, hf_repo_type, revision=sync_rev)
        sync_steps = _remote_complete_steps(sync_files, f"{remote_sync_prefix}/ckpt")
        best_sync = sync_steps[-1] if sync_steps else -1

        sync_file_set = set(sync_files)
        for rel in ("metrics.jsonl", "config.json"):
            rpath = f"{remote_sync_prefix}/{rel}"
            ldest = run_dir / rel
            if rpath in sync_file_set and (not ldest.is_file() or best_sync > best_local):
                _download_single_file(hf_sync_repo, hf_repo_type, rpath, ldest, tok, revision=sync_rev)
        norm_prefix = f"{remote_sync_prefix}/norms/"
        for rf in sync_files:
            if rf.startswith(norm_prefix) and rf.endswith(".npy"):
                ldest = run_dir / "norms" / rf[len(norm_prefix) :]
                if not ldest.is_file():
                    _download_single_file(hf_sync_repo, hf_repo_type, rf, ldest, tok, revision=sync_rev)

    # Check if run reached `stop_step`; only mark `"completed"` if final `.pt` weights also exist!
    if max(best_local, best_sync) >= stop_step:
        final_weights = run_dir / "weights" / f"step_{stop_step:07d}.pt"
        remote_weights = f"{remote_sync_prefix}/weights/step_{stop_step:07d}.pt"
        if not final_weights.is_file() and hf_sync_repo and remote_weights in set(sync_files):
            _download_single_file(hf_sync_repo, hf_repo_type, remote_weights, final_weights, tok, revision=sync_rev)
        if not final_weights.is_file():
            # Preempted at `stop_step` before exporting `.pt` weights: pull `ckpt` and let `train.py` finalize!
            if best_local < stop_step and hf_sync_repo and best_sync >= stop_step:
                step_name = f"step_{best_sync:07d}"
                _atomic_download_checkpoint(
                    hf_sync_repo,
                    hf_repo_type,
                    f"{remote_sync_prefix}/ckpt/{step_name}",
                    ckpt_root / step_name,
                    tok,
                    revision=sync_rev,
                )
                best_local = best_sync
            return {
                "status": "needs_finalize",
                "step": max(best_local, best_sync),
                "source": "local" if best_local >= stop_step else f"{hf_sync_repo}@{sync_rev}",
            }
        return {
            "status": "completed",
            "step": max(best_local, best_sync),
            "source": "local" if best_local >= stop_step else f"{hf_sync_repo}@{sync_rev}",
        }

    # Pull newer rolling checkpoint from `hf_sync_repo` if ahead of local disk.
    if best_sync > best_local:
        step_name = f"step_{best_sync:07d}"
        _atomic_download_checkpoint(
            hf_sync_repo,
            hf_repo_type,
            f"{remote_sync_prefix}/ckpt/{step_name}",
            ckpt_root / step_name,
            tok,
            revision=sync_rev,
        )
        return {
            "status": "resumed_from_sync",
            "step": best_sync,
            "source": f"{hf_sync_repo}@{sync_rev}:{remote_sync_prefix}",
        }

    if best_local >= 0:
        return {"status": "resumed_from_local", "step": best_local, "source": str(ckpt_root)}

    # Neither local disk nor `hf_sync_repo` has a checkpoint yet: pull initial 20k checkpoint from `hf_source_repo`.
    if hf_source_repo:
        source_files = (
            sync_files
            if (hf_source_repo == hf_sync_repo and sync_rev == "main")
            else _list_repo_files_safe(api, hf_source_repo, hf_repo_type, revision="main")
        )
        src_prefix = resolve_source_prefix(source_files, method, run_id, seed=seed, explicit_prefix=hf_source_prefix)
        if src_prefix is None:
            raise FileNotFoundError(
                f"No completed checkpoint with DONE found for method={method!r} (run_id={run_id!r}) "
                f"in {hf_source_repo}@main ({hf_repo_type})"
            )
        src_steps = _remote_complete_steps(source_files, f"{src_prefix}/ckpt")
        best_src = src_steps[-1]
        step_name = f"step_{best_src:07d}"
        _atomic_download_checkpoint(
            hf_source_repo,
            hf_repo_type,
            f"{src_prefix}/ckpt/{step_name}",
            ckpt_root / step_name,
            tok,
            revision="main",
        )
        return {"status": "bootstrapped_from_source", "step": best_src, "source": f"{hf_source_repo}:{src_prefix}"}

    return {"status": "fresh", "step": 0, "source": "none"}


def verify_remote_completion(
    *,
    hf_sync_repo: str,
    run_id: str,
    step: int,
    hf_sync_prefix: str = "resume90k",
    hf_sync_branch: str = "auto",
    hf_repo_type: str = "dataset",
    require_weights: bool = True,
    token: str | None = None,
) -> dict:
    """Verify via HF Hub API that remote checkpoint `DONE` (and exported `.pt` weights) exist before local cleanup."""
    if not hf_sync_repo:
        return {"verified": False, "has_ckpt_done": False, "has_weights": False}
    api, _ = _get_api(token)
    rev = resolve_sync_branch(hf_sync_branch, run_id)
    files = set(_list_repo_files_safe(api, hf_sync_repo, hf_repo_type, revision=rev))
    root = f"{hf_sync_prefix.strip().strip('/')}/{run_id}".strip("/")
    has_done = f"{root}/ckpt/step_{step:07d}/DONE" in files
    has_weights = f"{root}/weights/step_{step:07d}.pt" in files
    ok = has_done and (has_weights or not require_weights)
    return {"verified": ok, "has_ckpt_done": has_done, "has_weights": has_weights, "revision": rev}


def acquire_remote_lock(
    *,
    hf_sync_repo: str,
    run_id: str,
    hf_sync_prefix: str = "resume90k",
    hf_sync_branch: str = "auto",
    hf_repo_type: str = "dataset",
    ttl_seconds: int = 3600,
    force: bool = False,
    private: bool = True,
    token: str | None = None,
) -> dict:
    """Claim a lease lock `LOCK.json` on `hf_sync_repo` to prevent two nodes from running the same `run_id`."""
    from huggingface_hub import CommitOperationAdd

    if not hf_sync_repo:
        return {"acquired": True, "holder": socket.gethostname()}
    api, tok = _get_api(token)
    rev = resolve_sync_branch(hf_sync_branch, run_id)
    _ensure_repo_and_branch(api, hf_sync_repo, hf_repo_type, rev, private=private)
    root = f"{hf_sync_prefix.strip().strip('/')}/{run_id}".strip("/")
    lock_rpath = f"{root}/LOCK.json"
    files = set(_list_repo_files_safe(api, hf_sync_repo, hf_repo_type, revision=rev))
    my_host = socket.gethostname()

    if not force and lock_rpath in files:
        tmp_lock = Path(f"/tmp/.poisson_lock_{run_id}_{os.getpid()}.json")
        try:
            _download_single_file(hf_sync_repo, hf_repo_type, lock_rpath, tmp_lock, tok, revision=rev)
            existing = json.loads(tmp_lock.read_text())
            age = time.time() - float(existing.get("timestamp", 0.0))
            holder = str(existing.get("host", ""))
            if holder and holder != my_host and age < ttl_seconds:
                return {"acquired": False, "holder": holder, "age_s": round(age, 1)}
        except Exception:  # noqa: BLE001
            pass
        finally:
            tmp_lock.unlink(missing_ok=True)

    api.create_commit(
        repo_id=hf_sync_repo,
        repo_type=hf_repo_type,
        revision=rev,
        operations=[CommitOperationAdd(path_in_repo=lock_rpath, path_or_fileobj=_lock_payload(run_id))],
        commit_message=f"[{run_id}] acquire lease lock ({my_host})",
    )
    return {"acquired": True, "holder": my_host, "revision": rev}


def release_remote_lock(
    *,
    hf_sync_repo: str,
    run_id: str,
    hf_sync_prefix: str = "resume90k",
    hf_sync_branch: str = "auto",
    hf_repo_type: str = "dataset",
    token: str | None = None,
) -> None:
    from huggingface_hub import CommitOperationDelete

    if not hf_sync_repo:
        return
    api, _ = _get_api(token)
    rev = resolve_sync_branch(hf_sync_branch, run_id)
    root = f"{hf_sync_prefix.strip().strip('/')}/{run_id}".strip("/")
    lock_rpath = f"{root}/LOCK.json"
    files = set(_list_repo_files_safe(api, hf_sync_repo, hf_repo_type, revision=rev))
    if lock_rpath in files:
        try:
            api.create_commit(
                repo_id=hf_sync_repo,
                repo_type=hf_repo_type,
                revision=rev,
                operations=[CommitOperationDelete(path_in_repo=lock_rpath)],
                commit_message=f"[{run_id}] release lease lock ({socket.gethostname()})",
            )
        except Exception as exc:  # noqa: BLE001
            _log(f"[HF-Sync] Warning: failed to release lock {lock_rpath}: {exc}")


def bootstrap_data_from_hf(
    *,
    data_dir: Path,
    hf_repo: str,
    hf_data_prefix: str = "fineweb_edu_25b",
    hf_repo_type: str = "dataset",
    min_train_tokens: int = 24_500_000_000,
    max_train_tokens: int = 27_500_000_000,
    token: str | None = None,
) -> bool:
    """Download pre-tokenized `uint16` shards from `hf_repo@main:<hf_data_prefix>/` if cached and valid."""
    from huggingface_hub import snapshot_download

    meta_file = data_dir / "meta.json"
    if meta_file.is_file():
        meta = json.loads(meta_file.read_text())
        toks = int(meta.get("train_tokens", 0))
        if min_train_tokens <= toks <= max_train_tokens:
            return True

    if not hf_repo:
        return False
    api, tok = _get_api(token)
    files = set(_list_repo_files_safe(api, hf_repo, hf_repo_type, revision="main"))
    prefix = hf_data_prefix.strip().strip("/")
    meta_rpath = f"{prefix}/meta.json" if prefix else "meta.json"
    if meta_rpath not in files:
        return False
    if prefix and f"{prefix}/READY" not in files:
        # Subdirectory caches normally write a READY sentinel after uploading all shards;
        # still allow root or complete directories if every shard in meta.json exists.
        pass

    staging = data_dir.parent / f".hf_data_dl_{os.getpid()}"
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    allow_patterns = [f"{prefix}/*"] if prefix else ["meta.json", "*.bin"]
    try:
        snapshot_download(
            repo_id=hf_repo,
            repo_type=hf_repo_type,
            revision="main",
            allow_patterns=allow_patterns,
            local_dir=str(staging),
            token=tok,
        )
        src = staging / prefix if prefix else staging
        meta = json.loads((src / "meta.json").read_text())
        toks = int(meta.get("train_tokens", 0))
        if not (min_train_tokens <= toks <= max_train_tokens):
            _log(
                f"[HF-Sync] Cached shards have {toks:,} train tokens, outside [{min_train_tokens:,}, {max_train_tokens:,}]"
            )
            return False
        expected_shards = list(meta.get("train", [])) + list(meta.get("val", []))
        if not expected_shards:
            _log(f"[HF-Sync] Cached meta.json in {hf_repo}:{prefix or '<root>'} lists no shards")
            return False
        for shard_name in expected_shards:
            shard_file = src / shard_name
            if not shard_file.is_file() or shard_file.stat().st_size == 0:
                _log(f"[HF-Sync] Missing or empty shard {shard_name} in {hf_repo}:{prefix or '<root>'}")
                return False
        data_dir.mkdir(parents=True, exist_ok=True)
        for item in sorted(src.iterdir()):
            if item.name == "meta.json" or item.name.startswith("."):
                continue
            if item.is_file():
                os.replace(item, data_dir / item.name)
        os.replace(src / "meta.json", data_dir / "meta.json")
        _log(
            f"[HF-Sync] Downloaded {meta['train_tokens'] / 1e9:.2f}B token shards from "
            f"{hf_repo}:{prefix or '<root>'} -> {data_dir} in {time.time() - t0:.1f}s"
        )
        return True
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def upload_data_to_hf(
    *,
    data_dir: Path,
    hf_repo: str,
    hf_data_prefix: str = "fineweb_edu_25b",
    hf_repo_type: str = "dataset",
    private: bool = True,
    token: str | None = None,
) -> None:
    """Upload tokenized `data_dir` shards once to `hf_repo@main:<hf_data_prefix>/` with a `READY` sentinel."""
    meta_path = data_dir / "meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Cannot upload data shards: missing {meta_path}")
    api, _ = _get_api(token)
    api.create_repo(repo_id=hf_repo, repo_type=hf_repo_type, private=private, exist_ok=True)
    prefix = hf_data_prefix.strip().strip("/")
    files = set(_list_repo_files_safe(api, hf_repo, hf_repo_type, revision="main"))
    if f"{prefix}/READY" in files:
        _log(f"[HF-Sync] Remote shard cache {hf_repo}:{prefix}/READY already exists; skipping upload.")
        return
    t0 = time.time()
    api.upload_folder(
        repo_id=hf_repo,
        repo_type=hf_repo_type,
        revision="main",
        folder_path=str(data_dir),
        path_in_repo=prefix,
        ignore_patterns=["_cache/**", "*.tmp"],
        commit_message=f"Cache tokenized shards ({prefix})",
    )
    ready_tmp = data_dir / ".READY.tmp"
    ready_tmp.write_text(meta_path.read_text())
    try:
        api.upload_file(
            repo_id=hf_repo,
            repo_type=hf_repo_type,
            revision="main",
            path_or_fileobj=str(ready_tmp),
            path_in_repo=f"{prefix}/READY",
            commit_message=f"Mark {prefix} shard cache READY",
        )
    finally:
        ready_tmp.unlink(missing_ok=True)
    _log(f"[HF-Sync] Uploaded tokenized shards to {hf_repo}:{prefix} in {time.time() - t0:.1f}s")


class HFSyncer:
    """Rank-0 background FIFO HuggingFace uploader with per-run branch isolation and LFS history squashing."""

    def __init__(
        self,
        repo_id: str,
        run_id: str,
        *,
        prefix: str = "resume90k",
        branch: str = "auto",
        squash_history: bool = True,
        repo_type: str = "dataset",
        private: bool = True,
        token: str | None = None,
        max_retries: int = 3,
    ):
        self.repo_id = repo_id.strip()
        self.run_id = run_id
        self.remote_root = f"{prefix.strip().strip('/')}/{run_id}".strip("/")
        self.branch = resolve_sync_branch(branch, run_id)
        self.squash_history = squash_history
        self.repo_type = repo_type
        self.private = private
        self.token = token
        self.max_retries = max_retries
        self.upload_failures = 0
        self.last_upload_ok = True
        self._lock = threading.Lock()
        self._busy_lock = threading.Lock()
        self._busy_ckpts: set[Path] = set()
        self._queue: queue.Queue | None = queue.Queue() if self.repo_id else None
        self._worker: threading.Thread | None = None
        self._repo_ensured = False

    @property
    def enabled(self) -> bool:
        return bool(self.repo_id)

    @property
    def busy_ckpts(self) -> set[Path]:
        with self._busy_lock:
            return set(self._busy_ckpts)

    @property
    def busy_ckpt(self) -> Path | None:
        with self._busy_lock:
            return next(iter(self._busy_ckpts), None)

    def _ensure_worker(self) -> None:
        if self._queue is None:
            return
        if self._worker is None or not self._worker.is_alive():
            self._worker = threading.Thread(target=self._consume, daemon=False)
            self._worker.start()

    def _consume(self) -> None:
        assert self._queue is not None
        while True:
            item = self._queue.get()
            if item is None:
                self._queue.task_done()
                break
            target, args, ckpt_ref = item
            try:
                target(*args)
            finally:
                if ckpt_ref is not None:
                    with self._busy_lock:
                        self._busy_ckpts.discard(ckpt_ref)
                self._queue.task_done()

    def _ensure_repo(self, api) -> None:
        if not self._repo_ensured:
            _ensure_repo_and_branch(api, self.repo_id, self.repo_type, self.branch, private=self.private)
            self._repo_ensured = True

    def _run_with_retries(self, label: str, fn) -> bool:
        delay = 2.0
        for attempt in range(1, self.max_retries + 1):
            try:
                fn()
                self.last_upload_ok = True
                return True
            except Exception as exc:  # noqa: BLE001 - background upload failures must never abort GPU training
                _log(
                    f"[HF-Sync] {label} failed (attempt {attempt}/{self.max_retries}): "
                    f"{type(exc).__name__}: {exc}"
                )
                if attempt < self.max_retries:
                    time.sleep(delay)
                    delay *= 2.0
        self.last_upload_ok = False
        self.upload_failures += 1
        return False

    def _enqueue(self, target, args: tuple, *, blocking: bool = False, busy_ckpt: Path | None = None) -> None:
        if not self.enabled:
            return
        if busy_ckpt is not None:
            with self._busy_lock:
                self._busy_ckpts.add(busy_ckpt)
        if blocking:
            self.wait()
            try:
                target(*args)
            finally:
                if busy_ckpt is not None:
                    with self._busy_lock:
                        self._busy_ckpts.discard(busy_ckpt)
            return
        assert self._queue is not None
        self._ensure_worker()
        self._queue.put((target, args, busy_ckpt))

    def wait(self) -> None:
        if self._queue is not None and self._worker is not None and self._worker.is_alive():
            self._queue.join()
            self._queue.put(None)
            self._worker.join()
            self._worker = None

    def sync_telemetry(self, run_dir: Path, step: int, *, blocking: bool = False) -> None:
        if not self.enabled:
            return
        payloads: list[tuple[str, bytes]] = [(f"{self.remote_root}/LOCK.json", _lock_payload(self.run_id, step))]
        for rel in ("metrics.jsonl", "config.json", "preemption.json"):
            p = run_dir / rel
            if p.is_file():
                payloads.append((f"{self.remote_root}/{rel}", p.read_bytes()))
        norm_file = run_dir / "norms" / f"step_{step:07d}.npy"
        if norm_file.is_file():
            payloads.append((f"{self.remote_root}/norms/{norm_file.name}", norm_file.read_bytes()))
        init_norm = run_dir / "norms" / "step_0000000.npy"
        if init_norm.is_file():
            payloads.append((f"{self.remote_root}/norms/step_0000000.npy", init_norm.read_bytes()))
        self._enqueue(self._upload_payloads, (payloads, f"[{self.run_id}] telemetry step {step}"), blocking=blocking)

    def _upload_payloads(self, payloads: list[tuple[str, bytes]], message: str) -> None:
        from huggingface_hub import CommitOperationAdd

        def job() -> None:
            with self._lock:
                api, _ = _get_api(self.token)
                self._ensure_repo(api)
                ops = [CommitOperationAdd(path_in_repo=rpath, path_or_fileobj=data) for rpath, data in payloads]
                api.create_commit(
                    repo_id=self.repo_id,
                    repo_type=self.repo_type,
                    revision=self.branch,
                    operations=ops,
                    commit_message=message,
                )

        self._run_with_retries(message, job)

    def sync_file(self, local_path: Path, rel_path: str, message: str, *, blocking: bool = False) -> None:
        if not self.enabled or not local_path.is_file():
            return
        self._enqueue(self._upload_file_impl, (local_path, rel_path.strip().strip("/"), message), blocking=blocking)

    def _upload_file_impl(self, local_path: Path, rel_path: str, message: str) -> None:
        def job() -> None:
            with self._lock:
                t0 = time.time()
                api, _ = _get_api(self.token)
                self._ensure_repo(api)
                rpath = f"{self.remote_root}/{rel_path}"
                api.upload_file(
                    repo_id=self.repo_id,
                    repo_type=self.repo_type,
                    revision=self.branch,
                    path_or_fileobj=str(local_path),
                    path_in_repo=rpath,
                    commit_message=message,
                )
                _log(f"[HF-Sync] Uploaded {rpath} -> {self.repo_id}@{self.branch} in {time.time() - t0:.1f}s")

        self._run_with_retries(message, job)

    def sync_checkpoint(
        self,
        ckpt_dir: Path,
        run_dir: Path,
        step: int,
        *,
        blocking: bool = False,
        prune_older: bool = True,
    ) -> None:
        if not self.enabled or not (ckpt_dir / "DONE").is_file():
            return
        self._enqueue(
            self._upload_ckpt_impl,
            (ckpt_dir, run_dir, step, prune_older),
            blocking=blocking,
            busy_ckpt=ckpt_dir,
        )

    def _upload_ckpt_impl(self, ckpt_dir: Path, run_dir: Path, step: int, prune_older: bool) -> None:
        from huggingface_hub import CommitOperationAdd, CommitOperationDelete

        msg = f"[{self.run_id}] checkpoint {ckpt_dir.name}"

        def job() -> None:
            with self._lock:
                t0 = time.time()
                api, _ = _get_api(self.token)
                self._ensure_repo(api)
                remote_ckpt = f"{self.remote_root}/ckpt/{ckpt_dir.name}"
                # 1. Upload heavy `.distcp` and `.metadata` shards first (excluding `DONE` until shards land).
                api.upload_folder(
                    repo_id=self.repo_id,
                    repo_type=self.repo_type,
                    revision=self.branch,
                    folder_path=str(ckpt_dir),
                    path_in_repo=remote_ckpt,
                    ignore_patterns=["DONE"],
                    commit_message=f"{msg} (shards)",
                )
                # 2. Finalize atomically: add `DONE` + latest telemetry/lock, and prune older rolling checkpoints.
                ops = [
                    CommitOperationAdd(
                        path_in_repo=f"{remote_ckpt}/DONE",
                        path_or_fileobj=(ckpt_dir / "DONE").read_bytes(),
                    ),
                    CommitOperationAdd(
                        path_in_repo=f"{self.remote_root}/LOCK.json",
                        path_or_fileobj=_lock_payload(self.run_id, step),
                    ),
                ]
                for rel in ("metrics.jsonl", "config.json", "preemption.json"):
                    p = run_dir / rel
                    if p.is_file():
                        ops.append(
                            CommitOperationAdd(
                                path_in_repo=f"{self.remote_root}/{rel}",
                                path_or_fileobj=p.read_bytes(),
                            )
                        )
                pruned_any = False
                if prune_older:
                    existing = _list_repo_files_safe(api, self.repo_id, self.repo_type, revision=self.branch)
                    ckpt_root_prefix = f"{self.remote_root}/ckpt/"
                    old_dirs = {
                        f[len(ckpt_root_prefix) :].split("/")[0]
                        for f in existing
                        if f.startswith(ckpt_root_prefix) and "/" in f[len(ckpt_root_prefix) :]
                    }
                    for dname in sorted(old_dirs):
                        old_step = _step_of_name(dname)
                        if 0 <= old_step < step:
                            ops.append(CommitOperationDelete(path_in_repo=f"{ckpt_root_prefix}{dname}", is_folder=True))
                            pruned_any = True
                api.create_commit(
                    repo_id=self.repo_id,
                    repo_type=self.repo_type,
                    revision=self.branch,
                    operations=ops,
                    commit_message=f"{msg} (DONE)",
                )
                # 3. Squash sync-branch commit history so deleted 59 GB rolling LFS blobs do not accumulate!
                if pruned_any and self.squash_history and self.branch != "main" and hasattr(api, "super_squash_history"):
                    try:
                        api.super_squash_history(
                            repo_id=self.repo_id,
                            repo_type=self.repo_type,
                            branch=self.branch,
                            commit_message=f"[{self.run_id}] squash history at {ckpt_dir.name}",
                        )
                    except Exception as exc:  # noqa: BLE001
                        _log(f"[HF-Sync] Warning: super_squash_history on {self.branch} skipped: {exc}")
                _log(
                    f"[HF-Sync] Mirrored {ckpt_dir.name} -> {self.repo_id}@{self.branch}:{remote_ckpt} "
                    f"in {time.time() - t0:.1f}s"
                )

        self._run_with_retries(msg, job)


def _emit_json(payload: dict, json_out: Path | None) -> None:
    text = json.dumps(payload)
    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        tmp = json_out.with_suffix(json_out.suffix + ".tmp")
        tmp.write_text(text + "\n")
        os.replace(tmp, json_out)
    print(text, flush=True)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Bootstrap or sync Poisson-Init checkpoints and shards with HuggingFace.")
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("bootstrap", help="Bootstrap a training run directory from HuggingFace before torchrun.")
    b.add_argument("--method", required=True)
    b.add_argument("--out-dir", type=Path, default=Path("runs"))
    b.add_argument("--run-id", default="")
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--stop-step", type=int, default=90_000)
    b.add_argument("--hf-sync-repo", default="")
    b.add_argument("--hf-sync-prefix", default="resume90k")
    b.add_argument("--hf-sync-branch", default="auto")
    b.add_argument("--hf-source-repo", default="")
    b.add_argument("--hf-source-prefix", default="")
    b.add_argument("--hf-repo-type", default="dataset", choices=("dataset", "model"))
    b.add_argument("--json-out", type=Path, default=None)

    v = sub.add_parser("verify-remote", help="Confirm remote checkpoint DONE and weights exist before local cleanup.")
    v.add_argument("--run-id", required=True)
    v.add_argument("--step", type=int, required=True)
    v.add_argument("--hf-sync-repo", required=True)
    v.add_argument("--hf-sync-prefix", default="resume90k")
    v.add_argument("--hf-sync-branch", default="auto")
    v.add_argument("--hf-repo-type", default="dataset", choices=("dataset", "model"))
    v.add_argument("--no-require-weights", action="store_true")
    v.add_argument("--json-out", type=Path, default=None)

    lk = sub.add_parser("acquire-lock", help="Acquire per-run lease lock on HuggingFace to prevent multi-node collision.")
    lk.add_argument("--run-id", required=True)
    lk.add_argument("--hf-sync-repo", required=True)
    lk.add_argument("--hf-sync-prefix", default="resume90k")
    lk.add_argument("--hf-sync-branch", default="auto")
    lk.add_argument("--hf-repo-type", default="dataset", choices=("dataset", "model"))
    lk.add_argument("--ttl-seconds", type=int, default=3600)
    lk.add_argument("--force", action="store_true")
    lk.add_argument("--json-out", type=Path, default=None)

    rl = sub.add_parser("release-lock", help="Release per-run lease lock on HuggingFace.")
    rl.add_argument("--run-id", required=True)
    rl.add_argument("--hf-sync-repo", required=True)
    rl.add_argument("--hf-sync-prefix", default="resume90k")
    rl.add_argument("--hf-sync-branch", default="auto")
    rl.add_argument("--hf-repo-type", default="dataset", choices=("dataset", "model"))

    d = sub.add_parser("bootstrap-data", help="Pull pre-tokenized FineWeb-Edu shards from HuggingFace if cached.")
    d.add_argument("--data-dir", type=Path, required=True)
    d.add_argument("--hf-repo", required=True)
    d.add_argument("--hf-data-prefix", default="fineweb_edu_25b")
    d.add_argument("--hf-repo-type", default="dataset", choices=("dataset", "model"))
    d.add_argument("--min-train-tokens", type=int, default=24_500_000_000)
    d.add_argument("--max-train-tokens", type=int, default=27_500_000_000)

    u = sub.add_parser("upload-data", help="Upload local tokenized FineWeb-Edu shards to HuggingFace cache.")
    u.add_argument("--data-dir", type=Path, required=True)
    u.add_argument("--hf-repo", required=True)
    u.add_argument("--hf-data-prefix", default="fineweb_edu_25b")
    u.add_argument("--hf-repo-type", default="dataset", choices=("dataset", "model"))
    u.add_argument("--public", action="store_true", help="Create public repo if creating anew (default: private)")

    f = sub.add_parser("upload-file", help="Upload an evaluation artifact (e.g. probe/downstream JSON) to HuggingFace.")
    f.add_argument("--file", type=Path, required=True)
    f.add_argument("--rel-path", required=True)
    f.add_argument("--run-id", required=True)
    f.add_argument("--hf-sync-repo", required=True)
    f.add_argument("--hf-sync-prefix", default="resume90k")
    f.add_argument("--hf-sync-branch", default="auto")
    f.add_argument("--hf-repo-type", default="dataset", choices=("dataset", "model"))

    args = p.parse_args(argv)
    if args.cmd == "bootstrap":
        canonical = resolve_method_name(args.method)
        run_id = args.run_id or f"{canonical}-s{args.seed}"
        res = bootstrap_run_from_hf(
            run_dir=args.out_dir / run_id,
            method=canonical,
            run_id=run_id,
            seed=args.seed,
            stop_step=args.stop_step,
            hf_sync_repo=args.hf_sync_repo,
            hf_sync_prefix=args.hf_sync_prefix,
            hf_sync_branch=args.hf_sync_branch,
            hf_source_repo=args.hf_source_repo,
            hf_source_prefix=args.hf_source_prefix,
            hf_repo_type=args.hf_repo_type,
        )
        _emit_json(res, args.json_out)
    elif args.cmd == "verify-remote":
        res = verify_remote_completion(
            hf_sync_repo=args.hf_sync_repo,
            run_id=args.run_id,
            step=args.step,
            hf_sync_prefix=args.hf_sync_prefix,
            hf_sync_branch=args.hf_sync_branch,
            hf_repo_type=args.hf_repo_type,
            require_weights=not args.no_require_weights,
        )
        _emit_json(res, args.json_out)
        if not res["verified"]:
            raise SystemExit(1)
    elif args.cmd == "acquire-lock":
        res = acquire_remote_lock(
            hf_sync_repo=args.hf_sync_repo,
            run_id=args.run_id,
            hf_sync_prefix=args.hf_sync_prefix,
            hf_sync_branch=args.hf_sync_branch,
            hf_repo_type=args.hf_repo_type,
            ttl_seconds=args.ttl_seconds,
            force=args.force,
        )
        _emit_json(res, args.json_out)
        if not res["acquired"]:
            raise SystemExit(2)
    elif args.cmd == "release-lock":
        release_remote_lock(
            hf_sync_repo=args.hf_sync_repo,
            run_id=args.run_id,
            hf_sync_prefix=args.hf_sync_prefix,
            hf_sync_branch=args.hf_sync_branch,
            hf_repo_type=args.hf_repo_type,
        )
    elif args.cmd == "bootstrap-data":
        ok = bootstrap_data_from_hf(
            data_dir=args.data_dir,
            hf_repo=args.hf_repo,
            hf_data_prefix=args.hf_data_prefix,
            hf_repo_type=args.hf_repo_type,
            min_train_tokens=args.min_train_tokens,
            max_train_tokens=args.max_train_tokens,
        )
        _emit_json({"cached": ok}, None)
        if not ok:
            raise SystemExit(1)
    elif args.cmd == "upload-data":
        upload_data_to_hf(
            data_dir=args.data_dir,
            hf_repo=args.hf_repo,
            hf_data_prefix=args.hf_data_prefix,
            hf_repo_type=args.hf_repo_type,
            private=not args.public,
        )
    elif args.cmd == "upload-file":
        syncer = HFSyncer(
            args.hf_sync_repo,
            args.run_id,
            prefix=args.hf_sync_prefix,
            branch=args.hf_sync_branch,
            repo_type=args.hf_repo_type,
        )
        syncer.sync_file(args.file, args.rel_path, f"[{args.run_id}] upload {args.rel_path}", blocking=True)
        if not syncer.last_upload_ok:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
