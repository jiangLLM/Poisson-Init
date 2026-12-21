"""HuggingFace Hub checkpoint bootstrap and Spot/preemption synchronization.

Designed for ephemeral multi-GPU Spot/Bid instances (e.g. Mithril `8 x H100` nodes):
  1. `bootstrap_run_from_hf`: restores `metrics.jsonl` / `config.json` and pulls the newest completed
     FSDP2 distributed checkpoint (`ckpt/step_XXXXXXX` with `DONE`) from `--hf-sync-repo` (under
     `<hf_sync_prefix>/<run_id>/`), falling back to the initial 20k archive in `--hf-source-repo`
     (automatically mapping Table 1 methods to their legacy 20k archive directories when needed).
  2. `bootstrap_data_from_hf` / `upload_data_to_hf`: pulls or caches pre-tokenized `uint16` FineWeb-Edu
     shards so newly respawned Spot nodes download `50 GB` binary shards directly instead of re-tokenizing.
  3. `HFSyncer`: non-blocking background uploader on rank 0 for rolling `ckpt/step_XXXXXXX` folders
     (pruning older remote rolling checkpoints to bound Hub storage), lightweight `metrics.jsonl` telemetry,
     and final `weights/step_0090000.pt` / evaluation artifacts, with synchronous flush on preemption.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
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
    prefix = ckpt_prefix.strip("/") + "/"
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


def _list_repo_files_safe(api, repo_id: str, repo_type: str) -> list[str]:
    from huggingface_hub.utils import RepositoryNotFoundError

    try:
        return list(api.list_repo_files(repo_id=repo_id, repo_type=repo_type))
    except RepositoryNotFoundError:
        return []


def _atomic_download_checkpoint(
    repo_id: str,
    repo_type: str,
    remote_ckpt_prefix: str,
    local_ckpt_dir: Path,
    token: str | None,
) -> Path:
    """Download `<remote_ckpt_prefix>/*` into `local_ckpt_dir` atomically, writing `DONE` last."""
    from huggingface_hub import snapshot_download

    remote_prefix = remote_ckpt_prefix.strip("/")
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
            allow_patterns=[f"{remote_prefix}/*"],
            local_dir=str(staging),
            token=token,
        )
        downloaded = staging / remote_prefix
        done_file = downloaded / "DONE"
        if not done_file.is_file():
            raise RuntimeError(f"Downloaded checkpoint {repo_id}:{remote_prefix} is missing DONE marker")
        done_text = done_file.read_text()
        done_file.unlink()
        if local_ckpt_dir.exists():
            shutil.rmtree(local_ckpt_dir)
        os.replace(downloaded, local_ckpt_dir)
        (local_ckpt_dir / "DONE").write_text(done_text)
        print(
            f"[HF-Sync] Downloaded {repo_id}:{remote_prefix} -> {local_ckpt_dir} in {time.time() - t0:.1f}s",
            flush=True,
        )
        return local_ckpt_dir
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def _download_single_file(
    repo_id: str,
    repo_type: str,
    remote_path: str,
    local_dest: Path,
    token: str | None,
) -> None:
    from huggingface_hub import hf_hub_download

    staging = local_dest.parent / f".hf_dl_{local_dest.name}_{os.getpid()}"
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True, exist_ok=True)
    try:
        fetched = Path(
            hf_hub_download(
                repo_id=repo_id,
                filename=remote_path.strip("/"),
                repo_type=repo_type,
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
        candidates.append(explicit_prefix.strip("/"))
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
    hf_source_repo: str = "",
    hf_source_prefix: str = "",
    hf_repo_type: str = "dataset",
    token: str | None = None,
) -> dict:
    """Ensure `run_dir` holds the newest completed checkpoint and telemetry across local disk,
    `hf_sync_repo`, and `hf_source_repo`."""
    api, tok = _get_api(token)
    ckpt_root = run_dir / "ckpt"
    local_steps = _local_complete_steps(ckpt_root)
    best_local = local_steps[-1] if local_steps else -1

    sync_files: list[str] = []
    remote_sync_prefix = f"{hf_sync_prefix.strip().strip('/')}/{run_id}".strip("/")
    best_sync = -1
    if hf_sync_repo:
        sync_files = _list_repo_files_safe(api, hf_sync_repo, hf_repo_type)
        sync_steps = _remote_complete_steps(sync_files, f"{remote_sync_prefix}/ckpt")
        best_sync = sync_steps[-1] if sync_steps else -1

        # Restore telemetry files (`metrics.jsonl`, `config.json`, `norms/step_*.npy`) when missing locally
        # or when the remote checkpoint is ahead of local disk (e.g. fresh Spot respawn).
        sync_file_set = set(sync_files)
        for rel in ("metrics.jsonl", "config.json"):
            rpath = f"{remote_sync_prefix}/{rel}"
            ldest = run_dir / rel
            if rpath in sync_file_set and (not ldest.is_file() or best_sync > best_local):
                _download_single_file(hf_sync_repo, hf_repo_type, rpath, ldest, tok)
        norm_prefix = f"{remote_sync_prefix}/norms/"
        for rf in sync_files:
            if rf.startswith(norm_prefix) and rf.endswith(".npy"):
                ldest = run_dir / "norms" / rf[len(norm_prefix) :]
                if not ldest.is_file():
                    _download_single_file(hf_sync_repo, hf_repo_type, rf, ldest, tok)

    # Check if run already reached `stop_step` (locally or in `hf_sync_repo`).
    if max(best_local, best_sync) >= stop_step:
        final_weights = run_dir / "weights" / f"step_{stop_step:07d}.pt"
        remote_weights = f"{remote_sync_prefix}/weights/step_{stop_step:07d}.pt"
        if not final_weights.is_file() and hf_sync_repo and remote_weights in set(sync_files):
            _download_single_file(hf_sync_repo, hf_repo_type, remote_weights, final_weights, tok)
        if best_local < stop_step and hf_sync_repo and not final_weights.is_file():
            # Pull the final checkpoint so local weight export / evaluation can still run if needed.
            step_name = f"step_{best_sync:07d}"
            _atomic_download_checkpoint(
                hf_sync_repo,
                hf_repo_type,
                f"{remote_sync_prefix}/ckpt/{step_name}",
                ckpt_root / step_name,
                tok,
            )
            best_local = best_sync
        return {
            "status": "completed",
            "step": max(best_local, best_sync),
            "source": "local" if best_local >= stop_step else f"hf_sync:{hf_sync_repo}",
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
        )
        return {"status": "resumed_from_sync", "step": best_sync, "source": f"{hf_sync_repo}:{remote_sync_prefix}"}

    if best_local >= 0:
        return {"status": "resumed_from_local", "step": best_local, "source": str(ckpt_root)}

    # Neither local disk nor `hf_sync_repo` has a checkpoint yet: pull initial 20k checkpoint from `hf_source_repo`.
    if hf_source_repo:
        source_files = (
            sync_files if hf_source_repo == hf_sync_repo else _list_repo_files_safe(api, hf_source_repo, hf_repo_type)
        )
        src_prefix = resolve_source_prefix(source_files, method, run_id, seed=seed, explicit_prefix=hf_source_prefix)
        if src_prefix is None:
            raise FileNotFoundError(
                f"No completed checkpoint with DONE found for method={method!r} (run_id={run_id!r}) "
                f"in {hf_source_repo} ({hf_repo_type})"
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
        )
        return {"status": "bootstrapped_from_source", "step": best_src, "source": f"{hf_source_repo}:{src_prefix}"}

    return {"status": "fresh", "step": 0, "source": "none"}


def bootstrap_data_from_hf(
    *,
    data_dir: Path,
    hf_repo: str,
    hf_data_prefix: str = "fineweb_edu_25b",
    hf_repo_type: str = "dataset",
    min_train_tokens: int = 23_600_000_000,
    token: str | None = None,
) -> bool:
    """Download pre-tokenized `uint16` shards from `hf_repo:<hf_data_prefix>/` if available and complete."""
    from huggingface_hub import snapshot_download

    meta_file = data_dir / "meta.json"
    if meta_file.is_file():
        meta = json.loads(meta_file.read_text())
        if int(meta.get("train_tokens", 0)) >= min_train_tokens:
            return True

    if not hf_repo:
        return False
    api, tok = _get_api(token)
    files = set(_list_repo_files_safe(api, hf_repo, hf_repo_type))
    prefix = hf_data_prefix.strip().strip("/")
    if f"{prefix}/READY" not in files or f"{prefix}/meta.json" not in files:
        return False

    staging = data_dir.parent / f".hf_data_dl_{os.getpid()}"
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    try:
        snapshot_download(
            repo_id=hf_repo,
            repo_type=hf_repo_type,
            allow_patterns=[f"{prefix}/*"],
            local_dir=str(staging),
            token=tok,
        )
        src = staging / prefix
        meta = json.loads((src / "meta.json").read_text())
        if int(meta.get("train_tokens", 0)) < min_train_tokens:
            return False
        data_dir.mkdir(parents=True, exist_ok=True)
        for item in sorted(src.iterdir()):
            if item.name == "meta.json":
                continue
            os.replace(item, data_dir / item.name)
        os.replace(src / "meta.json", data_dir / "meta.json")
        print(
            f"[HF-Sync] Downloaded {meta['train_tokens'] / 1e9:.2f}B token shards from "
            f"{hf_repo}:{prefix} -> {data_dir} in {time.time() - t0:.1f}s",
            flush=True,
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
    """Upload tokenized `data_dir` shards once to `hf_repo:<hf_data_prefix>/` with a `READY` sentinel."""
    meta_path = data_dir / "meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Cannot upload data shards: missing {meta_path}")
    api, _ = _get_api(token)
    api.create_repo(repo_id=hf_repo, repo_type=hf_repo_type, private=private, exist_ok=True)
    prefix = hf_data_prefix.strip().strip("/")
    files = set(_list_repo_files_safe(api, hf_repo, hf_repo_type))
    if f"{prefix}/READY" in files:
        print(f"[HF-Sync] Remote shard cache {hf_repo}:{prefix}/READY already exists; skipping upload.", flush=True)
        return
    t0 = time.time()
    api.upload_folder(
        repo_id=hf_repo,
        repo_type=hf_repo_type,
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
            path_or_fileobj=str(ready_tmp),
            path_in_repo=f"{prefix}/READY",
            commit_message=f"Mark {prefix} shard cache READY",
        )
    finally:
        ready_tmp.unlink(missing_ok=True)
    print(f"[HF-Sync] Uploaded tokenized shards to {hf_repo}:{prefix} in {time.time() - t0:.1f}s", flush=True)


class HFSyncer:
    """Rank-0 asynchronous HuggingFace Hub uploader with serialized queue and rolling checkpoint pruning."""

    def __init__(
        self,
        repo_id: str,
        run_id: str,
        *,
        prefix: str = "resume90k",
        repo_type: str = "dataset",
        private: bool = True,
        token: str | None = None,
        max_retries: int = 3,
    ):
        self.repo_id = repo_id.strip()
        self.run_id = run_id
        self.remote_root = f"{prefix.strip().strip('/')}/{run_id}".strip("/")
        self.repo_type = repo_type
        self.private = private
        self.token = token
        self.max_retries = max_retries
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._busy_ckpt: Path | None = None
        self._repo_ensured = False

    @property
    def enabled(self) -> bool:
        return bool(self.repo_id)

    @property
    def busy_ckpt(self) -> Path | None:
        thread = self._thread
        return self._busy_ckpt if (thread is not None and thread.is_alive()) else None

    def _ensure_repo(self, api) -> None:
        if not self._repo_ensured:
            api.create_repo(repo_id=self.repo_id, repo_type=self.repo_type, private=self.private, exist_ok=True)
            self._repo_ensured = True

    def _run_with_retries(self, label: str, fn) -> bool:
        delay = 2.0
        for attempt in range(1, self.max_retries + 1):
            try:
                fn()
                return True
            except Exception as exc:  # noqa: BLE001 - background upload failures must never abort GPU training
                print(
                    f"[HF-Sync] {label} failed (attempt {attempt}/{self.max_retries}): "
                    f"{type(exc).__name__}: {exc}",
                    flush=True,
                )
                if attempt < self.max_retries:
                    time.sleep(delay)
                    delay *= 2.0
        return False

    def _enqueue(self, target, args: tuple, *, blocking: bool = False, busy_ckpt: Path | None = None) -> None:
        if not self.enabled:
            return
        self.wait()
        if blocking:
            self._busy_ckpt = busy_ckpt
            try:
                target(*args)
            finally:
                self._busy_ckpt = None
            return

        def wrapped() -> None:
            try:
                target(*args)
            finally:
                self._busy_ckpt = None

        self._busy_ckpt = busy_ckpt
        self._thread = threading.Thread(target=wrapped, daemon=False)
        self._thread.start()

    def wait(self) -> None:
        if self._thread is not None:
            self._thread.join()
            self._thread = None
            self._busy_ckpt = None

    def sync_telemetry(self, run_dir: Path, step: int, *, blocking: bool = False) -> None:
        if not self.enabled:
            return
        # Snapshot small metadata files immediately so background upload sees a consistent byte buffer.
        payloads: list[tuple[str, bytes]] = []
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
        if not payloads:
            return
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
                    operations=ops,
                    commit_message=message,
                )

        self._run_with_retries(message, job)

    def sync_file(self, local_path: Path, rel_path: str, message: str, *, blocking: bool = False) -> None:
        if not self.enabled or not local_path.is_file():
            return
        self._enqueue(self._upload_file_impl, (local_path, rel_path.strip("/"), message), blocking=blocking)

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
                    path_or_fileobj=str(local_path),
                    path_in_repo=rpath,
                    commit_message=message,
                )
                print(f"[HF-Sync] Uploaded {rpath} -> {self.repo_id} in {time.time() - t0:.1f}s", flush=True)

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
                    folder_path=str(ckpt_dir),
                    path_in_repo=remote_ckpt,
                    ignore_patterns=["DONE"],
                    commit_message=f"{msg} (shards)",
                )
                # 2. Finalize atomically: add `DONE` + latest telemetry, and prune older rolling checkpoints.
                ops = [
                    CommitOperationAdd(
                        path_in_repo=f"{remote_ckpt}/DONE",
                        path_or_fileobj=(ckpt_dir / "DONE").read_bytes(),
                    )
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
                if prune_older:
                    existing = _list_repo_files_safe(api, self.repo_id, self.repo_type)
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
                api.create_commit(
                    repo_id=self.repo_id,
                    repo_type=self.repo_type,
                    operations=ops,
                    commit_message=f"{msg} (DONE)",
                )
                print(
                    f"[HF-Sync] Mirrored {ckpt_dir.name} -> {self.repo_id}:{remote_ckpt} in {time.time() - t0:.1f}s",
                    flush=True,
                )

        self._run_with_retries(msg, job)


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
    b.add_argument("--hf-source-repo", default="")
    b.add_argument("--hf-source-prefix", default="")
    b.add_argument("--hf-repo-type", default="dataset", choices=("dataset", "model"))

    d = sub.add_parser("bootstrap-data", help="Pull pre-tokenized FineWeb-Edu shards from HuggingFace if cached.")
    d.add_argument("--data-dir", type=Path, required=True)
    d.add_argument("--hf-repo", required=True)
    d.add_argument("--hf-data-prefix", default="fineweb_edu_25b")
    d.add_argument("--hf-repo-type", default="dataset", choices=("dataset", "model"))
    d.add_argument("--min-train-tokens", type=int, default=23_600_000_000)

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
            hf_source_repo=args.hf_source_repo,
            hf_source_prefix=args.hf_source_prefix,
            hf_repo_type=args.hf_repo_type,
        )
        print(json.dumps(res), flush=True)
    elif args.cmd == "bootstrap-data":
        ok = bootstrap_data_from_hf(
            data_dir=args.data_dir,
            hf_repo=args.hf_repo,
            hf_data_prefix=args.hf_data_prefix,
            hf_repo_type=args.hf_repo_type,
            min_train_tokens=args.min_train_tokens,
        )
        print(json.dumps({"cached": ok}), flush=True)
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
            repo_type=args.hf_repo_type,
        )
        syncer.sync_file(args.file, args.rel_path, f"[{args.run_id}] upload {args.rel_path}", blocking=True)


if __name__ == "__main__":
    main()
