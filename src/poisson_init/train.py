"""Pretrain the sparse MoE Transformer with Poisson Init or any baseline method.

    # 8xH100 FSDP2 pretraining (Table 1 default 5B setup):
    torchrun --nproc_per_node 8 -m poisson_init.train --method poisson --data-dir DATA --out-dir runs

    # Single-process CPU / single-GPU smoke run:
    python -m poisson_init.train --model tiny --method poisson --data-dir DATA --out-dir runs

Under `torchrun`, each Transformer block and then the root module are sharded with FSDP2
(BF16 compute on CUDA, FP32 gradient reductions and optimizer states). Each run writes
`OUT_DIR/RUN_ID/{config.json, metrics.jsonl, norms/, weights/, ckpt/}` and resumes deterministically
from the latest completed checkpoint if restarted.
"""

from __future__ import annotations

import dataclasses
import faulthandler
import json
import os
import shutil
import signal
import socket
import threading
import time
import warnings
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_model_state_dict,
    get_state_dict,
    set_state_dict,
)
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.elastic.multiprocessing.errors import record
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.distributed.tensor import DTensor

from . import __version__, dist as D
from .config import TrainConfig, parse_train_config
from .data import Prefetcher, TrainBatches, ValBatches
from .evaluate import masking_test, val_losses
from .experts import resolve_impl
from .hf_sync import HFSyncer, bootstrap_run_from_hf
from .metrics import (
    expert_norms,
    expert_similarity,
    gate_similarity,
    grad_stats,
    load_stats,
    module_norms,
    norm_summary,
    optimizer_stats,
)
from .model import Transformer, param_counts

ROUTED_EXPERT_PARAMS = (".ffn.w1", ".ffn.w2", ".ffn.w3")
PREEMPTED_EXIT_CODE = 75

# Reference step-20,000 validation losses on the 4M-token FineWeb-Edu validation split (Table 1).
TABLE1_20K_VAL_LOSS: dict[str, float] = {
    "base": 2.7804,
    "shortconv": 2.7469,
    "llal": 2.7291,
    "poschannel": 2.7197,
    "poisson": 2.6953,
}


class Preemption:
    """Signal-safe and Mithril-notice-aware preemption coordinator across all ranks."""

    def __init__(self, enabled: bool, signal_file: str = "/opt/mithril/MITHRIL_SIGNAL.yml"):
        self.enabled, self.requested = enabled, False
        self.signal_file = os.environ.get("MITHRIL_SIGNAL_FILE", signal_file)
        self._notice_logged = False
        self.previous: dict = {}

    def __enter__(self):
        if self.enabled:
            for sig in (signal.SIGTERM, signal.SIGUSR2, signal.SIGINT):
                self.previous[sig] = signal.signal(sig, self._request)
        return self

    def __exit__(self, *exc):
        for sig, handler in self.previous.items():
            signal.signal(sig, handler)

    def _request(self, signum, frame) -> None:
        if self.requested and signum == signal.SIGINT:
            raise KeyboardInterrupt
        self.requested = True

    def _check_mithril_notice(self) -> None:
        if self.requested or not self.signal_file or D.rank() != 0:
            return
        try:
            p = Path(self.signal_file)
            if p.is_file() and "STATUS_PREEMPTING" in p.read_text(errors="ignore"):
                if not self._notice_logged:
                    print(
                        f"[Preemption] Detected STATUS_PREEMPTING in {self.signal_file}; requesting clean checkpoint.",
                        file=os.sys.stderr,
                        flush=True,
                    )
                    self._notice_logged = True
                self.requested = True
        except OSError:
            pass

    def poll(self, device: torch.device) -> bool:
        if not self.enabled:
            return False
        self._check_mithril_notice()
        flag = torch.tensor(int(self.requested), device=device)
        agreed = bool(D.all_reduce_sum(flag).item())
        if agreed:
            self.requested = True
        return agreed

    def register(self, run_dir: Path) -> None:
        if not self.enabled:
            return
        if D.rank() == 0:
            (run_dir / "preemption.json").unlink(missing_ok=True)
            (run_dir / "workers").mkdir(exist_ok=True)
        D.barrier()
        path = run_dir / "workers" / f"rank{D.rank()}.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"pid": os.getpid(), "host": socket.gethostname(), "rank": D.rank()}))
        os.replace(tmp, path)


def _step_of(path: Path) -> int:
    return int(path.stem.split("_")[1])


class Log:
    """Rank-0 structured JSONL logger (`metrics.jsonl`) and timestamped console output."""

    def __init__(self, path: Path):
        self.path = path
        self.on = D.rank() == 0

    def __call__(self, kind: str, step: int, **fields) -> None:
        if not self.on:
            return
        entry = {"kind": kind, "step": step, "time": round(time.time(), 1), **fields}
        with open(self.path, "a") as f:
            f.write(json.dumps(entry) + "\n")

    def print(self, msg: str) -> None:
        if self.on:
            print(time.strftime("%m-%d %H:%M:%S"), msg, flush=True)

    def has(self, kind: str, step: int) -> bool:
        if not self.on or not self.path.exists():
            return False
        for line in self.path.read_text().splitlines():
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            if entry["kind"] == kind and entry["step"] == step:
                return True
        return False

    def rewind(self, step: int) -> int:
        if not self.on or not self.path.exists():
            return 0
        lines = self.path.read_text().splitlines()
        kept = []
        for line in lines:
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            if step > 0 and entry["step"] <= step:
                kept.append(line + "\n")
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text("".join(kept))
        os.replace(tmp, self.path)
        return len(lines) - len(kept)


def setup_process() -> tuple[bool, torch.device]:
    distributed = "RANK" in os.environ
    cuda = torch.cuda.is_available()
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if cuda:
        torch.cuda.set_device(local_rank)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    if distributed:
        dist.init_process_group("nccl" if cuda else "gloo", timeout=timedelta(minutes=60))
    return distributed, torch.device("cuda", local_rank) if cuda else torch.device("cpu")


def compute_dtype(cfg: TrainConfig, distributed: bool, device: torch.device) -> torch.dtype:
    if cfg.param_dtype == "bf16" or (cfg.param_dtype == "auto" and distributed and device.type == "cuda"):
        if not distributed:
            raise ValueError("bf16 compute requires FSDP2 mixed precision; launch with torchrun")
        return torch.bfloat16
    return torch.float32


def build_model(cfg: TrainConfig, distributed: bool, device: torch.device) -> tuple[Transformer, torch.dtype]:
    with torch.device("meta"):
        model = Transformer(cfg.model_config)
    dtype = compute_dtype(cfg, distributed, device)
    if distributed:
        mesh = init_device_mesh(device.type, (D.world(),))
        mp = MixedPrecisionPolicy(param_dtype=dtype, reduce_dtype=torch.float32, cast_forward_inputs=False)
        for block in model.layers:
            fully_shard(block, mesh=mesh, mp_policy=mp)
        fully_shard(model, mesh=mesh, mp_policy=mp)
    model.to_empty(device=device)
    model.init_weights(cfg.seed)
    model.activation_checkpointing = cfg.activation_checkpointing
    model.activation_checkpoint_stride = cfg.activation_checkpoint_stride
    return model, dtype


def build_optimizer(model: Transformer, cfg: TrainConfig) -> torch.optim.AdamW:
    """Standard AdamW parameter groups:
    - 2D/3D weight matrices with `weight_decay`
    - 1D RMSNorm gains without weight decay
    - Routed experts with `effective_expert_eps` when `expert_eps` or `scale_expert_eps` is set
    - Pre-rotation RoPE query and key biases without weight decay at `lr * pos_bias_lr_mult` (1.0x default)
    """
    decay, no_decay, experts, q_bias, k_bias = [], [], [], [], []
    separate_expert_eps = cfg.expert_eps is not None or cfg.scale_expert_eps
    for name, p in model.named_parameters():
        if name.endswith(".q_pos_bias"):
            q_bias.append(p)
        elif name.endswith(".k_pos_bias"):
            k_bias.append(p)
        elif p.ndim < 2:
            no_decay.append(p)
        elif separate_expert_eps and name.endswith(ROUTED_EXPERT_PARAMS):
            experts.append(p)
        else:
            decay.append(p)

    groups: list[dict] = [
        {"params": decay, "weight_decay": cfg.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    if experts:
        groups.append({"params": experts, "weight_decay": cfg.weight_decay, "eps": cfg.effective_expert_eps})
    for biases in (q_bias, k_bias):
        if biases:
            groups.append({"params": biases, "weight_decay": 0.0, "lr_mult": cfg.pos_bias_lr_mult})
    return torch.optim.AdamW(groups, lr=cfg.lr, betas=(cfg.beta1, cfg.beta2), eps=cfg.eps, foreach=True)


GROUP_SETTINGS = ("weight_decay", "eps", "betas", "lr_mult")


def check_group_settings(optimizer: torch.optim.Optimizer, expected: torch.optim.Optimizer) -> None:
    def norm(v):
        return tuple(v) if isinstance(v, (list, tuple)) else v

    def get_setting(group: dict, key: str):
        val = group.get(key)
        if key == "lr_mult" and val is None:
            return 1.0
        return norm(val)

    if len(optimizer.param_groups) != len(expected.param_groups):
        raise ValueError(
            f"checkpoint has {len(optimizer.param_groups)} optimizer groups, "
            f"but current configuration builds {len(expected.param_groups)}"
        )
    for i, (got, want) in enumerate(zip(optimizer.param_groups, expected.param_groups)):
        for key in GROUP_SETTINGS:
            if get_setting(got, key) != get_setting(want, key):
                raise ValueError(
                    f"optimizer group {i}: checkpoint has {key}={got.get(key)!r} "
                    f"but configuration requests {want.get(key)!r}"
                )


@torch.no_grad()
def update_expert_bias(model: Transformer, counts: torch.Tensor, rate: float) -> None:
    """Auxiliary-loss-free load balancing update: `b_i <- b_i + rate * sign(mean(c) - c_i)`."""
    for block, c in zip(model.moe_blocks, counts):
        block.ffn.expert_bias += rate * torch.sign(c.mean() - c)


def _complete_checkpoints(root: Path | None) -> list[Path]:
    if root is None or not root.exists():
        return []
    return sorted(p for p in root.iterdir() if p.name.startswith("step_") and (p / "DONE").exists())


def _align_optim_param_groups_for_dcp(osd: dict, meta_keys: set[str]) -> list[dict]:
    """Strip non-tensor scalar keys in `osd['param_groups']` absent from `meta_keys` before `dcp.load`
    so checkpoints saved under older PyTorch versions or without optional keys (e.g. `lr_mult`,
    `decoupled_weight_decay`) do not trigger `DefaultLoadPlanner` missing-key errors."""
    saved_defaults: list[dict] = []
    groups = osd.get("param_groups")
    if not isinstance(groups, list):
        return saved_defaults
    trimmed = []
    for idx, g in enumerate(groups):
        defaults_i = dict(g)
        saved_defaults.append(defaults_i)
        prefix = f"optim.param_groups.{idx}."
        has_flattened = any(k.startswith(prefix) for k in meta_keys)
        if not has_flattened:
            trimmed.append(dict(g))
            continue
        g_clean = {}
        for k, v in g.items():
            if k == "params" or f"{prefix}{k}" in meta_keys:
                g_clean[k] = v
        trimmed.append(g_clean)
    osd["param_groups"] = trimmed
    return saved_defaults


def _restore_optim_param_group_defaults(osd: dict, saved_defaults: list[dict]) -> None:
    """Restore PyTorch internal scalar defaults (excluding `lr_mult`, which `check_group_settings`
    validates explicitly with `None -> 1.0`) after `dcp.load`."""
    groups = osd.get("param_groups")
    if not isinstance(groups, list):
        return
    for g, defaults_i in zip(groups, saved_defaults):
        for k, v in defaults_i.items():
            if k not in ("params", "lr_mult") and k not in g:
                g[k] = v
def _remap_state_bias_keys(msd: dict, osd: dict, src: str, dst: str) -> tuple[dict, dict]:
    """Translate legacy `_rope_bias` <-> `_pos_bias` parameter FQNs across model and optimizer state dicts."""
    new_msd = {k.replace(src, dst): v for k, v in msd.items()}
    new_osd = dict(osd)
    if "state" in osd and isinstance(osd["state"], dict):
        new_osd["state"] = {
            (k.replace(src, dst) if isinstance(k, str) else k): v for k, v in osd["state"].items()
        }
    if "param_groups" in osd and isinstance(osd["param_groups"], list):
        groups = []
        for g in osd["param_groups"]:
            g2 = dict(g)
            if "params" in g2 and isinstance(g2["params"], list):
                g2["params"] = [p.replace(src, dst) if isinstance(p, str) else p for p in g2["params"]]
            groups.append(g2)
        new_osd["param_groups"] = groups
    return new_msd, new_osd


class Checkpointer:
    def __init__(
        self,
        run_dir: Path,
        cfg: TrainConfig,
        distributed: bool,
        device: torch.device,
        hf_sync: HFSyncer | None = None,
    ):
        self.root = run_dir / "ckpt"
        self.mirror = Path(cfg.ckpt_mirror) / cfg.run_id if cfg.ckpt_mirror else None
        self.cfg, self.distributed, self.device = cfg, distributed, device
        self.hf_sync = hf_sync
        self._copy: threading.Thread | None = None
        self._copying: Path | None = None

    def latest(self) -> Path | None:
        candidates: list[Path] = []
        for root in (self.root, self.mirror):
            found = _complete_checkpoints(root)
            if found:
                candidates.append(found[-1])
        if not candidates:
            return None
        # Prefer local self.root on equal step numbers, otherwise take the newer checkpoint.
        return max(candidates, key=_step_of)

    def save(self, step: int, model, optimizer, *, local_only: bool = False) -> None:
        path = self.root / f"step_{step:07d}"
        complete = torch.tensor(int(D.rank() == 0 and (path / "DONE").exists()), device=self.device)
        if not D.all_reduce_sum(complete).item():
            staging = self.root / f".step_{step:07d}.incomplete"
            if D.rank() == 0:
                shutil.rmtree(staging, ignore_errors=True)
                staging.mkdir(parents=True)
            D.barrier()
            if self.distributed:
                fresh_optimizer = step == 0 and not optimizer.state
                msd, osd = get_state_dict(model, optimizer)
                if fresh_optimizer:
                    for state in (*optimizer.state.values(), *osd["state"].values()):
                        state["step"].zero_()
                dcp.save({"model": msd, "optim": osd}, checkpoint_id=str(staging))
            else:
                torch.save({"model": model.state_dict(), "optim": optimizer.state_dict()}, staging / "state.pt")
            D.barrier()
            if D.rank() == 0:
                if path.exists():
                    shutil.rmtree(path)
                (staging / "DONE").write_text(str(step))
                os.replace(staging, path)
            D.barrier()
        if local_only:
            return
        if D.rank() == 0:
            due = step % self.cfg.ckpt_mirror_every == 0
            if self.mirror is not None and (due or step == self.cfg.stop_step):
                copying = self._copy is not None and self._copy.is_alive()
                if self.cfg.checkpoint_on_signal and copying:
                    print(f"step {step}: mirror still copying; complete checkpoint retained in {path}", flush=True)
                else:
                    self.wait()
                    self._copying = path
                    self._copy = threading.Thread(
                        target=self._mirror,
                        args=(path,),
                        daemon=self.cfg.checkpoint_on_signal,
                    )
                    self._copy.start()
            busy = {self._copying} if (self._copy is not None and self._copy.is_alive()) else set()
            if self.hf_sync is not None and self.hf_sync.enabled:
                hf_due = step % self.cfg.hf_sync_every == 0 or step == self.cfg.stop_step
                if hf_due:
                    self.hf_sync.sync_checkpoint(path.parent.parent / "ckpt" / path.name, path.parent.parent, step)
                busy.update(self.hf_sync.busy_ckpts)
            for old in _complete_checkpoints(self.root)[: -self.cfg.keep_ckpts]:
                if old not in busy:
                    shutil.rmtree(old, ignore_errors=True)
        D.barrier()

    def _mirror(self, path: Path) -> None:
        assert self.mirror is not None
        dest = self.mirror / path.name
        start = time.time()
        try:
            shutil.rmtree(dest, ignore_errors=True)
            dest.mkdir(parents=True)
            for f in sorted(path.iterdir()):
                if f.is_dir():
                    raise IsADirectoryError(f"unexpected directory {f} in checkpoint")
                if f.name != "DONE":
                    shutil.copyfile(f, dest / f.name)
            (dest / "DONE").write_text(path.name)
            for old in _complete_checkpoints(self.mirror)[:-1]:
                shutil.rmtree(old, ignore_errors=True)
            print(f"mirrored {path.name} to {dest} in {time.time() - start:.0f} s", flush=True)
        except Exception as exc:  # noqa: BLE001 - failed background mirror must not abort training
            print(
                f"mirroring {path.name} to {dest} failed after {time.time() - start:.0f} s: "
                f"{type(exc).__name__}: {exc}",
                flush=True,
            )

    def wait(self) -> None:
        if self._copy is not None:
            self._copy.join()
            self._copy = self._copying = None

    def load(self, path: Path, model, optimizer) -> None:
        if self.distributed:
            msd, osd = get_state_dict(model, optimizer)
            meta_keys = set(dcp.FileSystemReader(str(path)).read_metadata().state_dict_metadata.keys())
            legacy_rope = any("_rope_bias" in k for k in meta_keys) and any("_pos_bias" in k for k in msd)
            if legacy_rope:
                msd, osd = _remap_state_bias_keys(msd, osd, "_pos_bias", "_rope_bias")
            saved_group_defaults = _align_optim_param_groups_for_dcp(osd, meta_keys)
            state = {"model": msd, "optim": osd}
            dcp.load(state, checkpoint_id=str(path))
            _restore_optim_param_group_defaults(state["optim"], saved_group_defaults)
            if legacy_rope:
                state["model"], state["optim"] = _remap_state_bias_keys(
                    state["model"], state["optim"], "_rope_bias", "_pos_bias"
                )
            set_state_dict(model, optimizer, model_state_dict=state["model"], optim_state_dict=state["optim"])
        else:
            state = torch.load(path / "state.pt", map_location=self.device, weights_only=True)
            raw_model = {k.replace("_rope_bias", "_pos_bias"): v for k, v in state["model"].items()}
            model.load_state_dict(raw_model)
            optimizer.load_state_dict(state["optim"])


def save_weights(model, path: Path, distributed: bool) -> None:
    """Save full unsharded model weights and persistent buffers in BF16 for offline probing."""
    if distributed:
        state = get_model_state_dict(model, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
    else:
        state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    if D.rank() == 0:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        torch.save({k: v.to(torch.bfloat16) if v.is_floating_point() else v for k, v in state.items()}, tmp)
        os.replace(tmp, path)
    D.barrier()


class Stats:
    """Periodic health diagnostics (norms, AdamW stalled coordinates, expert similarity, load balance)."""

    def __init__(self, run_dir: Path, log: Log, eps: float, init: torch.Tensor):
        self.dir = run_dir / "norms"
        self.log, self.eps, self.init = log, eps, init

    def rewind(self, step: int) -> None:
        if D.rank() != 0:
            return
        self.dir.mkdir(parents=True, exist_ok=True)
        for f in self.dir.glob("step_*.npy"):
            if _step_of(f) > step:
                f.unlink()
        np.save(self.dir / "step_0000000.npy", self.init.numpy())

    def __call__(self, step: int, model, optimizer, counts: torch.Tensor | None, grads: dict | None) -> None:
        norms = expert_norms(model)
        if D.rank() == 0:
            np.save(self.dir / f"step_{step:07d}.npy", norms.numpy())
        fields: dict = {
            "norms": norm_summary(norms, self.init),
            "modules": module_norms(model),
            "similarity": expert_similarity(model),
            "gate": gate_similarity(model),
            "bias_std": torch.stack([b.ffn.expert_bias for b in model.moe_blocks]).std(dim=1).tolist(),
        }
        opt = optimizer_stats(model, optimizer, self.eps)
        if opt is not None:
            fields["opt"] = opt
        if grads is not None:
            fields["grads"] = grads
        if counts is not None:
            fields["load"] = load_stats(counts)
        self.log("stats", step, **fields)


def run(cfg: TrainConfig) -> dict:
    with Preemption(cfg.checkpoint_on_signal, cfg.mithril_signal_file) as preemption:
        return _run(cfg, preemption)


def _run(cfg: TrainConfig, preemption: Preemption) -> dict:
    distributed, device = setup_process()
    world = D.world()
    cfg.validate(world)
    run_dir = Path(cfg.out_dir) / cfg.run_id
    is_rank0 = D.rank() == 0
    if is_rank0:
        (run_dir / "stacks").mkdir(parents=True, exist_ok=True)
        if cfg.hf_sync_repo or cfg.hf_source_repo:
            boot = bootstrap_run_from_hf(
                run_dir=run_dir,
                method=cfg.method,
                run_id=cfg.run_id,
                seed=cfg.seed,
                stop_step=cfg.stop_step,
                hf_sync_repo=cfg.hf_sync_repo,
                hf_sync_prefix=cfg.hf_sync_prefix,
                hf_sync_branch=cfg.hf_sync_branch,
                hf_source_repo=cfg.hf_source_repo,
                hf_source_prefix=cfg.hf_source_prefix,
                hf_repo_type=cfg.hf_repo_type,
            )
            print(f"[HF-Sync] Bootstrap status: {boot}", file=os.sys.stderr, flush=True)
    D.barrier()
    hf_sync = (
        HFSyncer(
            cfg.hf_sync_repo,
            cfg.run_id,
            prefix=cfg.hf_sync_prefix,
            branch=cfg.hf_sync_branch,
            squash_history=cfg.hf_squash_history,
            repo_type=cfg.hf_repo_type,
        )
        if is_rank0 and cfg.hf_sync_repo
        else None
    )
    preemption.register(run_dir)
    stack_file = open(run_dir / "stacks" / f"rank{D.rank()}.txt", "a")
    faulthandler.register(signal.SIGUSR1, file=stack_file, all_threads=True)
    log = Log(run_dir / "metrics.jsonl")
    prefetch: Prefetcher | None = None

    try:
        model, dtype = build_model(cfg, distributed, device)
        mc = cfg.model_config
        impl, why = resolve_impl(cfg.moe_impl, device, dtype, (mc.n_experts, mc.d_model, mc.expert_ffn_dim))
        for block in model.moe_blocks:
            block.ffn.impl = impl
        stats = Stats(run_dir, log, cfg.effective_expert_eps, expert_norms(model))
        optimizer = build_optimizer(model, cfg)
        ckpt = Checkpointer(run_dir, cfg, distributed, device, hf_sync=hf_sync)
        snapshots = cfg.snapshots
        latest = ckpt.latest()
        start = _step_of(latest) if latest is not None else 0
        if latest is not None:
            ckpt.load(latest, model, optimizer)
            check_group_settings(optimizer, build_optimizer(model, cfg))
        dropped = log.rewind(start)
        stats.rewind(start)
        D.barrier()

        n_micro = cfg.n_micro(world)
        batches = TrainBatches(Path(cfg.data_dir), cfg.seq_len, cfg.micro_batch, n_micro, D.rank(), world, cfg.seed)
        if cfg.expect_25b_perm:
            total_train_toks = len(batches.tokens)
            if not (24_500_000_000 <= total_train_toks <= 27_500_000_000):
                raise ValueError(
                    f"expect_25b_perm requires ~25B FineWeb-Edu train tokens (24.5B..27.5B) so n_rows={batches.n_rows} "
                    f"matches the 20k data permutation, but {cfg.data_dir} has {total_train_toks:,} train tokens"
                )
        prefetch = Prefetcher(batches, start, cfg.stop_step, pin=device.type == "cuda")
        val = ValBatches(Path(cfg.data_dir), cfg.seq_len, cfg.micro_batch, D.rank(), world)
        n_eval, n_mask = val.n_batches(cfg.eval_tokens), val.n_batches(cfg.mask_tokens)
        counts_shape = (len(model.moe_blocks), mc.n_experts)
        aux_layer = model.moe_blocks[0].layer_id
        tokens_per_step = cfg.global_batch * cfg.seq_len

        if D.rank() == 0:
            info = {
                "config": dataclasses.asdict(cfg),
                "effective_expert_eps": cfg.effective_expert_eps,
                "model": dataclasses.asdict(mc),
                "params": param_counts(mc),
                "world": world,
                "n_micro": n_micro,
                "moe_impl": impl,
                "moe_impl_note": why,
                "dtype": str(dtype),
                "torch": torch.__version__,
                "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
                "cuda": torch.version.cuda,
                "nccl": str(torch.cuda.nccl.version()) if device.type == "cuda" else None,
                "package_version": __version__,
                "resumed_from": str(latest) if latest is not None else None,
            }
            (run_dir / "config.json").write_text(json.dumps(info, indent=1))
            log.print(
                f"run {cfg.run_id} (method={cfg.method}): steps {start} to {cfg.stop_step}"
                + (f" from {latest}" if latest else "")
                + f"; {world} x {info['device']}, micro-batch {cfg.micro_batch} x {n_micro}, {dtype}, "
                f"experts {impl} ({why}); {info['params']['total'] / 1e9:.2f}B params, "
                f"{info['params']['active'] / 1e9:.3f}B active; torch {torch.__version__}"
            )
            if dropped:
                log.print(f"dropped {dropped} records logged after step {start}")
        summary: dict = {}

        def stop_if_requested(step: int) -> bool:
            if not preemption.poll(device):
                return False
            log.print(f"preemption requested; saving complete model and optimizer at step {step}")
            ckpt.save(step, model, optimizer, local_only=True)
            checkpoint = ckpt.root / f"step_{step:07d}"
            if D.rank() == 0:
                marker = {
                    "step": step,
                    "checkpoint": str(checkpoint.resolve()),
                    "exit_code": PREEMPTED_EXIT_CODE,
                    "time": time.time(),
                }
                path = run_dir / "preemption.json"
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(marker))
                os.replace(tmp, path)
                log("preempted", step, checkpoint=str(checkpoint), exit_code=PREEMPTED_EXIT_CODE)
                log.print(f"preemption checkpoint complete at {checkpoint}; exiting {PREEMPTED_EXIT_CODE}")
            D.barrier()
            prefetch.close()
            if distributed:
                dist.destroy_process_group()
            if is_rank0 and hf_sync is not None and hf_sync.enabled:
                log.print(f"syncing preemption checkpoint step_{step:07d} to HuggingFace ({cfg.hf_sync_repo})...")
                hf_sync.sync_checkpoint(checkpoint, run_dir, step, blocking=True)
            summary.update(preempted=True, step=step, exit_code=PREEMPTED_EXIT_CODE)
            return True

        def evaluate(step: int, mask: bool) -> dict[str, float]:
            t0 = time.time()
            if mask:
                result = masking_test(model, val, n_mask, device)
                log("mask", step, **result)
                log.print(
                    f"step {step} mask loss {result['loss']:.4f}, lens {result['lens_l1']:.4f}, "
                    f"active routed layers {result['active_routed_layers']}/{len(model.moe_blocks)}"
                )
                summary["mask"] = result
                return {"masking": time.time() - t0}
            loss_v, lens_v = val_losses(model, val, n_eval, device, aux_layer)
            log("eval", step, loss=loss_v, lens_l1=lens_v)
            log.print(f"step {step} val loss {loss_v:.4f}, lens {lens_v:.4f}")
            return {"eval": time.time() - t0}

        if stop_if_requested(start):
            return summary
        if start == 0:
            stats(0, model, optimizer, None, None)
        elif cfg.skip_resume_checks and start < cfg.stop_step:
            log.print(f"skip_resume_checks=True: jumping directly to step {start + 1}")
        else:
            missing = torch.zeros(4, device=device)
            weights = run_dir / "weights" / f"step_{start:07d}.pt"
            if D.rank() == 0:
                missing[0] = float(
                    (start % cfg.stats_every == 0 or start == cfg.stop_step) and not log.has("stats", start)
                )
                missing[1] = float(cfg.mask_at(start) and not log.has("mask", start))
                missing[2] = float(
                    (start % cfg.eval_every == 0 or start == cfg.stop_step) and not log.has("eval", start)
                )
                missing[3] = float(start in snapshots and not weights.exists())
            stats_missing, mask_missing, eval_missing, weights_missing = (
                bool(x) for x in D.all_reduce_sum(missing).tolist()
            )
            if stats_missing:
                stats(start, model, optimizer, None, None)
            if stop_if_requested(start):
                return summary
            if mask_missing:
                evaluate(start, mask=True)
            if stop_if_requested(start):
                return summary
            if eval_missing:
                evaluate(start, mask=False)
            if (
                cfg.verify_20k_loss_tol > 0
                and start == 20_000
                and cfg.model == "5b"
                and cfg.seed == 0
                and cfg.method in TABLE1_20K_VAL_LOSS
            ):
                bad_msg = ""
                if is_rank0:
                    ev_rec = None
                    for line in (run_dir / "metrics.jsonl").read_text().splitlines():
                        rec = json.loads(line)
                        if rec.get("kind") == "eval" and rec.get("step") == 20_000:
                            ev_rec = rec
                    expected_loss = TABLE1_20K_VAL_LOSS[cfg.method]
                    got_loss = float(ev_rec["loss"]) if ev_rec is not None else float("nan")
                    if abs(got_loss - expected_loss) > cfg.verify_20k_loss_tol:
                        bad_msg = (
                            f"step-20k validation loss sanity check failed for {cfg.method}: "
                            f"got {got_loss:.4f}, expected Table 1 {expected_loss:.4f} "
                            f"(tol={cfg.verify_20k_loss_tol:.4f}). Check checkpoint and val_000.bin!"
                        )
                bad_flag = D.all_reduce_sum(torch.tensor(int(bool(bad_msg)), device=device)).item()
                if bad_flag:
                    raise RuntimeError(bad_msg or f"step-20k validation loss sanity check failed for {cfg.method}")
            if stop_if_requested(start):
                return summary
            if weights_missing:
                save_weights(model, weights, distributed)
                if hf_sync is not None and hf_sync.enabled:
                    hf_sync.sync_file(weights, f"weights/{weights.name}", f"[{cfg.run_id}] weights {weights.name}")
            if stop_if_requested(start):
                return summary
            if stats_missing or mask_missing or eval_missing:
                log.print(f"redid records missing at step {start}")

        if start >= cfg.stop_step:
            log.print(f"checkpoint at step {start} already meets or exceeds stop_step={cfg.stop_step}; nothing to train")
            prefetch.close()
            if distributed:
                dist.destroy_process_group()
            return summary

        model.train()
        began = time.time()
        last = {"time": began, "step": start}
        data_wait = 0.0
        for step in range(start, cfg.stop_step):
            if stop_if_requested(step):
                return summary
            done = step + 1
            lr = cfg.lr_at(step)
            for group in optimizer.param_groups:
                group["lr"] = lr * group.get("lr_mult", 1.0)
            lam = cfg.llal_at(step)
            counts = torch.zeros(counts_shape, device=device)
            loss_sum = torch.zeros((), device=device)
            aux_sum = torch.zeros((), device=device)
            for micro in range(n_micro):
                if distributed and hasattr(model, "set_requires_gradient_sync"):
                    model.set_requires_gradient_sync(micro == n_micro - 1)
                t0 = time.time()
                b = prefetch.get(step, micro).to(device)
                data_wait += time.time() - t0
                loss, aux = model(b.inputs, b.targets, b.loss_mask, aux_layer if lam > 0 else None)
                total = loss if aux is None else loss + lam * aux
                (total / n_micro).backward()
                counts += torch.stack([block.ffn.last_counts for block in model.moe_blocks])
                loss_sum += loss.detach()
                if aux is not None:
                    aux_sum += aux.detach()

            stats_step = done % cfg.stats_every == 0 or done == cfg.stop_step
            grads = grad_stats(model) if stats_step else None
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            if isinstance(grad_norm, DTensor):
                grad_norm = grad_norm.full_tensor()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            D.all_reduce_sum(counts)
            update_expert_bias(model, counts, cfg.bias_update_rate)
            if stop_if_requested(done):
                return summary
            if done == start + 1:
                msg = "first step took"
                if device.type == "cuda":
                    torch.cuda.synchronize()
                    msg = (
                        f"peak memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GB allocated, "
                        f"{torch.cuda.max_memory_reserved() / 2**30:.1f} GB reserved; first step took"
                    )
                log.print(f"{msg} {time.time() - began:.1f} s")

            if done % cfg.log_every == 0 or done == cfg.stop_step:
                reduced = D.all_reduce_sum(torch.stack([loss_sum, aux_sum])) / (n_micro * world)
                loss_v, aux_v = reduced.tolist()
                gnorm = float(grad_norm)
                if not (np.isfinite(loss_v) and np.isfinite(gnorm)):
                    raise FloatingPointError(f"step {done}: loss {loss_v}, grad norm {gnorm}")
                now = time.time()
                steps = done - last["step"]
                step_s = max(now - last["time"], 1e-9) / steps
                load = load_stats(counts)
                fields: dict = {
                    "loss": loss_v,
                    "lr": lr,
                    "grad_norm": gnorm,
                    "tokens_per_s": tokens_per_step / step_s,
                    "step_s": step_s,
                    "data_wait_s": data_wait / steps,
                    "max_vio_first": load["max_vio"][0],
                    "max_vio_mean": float(np.mean(load["max_vio"])),
                }
                if lam > 0:
                    fields.update(aux_loss=aux_v, llal_lambda=lam)
                if device.type == "cuda":
                    fields["mem_gb"] = torch.cuda.max_memory_allocated() / 2**30
                    fields["mem_reserved_gb"] = torch.cuda.max_memory_reserved() / 2**30
                log("train", done, **fields)
                log.print(
                    f"step {done} loss {loss_v:.4f}"
                    + (f" aux {aux_v:.4f}" if lam > 0 else "")
                    + f" lr {lr:.2e} gnorm {gnorm:.3f} {fields['tokens_per_s'] / 1e3:.1f}k tok/s {step_s:.2f} s/step"
                    f" (data wait {fields['data_wait_s']:.3f} s)"
                )
                last = {"time": now, "step": done}
                data_wait = 0.0

            spent: dict[str, float] = {}
            if stats_step:
                t0 = time.time()
                stats(done, model, optimizer, counts, grads)
                spent["stats"] = time.time() - t0
                if stop_if_requested(done):
                    return summary
            if cfg.mask_at(done):
                spent.update(evaluate(done, mask=True))
                if stop_if_requested(done):
                    return summary
            if done % cfg.eval_every == 0 or done == cfg.stop_step:
                spent.update(evaluate(done, mask=False))
                if hf_sync is not None and hf_sync.enabled and done % cfg.hf_sync_every != 0 and done != cfg.stop_step:
                    hf_sync.sync_telemetry(run_dir, done)
                if stop_if_requested(done):
                    return summary
            if done in snapshots:
                t0 = time.time()
                weights = run_dir / "weights" / f"step_{done:07d}.pt"
                save_weights(model, weights, distributed)
                if hf_sync is not None and hf_sync.enabled:
                    hf_sync.sync_file(weights, f"weights/{weights.name}", f"[{cfg.run_id}] weights {weights.name}")
                spent["weights"] = time.time() - t0
                if stop_if_requested(done):
                    return summary
            if done % cfg.ckpt_every == 0 or (done == cfg.stop_step and cfg.ckpt_at_stop):
                t0 = time.time()
                ckpt.save(done, model, optimizer)
                spent["checkpoint"] = time.time() - t0
                if stop_if_requested(done):
                    return summary
            if spent:
                log.print(f"step {done} paused for " + ", ".join(f"{k} {v:.1f} s" for k, v in spent.items()))
                last = {"time": time.time(), "step": done}
                data_wait = 0.0

        if stop_if_requested(cfg.stop_step):
            return summary
        prefetch.close()
        if not cfg.checkpoint_on_signal:
            ckpt.wait()
        if distributed:
            dist.destroy_process_group()
        if hf_sync is not None:
            hf_sync.wait()
        return summary
    finally:
        if prefetch is not None:
            prefetch.close()
        faulthandler.unregister(signal.SIGUSR1)
        stack_file.close()


@record
def main(argv: list[str] | None = None) -> None:
    faulthandler.enable()
    warnings.filterwarnings("ignore", message="TypedStorage is deprecated")
    result = run(parse_train_config(argv))
    if result.get("preempted"):
        raise SystemExit(PREEMPTED_EXIT_CODE)


if __name__ == "__main__":
    main()
