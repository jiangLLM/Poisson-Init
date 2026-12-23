"""Model presets, training configuration, and paper methods.

`PRESETS["5b"]` matches Table 5 of "Poisson-Kernel Attention Initialization for Sparse MoE Pretraining"
(arXiv:2612.12933): 32 blocks (Block 0 dense SwiGLU, Blocks 1-31 fine-grained MoE with 512 routed experts,
top-8 sigmoid routing, auxiliary-loss-free bias balancing, route scale 2.5, plus 1 shared expert) and
16-head decoupled MLA (`d_model=768`, `d_nope=64`, `d_rope=32`, `d_v=96`, `kv_lora_rank=256`), totaling
4.89B parameters (0.244B active non-embedding parameters per token).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 50304
    d_model: int = 768
    n_layers: int = 32
    n_dense_layers: int = 1
    dense_ffn_dim: int = 3072
    n_heads: int = 16
    kv_lora_rank: int = 256
    qk_nope_dim: int = 64
    qk_rope_dim: int = 32
    # Equal to qk_nope_dim + qk_rope_dim so scaled_dot_product_attention can use FlashAttention.
    v_head_dim: int = 96
    n_experts: int = 512
    top_k: int = 8
    expert_ffn_dim: int = 128
    n_shared_experts: int = 1
    route_scale: float = 2.5
    max_seq_len: int = 4096
    rope_theta: float = 10000.0
    norm_eps: float = 1e-6
    init_std: float = 0.02
    # ShortConv baseline: Blocks 1..ffn_conv_blocks add a residual depthwise causal convolution over
    # the `ffn_conv_kernel` strictly preceding positions to normalized MoE inputs (0 disables).
    ffn_conv_blocks: int = 0
    ffn_conv_kernel: int = 3
    ffn_conv_std: float = 0.1
    # PosChannel baseline: Blocks 0..pos_channel_blocks-1 add the rotary projections of a fixed random
    # vector of norm `pos_channel_scale * sqrt(d_model)` to pre-rotation queries and keys (0 disables).
    pos_channel_blocks: int = 0
    pos_channel_scale: float = 0.5
    # Pre-rotation RoPE biases: enabled across all blocks when `pos_bias=True`, or across
    # Blocks 0..pos_bias_blocks-1 when `pos_bias_blocks > 0`.
    # `pos_bias_init` choices:
    #   - "poisson": Algorithm 1 half-plane Poisson kernel across all heads
    #   - "cauchy": Shifted complex-pole Frullani kernel (beta = 1/pi, omega = 1) across all heads
    #   - "offsets": First `local_heads` heads rotated to integer lookbacks 1..local_heads at `local_amp`
    #   - "ladder": Hard low-pass plane cutoffs across `local_heads` (all heads when 0) at `local_amp`
    #   - "random": Zero query bias and Normal(0, pos_bias_std^2) key bias
    pos_bias: bool = False
    pos_bias_blocks: int = 0
    pos_bias_init: str = "poisson"
    pos_bias_std: float = 0.5
    local_heads: int = 0
    local_amp: float = 12.0
    local_zero_out: bool = False
    # Variance-preserving output projection rescaling: multiply each head's slice of W_o at step 0
    # by gamma_h = min(1, sqrt(N_h / N_u)) evaluated at mid-context t_mid = floor(T / 2) + 1.
    wo_isometric: bool = False


PRESETS: dict[str, ModelConfig] = {
    "5b": ModelConfig(),
    # 5B architecture with 64 routed experts per MoE block (~0.78B total parameters) for single-node/single-GPU sweeps.
    "mid": ModelConfig(n_experts=64),
    "smoke": ModelConfig(
        d_model=256,
        n_layers=6,
        dense_ffn_dim=1024,
        n_heads=4,
        kv_lora_rank=64,
        qk_nope_dim=32,
        qk_rope_dim=16,
        v_head_dim=48,
        n_experts=64,
        expert_ffn_dim=64,
        max_seq_len=1024,
    ),
    "tiny": ModelConfig(
        d_model=64,
        n_layers=4,
        dense_ffn_dim=128,
        n_heads=2,
        kv_lora_rank=32,
        qk_nope_dim=16,
        qk_rope_dim=16,
        v_head_dim=32,
        n_experts=16,
        top_k=4,
        expert_ffn_dim=32,
        max_seq_len=128,
    ),
}


# Table 1 main 20k-step methods (5B sparse MoE, standard AdamW eps = 1e-8, global_batch = 64).
TABLE1_METHODS: tuple[str, ...] = ("base", "shortconv", "llal", "poschannel", "poisson")

# Table 2 structured attention priors (evaluated at 6k steps).
TABLE2_METHODS: tuple[str, ...] = ("base", "local-shallow", "local", "frequency-ladder", "cauchy", "poisson")

# Table 4 20k-step AdamW epsilon and W_o rescaling ablations.
TABLE4_METHODS: tuple[str, ...] = (
    "base",
    "poisson",
    "poisson-scaled-eps",
    "poisson-scaled-eps-zero-wo",
    "poisson-zero-wo",
)


METHODS: dict[str, dict[str, object]] = {
    # --- Table 1: Main 20k-step Pretraining Methods ---
    "base": {},
    "shortconv": {
        "ffn_conv_blocks": 19,
        "ffn_conv_kernel": 3,
    },
    "llal": {
        "llal_lambda": 0.1,
        "llal_steps": 4_000,
    },
    "poschannel": {
        "pos_channel_blocks": 20,
    },
    "poisson": {
        "pos_bias": True,
        "pos_bias_init": "poisson",
        "wo_isometric": True,
        "pos_bias_lr_mult": 1.0,
    },
    # --- Table 2: Structured Attention Initialization Priors (6k comparison) ---
    "local-shallow": {
        "pos_bias": False,
        "pos_bias_blocks": 20,
        "pos_bias_init": "offsets",
        "local_heads": 0,
        "local_amp": 12.0,
        "local_zero_out": True,
        "pos_bias_lr_mult": 1.0,
    },
    "local": {
        "pos_bias": True,
        "pos_bias_init": "offsets",
        "local_heads": 0,
        "local_amp": 12.0,
        "local_zero_out": True,
        "pos_bias_lr_mult": 1.0,
    },
    "frequency-ladder": {
        "pos_bias": True,
        "pos_bias_init": "ladder",
        "local_heads": 0,
        "local_amp": 12.0,
        "local_zero_out": True,
        "pos_bias_lr_mult": 1.0,
    },
    "cauchy": {
        "pos_bias": True,
        "pos_bias_init": "cauchy",
        "wo_isometric": True,
        "pos_bias_lr_mult": 1.0,
    },
    # --- Table 4: AdamW Expert Epsilon & Output-Projection Rescaling Ablations ---
    "poisson-scaled-eps": {
        "pos_bias": True,
        "pos_bias_init": "poisson",
        "wo_isometric": True,
        "pos_bias_lr_mult": 1.0,
        "scale_expert_eps": True,
    },
    "poisson-scaled-eps-zero-wo": {
        "pos_bias": True,
        "pos_bias_init": "poisson",
        "local_zero_out": True,
        "pos_bias_lr_mult": 1.0,
        "scale_expert_eps": True,
    },
    "poisson-zero-wo": {
        "pos_bias": True,
        "pos_bias_init": "poisson",
        "local_zero_out": True,
        "pos_bias_lr_mult": 1.0,
    },
}

_ALL_METHOD_KEYS: frozenset[str] = frozenset().union(*(m.keys() for m in METHODS.values()))

METHOD_ALIASES: dict[str, str] = {
    "conv": "shortconv",
    "poschan": "poschannel",
    "ladder": "frequency-ladder",
}


def resolve_method_name(name: str) -> str:
    canonical = METHOD_ALIASES.get(name, name)
    if canonical not in METHODS:
        raise ValueError(f"unknown method {name!r}; choose from {sorted(METHODS)}")
    return canonical


@dataclass
class TrainConfig:
    method: str = "poisson"
    model: str = "5b"
    run_id: str = ""
    out_dir: str = "runs"
    data_dir: str = "data/fineweb_edu"
    seed: int = 0
    seq_len: int = 4096
    # Paper 5B schedule: 64 sequences x 4096 tokens = 262,144 (~0.26M) tokens/step.
    global_batch: int = 64
    micro_batch: int = 8
    total_steps: int = 90_000
    stop_step: int = 20_000
    warmup_steps: int = 2_000
    lr: float = 6e-4
    min_lr_ratio: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    expert_eps: float | None = None
    # Scale routed-expert AdamW eps by route_scale / sqrt(top_k * n_experts) (~3.91e-10 on 5B).
    scale_expert_eps: bool = False
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    bias_update_rate: float = 1e-3
    llal_lambda: float = 0.0
    llal_steps: int = 4_000
    ffn_conv_blocks: int = 0
    ffn_conv_kernel: int = 3
    pos_channel_blocks: int = 0
    pos_bias: bool = False
    pos_bias_blocks: int = 0
    pos_bias_init: str = "poisson"
    pos_bias_std: float = 0.5
    local_heads: int = 0
    local_amp: float = 12.0
    local_zero_out: bool = False
    wo_isometric: bool = False
    pos_bias_lr_mult: float = 1.0
    # "auto" picks grouped GEMM on CUDA/supported dtypes and falls back to reference loop otherwise.
    moe_impl: str = "auto"
    param_dtype: str = "auto"
    activation_checkpointing: bool = True
    activation_checkpoint_stride: int = 1
    log_every: int = 10
    stats_every: int = 250
    eval_every: int = 1_000
    eval_tokens: int = 4_194_304
    mask_every: int = 2_500
    mask_steps: str = "500,1000,2000"
    mask_tokens: int = 2_097_152
    ckpt_every: int = 1_000
    ckpt_at_stop: bool = True
    checkpoint_on_signal: bool = False
    keep_ckpts: int = 2
    ckpt_mirror: str = ""
    ckpt_mirror_every: int = 5_000
    hf_source_repo: str = ""
    hf_source_prefix: str = ""
    hf_sync_repo: str = ""
    hf_sync_prefix: str = "resume90k"
    hf_sync_branch: str = "auto"
    hf_squash_history: bool = True
    hf_repo_type: str = "dataset"
    hf_sync_every: int = 2_500
    mithril_signal_file: str = "/opt/mithril/MITHRIL_SIGNAL.yml"
    verify_20k_loss_tol: float = 0.0
    expect_25b_perm: bool = False
    skip_resume_checks: bool = False
    snapshot_steps: str = "500,1000,2000,4000,6000,10000,15000,20000"

    def __post_init__(self) -> None:
        self.method = resolve_method_name(self.method)
        if not self.run_id:
            self.run_id = f"{self.method}-s{self.seed}"

    @property
    def model_config(self) -> ModelConfig:
        if self.model not in PRESETS:
            raise ValueError(f"unknown model preset {self.model!r}; choose from {sorted(PRESETS)}")
        base = PRESETS[self.model]
        if self.local_heads > 0:
            heads = self.local_heads
        elif self.pos_bias_init == "ladder":
            heads = base.n_heads
        else:
            heads = max(1, base.n_heads // 4)
        return dataclasses.replace(
            base,
            ffn_conv_blocks=self.ffn_conv_blocks,
            ffn_conv_kernel=self.ffn_conv_kernel,
            pos_channel_blocks=self.pos_channel_blocks,
            pos_bias=self.pos_bias,
            pos_bias_blocks=self.pos_bias_blocks,
            pos_bias_init=self.pos_bias_init,
            pos_bias_std=self.pos_bias_std,
            local_heads=heads,
            local_amp=self.local_amp,
            local_zero_out=self.local_zero_out,
            wo_isometric=self.wo_isometric,
        )

    @property
    def effective_expert_eps(self) -> float:
        """AdamW epsilon for routed experts: `--expert-eps` if set, else `eps * route_scale / sqrt(top_k * n_experts)`
        when `scale_expert_eps=True`, else `eps`."""
        if self.expert_eps is not None:
            return self.expert_eps
        if self.scale_expert_eps:
            cfg = self.model_config
            return self.eps * cfg.route_scale / math.sqrt(cfg.top_k * cfg.n_experts)
        return self.eps

    @property
    def snapshots(self) -> set[int]:
        return _steps(self.snapshot_steps)

    def mask_at(self, step: int) -> bool:
        return step % self.mask_every == 0 or step in _steps(self.mask_steps) or step == self.stop_step

    def validate(self, world: int) -> None:
        if world < 1:
            raise ValueError(f"world size must be >= 1, got {world}")
        cfg = self.model_config
        if self.seq_len < 1 or self.seq_len > cfg.max_seq_len:
            raise ValueError(f"seq_len must be in [1, {cfg.max_seq_len}], got {self.seq_len}")
        if self.micro_batch < 1 or self.global_batch < 1:
            raise ValueError(
                f"global_batch ({self.global_batch}) and micro_batch ({self.micro_batch}) must both be >= 1"
            )
        if self.global_batch % (self.micro_batch * world):
            raise ValueError(
                f"global_batch {self.global_batch} is not a multiple of "
                f"micro_batch * world ({self.micro_batch} * {world} = {self.micro_batch * world})"
            )
        if cfg.n_experts % world:
            raise ValueError(f"n_experts {cfg.n_experts} is not a multiple of the world size {world}")
        if self.total_steps < 1 or self.stop_step < 1 or self.warmup_steps < 0:
            raise ValueError(
                f"need total_steps >= 1, stop_step >= 1, and warmup_steps >= 0; "
                f"got total_steps={self.total_steps}, stop_step={self.stop_step}, warmup_steps={self.warmup_steps}"
            )
        if self.lr <= 0 or not (0.0 <= self.min_lr_ratio <= 1.0):
            raise ValueError(f"need lr > 0 and min_lr_ratio in [0, 1], got lr={self.lr}, min_lr_ratio={self.min_lr_ratio}")
        if self.keep_ckpts < 1:
            raise ValueError(f"keep_ckpts must be >= 1, got {self.keep_ckpts}")
        if self.eval_tokens < 1 or self.mask_tokens < 1:
            raise ValueError(f"eval_tokens ({self.eval_tokens}) and mask_tokens ({self.mask_tokens}) must be >= 1")
        for interval_name in (
            "activation_checkpoint_stride",
            "log_every",
            "stats_every",
            "eval_every",
            "mask_every",
            "ckpt_every",
            "ckpt_mirror_every",
            "hf_sync_every",
        ):
            val = getattr(self, interval_name)
            if val < 1:
                raise ValueError(f"{interval_name} must be >= 1, got {val}")
        if self.moe_impl not in ("auto", "grouped", "loop"):
            raise ValueError(f"unknown moe_impl {self.moe_impl!r}; choose from 'auto', 'grouped', or 'loop'")
        if self.param_dtype not in ("auto", "bf16", "fp32"):
            raise ValueError(f"unknown param_dtype {self.param_dtype!r}; choose from 'auto', 'bf16', or 'fp32'")
        if self.hf_repo_type not in ("dataset", "model"):
            raise ValueError(f"unknown hf_repo_type {self.hf_repo_type!r}; choose from 'dataset' or 'model'")
        if self.verify_20k_loss_tol < 0:
            raise ValueError(f"verify_20k_loss_tol must be >= 0, got {self.verify_20k_loss_tol}")
        if self.method not in METHODS:
            raise ValueError(f"unknown method {self.method!r}; choose from {sorted(METHODS)}")
        for name in ("snapshot_steps", "mask_steps"):
            if any(s <= 0 for s in _steps(getattr(self, name))):
                raise ValueError(f"{name} must be positive, got {getattr(self, name)!r}")
        if not 0 <= self.ffn_conv_blocks < cfg.n_layers or self.ffn_conv_kernel < 1:
            raise ValueError(f"ffn_conv_blocks must be in [0, {cfg.n_layers}) and ffn_conv_kernel >= 1")
        if not 0 <= self.pos_channel_blocks <= cfg.n_layers:
            raise ValueError(f"pos_channel_blocks must be in [0, {cfg.n_layers}]")
        has_pos_bias = self.pos_bias or self.pos_bias_blocks > 0
        if not 0 <= self.pos_bias_blocks <= cfg.n_layers:
            raise ValueError(f"pos_bias_blocks must be in [0, {cfg.n_layers}], got {self.pos_bias_blocks}")
        if self.pos_bias_init not in ("poisson", "cauchy", "offsets", "ladder", "random"):
            raise ValueError(f"unknown pos_bias_init {self.pos_bias_init!r}")
        if self.eps <= 0 or (self.expert_eps is not None and self.expert_eps <= 0):
            raise ValueError("eps and expert_eps must be positive")
        if not has_pos_bias and (self.local_zero_out or self.wo_isometric):
            raise ValueError("local_zero_out and wo_isometric require pos_bias or pos_bias_blocks > 0")
        if (self.local_zero_out or self.wo_isometric) and self.pos_bias_init == "random":
            raise ValueError("local_zero_out and wo_isometric require structured pos_bias_init")
        if self.local_zero_out and self.wo_isometric:
            raise ValueError("choose at most one of local_zero_out and wo_isometric")
        if has_pos_bias and self.pos_bias_init in ("offsets", "ladder") and not (
            0 <= self.local_heads <= cfg.n_heads and self.local_amp > 0
        ):
            raise ValueError(f"need 0 <= local_heads <= {cfg.n_heads} and local_amp > 0")
        if self.pos_bias_lr_mult <= 0 or self.pos_bias_std <= 0:
            raise ValueError("need pos_bias_lr_mult > 0 and pos_bias_std > 0")

    def n_micro(self, world: int) -> int:
        return self.global_batch // (self.micro_batch * world)

    def lr_at(self, step: int) -> float:
        if step < self.warmup_steps:
            return self.lr * (step + 1) / self.warmup_steps
        progress = min(1.0, (step - self.warmup_steps) / max(1, self.total_steps - self.warmup_steps))
        floor = self.lr * self.min_lr_ratio
        return floor + (self.lr - floor) * 0.5 * (1.0 + math.cos(math.pi * progress))

    def llal_at(self, step: int) -> float:
        if self.llal_lambda <= 0 or step >= self.llal_steps:
            return 0.0
        return self.llal_lambda * (1.0 - step / self.llal_steps)


def _steps(spec: str) -> set[int]:
    return {int(s) for s in spec.split(",") if s.strip()}


def _adapt_preset_bounds(merged: dict[str, object], explicit_keys: set[str]) -> None:
    """Adapt default `seq_len` and 32-layer shallow block counts proportionally on smaller presets
    (`smoke`, `tiny`) when the user did not explicitly specify those flags."""
    model_name = str(merged.get("model", TrainConfig.model))
    if model_name not in PRESETS:
        return
    preset = PRESETS[model_name]
    if "seq_len" not in explicit_keys and int(merged.get("seq_len", TrainConfig.seq_len)) > preset.max_seq_len:
        merged["seq_len"] = preset.max_seq_len

    n_layers = preset.n_layers
    if n_layers >= 32:
        return
    if "ffn_conv_blocks" not in explicit_keys and int(merged.get("ffn_conv_blocks", 0)) >= n_layers:
        raw = int(merged["ffn_conv_blocks"])
        merged["ffn_conv_blocks"] = min(n_layers - 1, max(1, round(raw * n_layers / 32)))
    for key in ("pos_channel_blocks", "pos_bias_blocks"):
        if key not in explicit_keys and int(merged.get(key, 0)) > n_layers:
            raw = int(merged[key])
            merged[key] = min(n_layers, max(1, round(raw * n_layers / 32)))


_FLAG_TYPES = {"int": int, "float": float, "str": str, "bool": bool, "float | None": float}

_FIELD_HELP: dict[str, str] = {
    "method": f"Method preset: {sorted(METHODS)} (default: poisson)",
    "model": f"Model architecture preset: {sorted(PRESETS)} (default: 5b)",
    "run_id": "Run directory name under --out-dir (default: <method>-s<seed>)",
    "out_dir": "Parent directory for run outputs and checkpoints (default: runs)",
    "data_dir": "Token shard directory containing meta.json (default: data/fineweb_edu)",
    "seed": "Random seed for initialization and data permutation (default: 0)",
    "seq_len": "Training sequence length T (default: 4096 on 5b/mid, max_seq_len on smoke/tiny)",
    "global_batch": "Global batch size in sequences across all ranks (default: 64)",
    "micro_batch": "Per-rank micro-batch size in sequences (default: 8)",
    "total_steps": "Cosine LR decay horizon in steps (default: 90000)",
    "stop_step": "Step at which to stop pretraining (default: 20000)",
    "warmup_steps": "Linear LR warmup steps (default: 2000)",
    "lr": "Peak AdamW learning rate (default: 6e-4)",
    "eps": "AdamW epsilon (default: 1e-8)",
    "scale_expert_eps": "Scale routed-expert AdamW eps by route_scale / sqrt(top_k * n_experts)",
    "moe_impl": "Routed-expert kernel: auto | grouped | loop (default: auto)",
    "param_dtype": "Compute parameter dtype: auto | bf16 | fp32 (default: auto)",
    "activation_checkpoint_stride": "Checkpoint every N-th block when activation_checkpointing=True (1=all, 3=11/32 lossless speedup)",
    "pos_bias_init": "Pre-rotation RoPE bias initializer: poisson | cauchy | offsets | ladder | random",
    "wo_isometric": "Apply variance-preserving per-head W_o rescaling gamma_h (Algorithm 1)",
    "local_zero_out": "Zero initialized heads' W_o slices at step 0 (ablation control)",
    "hf_source_repo": "Optional HuggingFace repo holding initial 20k FSDP2 checkpoints to resume from",
    "hf_source_prefix": "Optional source run directory prefix inside --hf-source-repo",
    "hf_sync_repo": "Optional HuggingFace repo for periodic Spot-safe checkpoint and telemetry uploads",
    "hf_sync_prefix": "Subdirectory prefix inside --hf-sync-repo (default: resume90k)",
    "hf_sync_branch": "Branch inside --hf-sync-repo ('auto' uses per-run 'sync-<run_id>' branch; default: auto)",
    "hf_squash_history": "Squash remote sync branch Git LFS history after pruning old checkpoints (default: True)",
    "hf_repo_type": "HuggingFace repository type for source/sync repos: dataset | model (default: dataset)",
    "hf_sync_every": "Step interval for uploading rolling checkpoints to --hf-sync-repo (default: 2500)",
    "mithril_signal_file": "Path to Mithril Spot preemption YAML notice (default: /opt/mithril/MITHRIL_SIGNAL.yml)",
    "verify_20k_loss_tol": "If > 0, assert resumed step-20k 5B validation loss matches Table 1 within tolerance",
    "expect_25b_perm": "Require 25B-token FineWeb-Edu shard window (~24.5B-27.5B tokens) for permutation parity",
    "skip_resume_checks": "Skip startup stats/eval/snapshot backfill checks when resuming before stop_step",
}


def build_train_config(method: str = "poisson", **overrides: object) -> TrainConfig:
    """Construct a `TrainConfig` from a named paper method plus keyword overrides."""
    canonical = resolve_method_name(method)
    merged: dict[str, object] = {**METHODS[canonical], "method": canonical, **overrides}
    _adapt_preset_bounds(merged, set(overrides))
    return TrainConfig(**merged)


def parse_train_config(argv: list[str] | None = None) -> TrainConfig:
    """Resolve `TrainConfig` from defaults -> `--config JSON` -> `--method` preset -> CLI flags."""
    parser = argparse.ArgumentParser(
        description="Pretrain the 5B sparse MoE with Poisson Init or any Table 1 / ablation baseline."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional JSON config file (e.g. configs/table1/poisson.json); CLI flags override JSON fields.",
    )
    parser.add_argument(
        "--arm",
        dest="method",
        default=argparse.SUPPRESS,
        help=argparse.SUPPRESS,
    )
    for f in dataclasses.fields(TrainConfig):
        flag = "--" + f.name.replace("_", "-")
        kind = _FLAG_TYPES[f.type]
        help_msg = _FIELD_HELP.get(f.name, f"{f.name} (default: {f.default!r})")
        if kind is bool:
            parser.add_argument(flag, action=argparse.BooleanOptionalAction, default=argparse.SUPPRESS, help=help_msg)
        else:
            parser.add_argument(flag, type=kind, default=argparse.SUPPRESS, help=help_msg)

    given = vars(parser.parse_args(argv))
    config_path: Path | None = given.pop("config", None)
    from_file: dict[str, object] = {}
    if config_path is not None:
        try:
            raw = json.loads(config_path.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            parser.error(f"failed to load --config {config_path}: {exc}")
        if not isinstance(raw, dict):
            parser.error(f"--config {config_path} must contain a JSON object")
        valid_fields = {f.name for f in dataclasses.fields(TrainConfig)}
        unknown = sorted(set(raw) - valid_fields)
        if unknown:
            parser.error(f"unknown keys in {config_path}: {unknown}")
        from_file = dict(raw)

    raw_method = str(given.get("method", from_file.get("method", TrainConfig.method)))
    try:
        method = resolve_method_name(raw_method)
    except ValueError as exc:
        parser.error(str(exc))

    # If --method on CLI overrides a different method in --config JSON, clear the JSON's method-specific
    # fields so `--config .../poisson.json --method base` cleanly switches to `base`.
    if "method" in given and "method" in from_file:
        try:
            file_method = resolve_method_name(str(from_file["method"]))
        except ValueError:
            file_method = ""
        if file_method != method:
            for k in _ALL_METHOD_KEYS:
                from_file.pop(k, None)
            merged: dict[str, object] = {**from_file, **METHODS[method], **given, "method": method}
        else:
            merged = {**METHODS[method], **from_file, **given, "method": method}
    else:
        merged = {**METHODS[method], **from_file, **given, "method": method}

    model_overridden = "model" in given and "model" in from_file and given["model"] != from_file["model"]
    explicit = set(given) if model_overridden else (set(from_file) | set(given))
    _adapt_preset_bounds(merged, explicit)
    return TrainConfig(**merged)
