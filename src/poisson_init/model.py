"""Decoder-only sparse MoE Transformer with Multi-Head Latent Attention (MLA).

Each block applies pre-norm MLA followed by either a dense SwiGLU (Blocks `< n_dense_layers`)
or a fine-grained MoE sublayer (Blocks `>= n_dense_layers`). Routed experts use independent sigmoid
gates, auxiliary-loss-free per-expert bias balancing, and top-k renormalization plus a shared expert:

    y = shared(x) + route_scale * sum_{i in topk} (s_i / sum_{j in topk} s_j) * expert_i(x)
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.tensor import DTensor, Shard
from torch.utils.checkpoint import checkpoint

from .config import ModelConfig
from .experts import expert_swiglu
from .kernel import apply_rope, rescale_wo_heads_, rope_tables, structured_rotary_biases, wo_variance_scales

LOSS_CHUNK = 8192


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return xf.type_as(x) * self.weight


def _attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Causal attention with `[batch, seq, heads, dim]` input and output."""
    y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True)
    return y.transpose(1, 2)


class MLA(nn.Module):
    """Decoupled Multi-Head Latent Attention: low-rank compressed KV latent plus a shared RoPE key."""

    def __init__(self, cfg: ModelConfig, pos_channel: bool = False, pos_bias: bool = False):
        super().__init__()
        d, h = cfg.d_model, cfg.n_heads
        self.h = h
        self.dn = cfg.qk_nope_dim
        self.dr = cfg.qk_rope_dim
        self.dv = cfg.v_head_dim
        self.r = cfg.kv_lora_rank

        self.wq = nn.Linear(d, h * (self.dn + self.dr), bias=False)
        self.wkv_a = nn.Linear(d, self.r + self.dr, bias=False)
        self.kv_norm = RMSNorm(self.r, cfg.norm_eps)
        self.wkv_b = nn.Linear(self.r, h * (self.dn + self.dv), bias=False)
        self.wo = nn.Linear(h * self.dv, d, bias=False)

        if pos_channel:
            self.register_buffer("pos_c", torch.empty(d))
        else:
            self.pos_c = None

        if pos_bias:
            self.q_pos_bias = nn.Parameter(torch.empty(h * self.dr))
            self.k_pos_bias = nn.Parameter(torch.empty(self.dr))
        else:
            self.q_pos_bias = None
            self.k_pos_bias = None

    def rope_offsets(self, dtype: torch.dtype, biases: bool = True) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Pre-rotation offsets added in float32 to every token's rotary query `[heads, d_rope]`
        and shared rotary key `[d_rope]`."""
        q_off = k_off = None
        if self.pos_c is not None:
            v = self.pos_c.to(dtype)
            q_off = self.wq(v).view(self.h, self.dn + self.dr)[:, self.dn :].float()
            k_off = self.wkv_a(v)[self.r :].float()
        if biases and self.q_pos_bias is not None:
            qb = self.q_pos_bias.float().view(self.h, self.dr)
            kb = self.k_pos_bias.float()
            q_off = qb if q_off is None else q_off + qb
            k_off = kb if k_off is None else k_off + kb
        return q_off, k_off

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        q_nope, q_rope = self.wq(x).view(b, t, self.h, self.dn + self.dr).split([self.dn, self.dr], dim=-1)
        latent, k_rope = self.wkv_a(x).split([self.r, self.dr], dim=-1)
        q_off, k_off = self.rope_offsets(x.dtype)
        if q_off is not None:
            # Sum pre-rotation biases in float32 before RoPE, then cast back once for FlashAttention/SDPA.
            q_rope, k_rope = q_rope.float() + q_off, k_rope.float() + k_off
        q = torch.cat([q_nope, apply_rope(q_rope, cos, sin).to(q_nope.dtype)], dim=-1)
        k_rope = apply_rope(k_rope.view(b, t, 1, self.dr), cos, sin).to(q_nope.dtype).expand(b, t, self.h, self.dr)
        k_nope, v = self.wkv_b(self.kv_norm(latent)).view(b, t, self.h, self.dn + self.dv).split(
            [self.dn, self.dv], dim=-1
        )
        y = _attend(q, torch.cat([k_nope, k_rope], dim=-1), v)
        return self.wo(y.reshape(b, t, self.h * self.dv))


class SwiGLU(nn.Module):
    def __init__(self, d: int, ffn: int):
        super().__init__()
        self.w1 = nn.Linear(d, ffn, bias=False)
        self.w3 = nn.Linear(d, ffn, bias=False)
        self.w2 = nn.Linear(ffn, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class MoE(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        e, d, f = cfg.n_experts, cfg.d_model, cfg.expert_ffn_dim
        self.n_experts, self.top_k, self.route_scale = e, cfg.top_k, cfg.route_scale
        self.router = nn.Linear(d, e, bias=False)
        self.register_buffer("expert_bias", torch.zeros(e))
        self.w1 = nn.Parameter(torch.empty(e, f, d))
        self.w3 = nn.Parameter(torch.empty(e, f, d))
        self.w2 = nn.Parameter(torch.empty(e, d, f))
        self.shared = SwiGLU(d, f * cfg.n_shared_experts) if cfg.n_shared_experts else None
        self.impl = "loop"
        self.mask_routed = False
        self.last_counts: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """`x` `[tokens, d]`. Returns `(total_out, routed_out)` (`routed_out` is `None` when masked)."""
        out = self.shared(x) if self.shared is not None else torch.zeros_like(x)
        if self.mask_routed:
            self.last_counts = None
            return out, None
        n = x.shape[0]
        scores = torch.sigmoid(F.linear(x.float(), self.router.weight.float()))
        idx = torch.topk(scores + self.expert_bias, self.top_k, dim=-1, sorted=False).indices
        gates = scores.gather(-1, idx)
        gates = gates / gates.sum(dim=-1, keepdim=True).clamp_min(1e-20) * self.route_scale
        flat = idx.reshape(-1)
        counts = torch.zeros(self.n_experts, dtype=torch.long, device=x.device).scatter_add_(
            0, flat, torch.ones_like(flat)
        )
        self.last_counts = counts
        order = torch.argsort(flat, stable=True)
        ys = expert_swiglu(x[order // self.top_k], counts, self.w1, self.w3, self.w2, self.impl)
        ys = torch.empty_like(ys).index_copy(0, order, ys).view(n, self.top_k, -1)
        routed = (ys * gates.unsqueeze(-1).to(ys.dtype)).sum(dim=1)
        return out + routed, routed


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig, layer_id: int):
        super().__init__()
        self.layer_id = layer_id
        self.is_moe = layer_id >= cfg.n_dense_layers
        has_pos_bias = layer_id < cfg.pos_bias_blocks if cfg.pos_bias_blocks > 0 else cfg.pos_bias
        self.attn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.attn = MLA(cfg, pos_channel=layer_id < cfg.pos_channel_blocks, pos_bias=has_pos_bias)
        self.ffn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.ffn = MoE(cfg) if self.is_moe else SwiGLU(cfg.d_model, cfg.dense_ffn_dim)
        has_conv = 1 <= layer_id <= cfg.ffn_conv_blocks
        self.ffn_conv = nn.Parameter(torch.empty(cfg.d_model, cfg.ffn_conv_kernel)) if has_conv else None
        self.recording = False
        self.record: dict = {}

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        a = self.attn(self.attn_norm(x), cos, sin)
        if self.recording:
            _record(self.record, b * t, resid_in=x, attn_out=a)
        x = x + a
        h = self.ffn_norm(x)
        if self.ffn_conv is not None:
            h = h + past_conv(h, self.ffn_conv)
        h = h.reshape(b * t, d)
        if self.is_moe:
            y, routed = self.ffn(h)
        else:
            y, routed = self.ffn(h), None
        if self.recording:
            _record(self.record, 0, resid_mid=x, ffn_out=y)
            if routed is not None:
                _record(self.record, 0, routed_out=routed, shared_out=y - routed)
        return x + y.view(b, t, d)


def past_conv(h: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Strictly causal depthwise convolution over the `k` preceding positions (`delta = 1..k`), excluding `t`."""
    k = w.shape[1]
    out = F.conv1d(F.pad(h.transpose(1, 2), (k, 0))[..., :-1], w.to(h.dtype).unsqueeze(1), groups=w.shape[0])
    return out.transpose(1, 2)


@torch.no_grad()
def _record(record: dict, tokens: int, **parts: torch.Tensor) -> None:
    record["tokens"] = record.get("tokens", 0) + tokens
    for key, v in parts.items():
        record[key] = record.get(key, 0.0) + v.reshape(-1, v.shape[-1]).float().norm(dim=-1).sum()


class Transformer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.layers = nn.ModuleList(Block(cfg, i) for i in range(cfg.n_layers))
        self.norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        cos, sin = rope_tables(cfg.qk_rope_dim, cfg.max_seq_len, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.activation_checkpointing = False
        self.activation_checkpoint_stride = 1
        self.recording = False
        self.record: dict = {}

    @property
    def moe_blocks(self) -> list[Block]:
        return [b for b in self.layers if b.is_moe]

    @torch.no_grad()
    def init_weights(self, seed: int = 0) -> None:
        """Deterministic per-tensor initialization (independent of FSDP2 sharding or optional baseline modules).

        - Matrices: `Normal(0, init_std)`, scaled by `1 / sqrt(2 * n_layers)` on residual-writing projections
          (`wo.weight`, `w2.weight`, `ffn.w2`).
        - RMSNorm gains: `1.0`; MoE expert selection biases: `0.0`.
        - Optional ShortConv / PosChannel / Rotary biases draw from separate RNG streams so backbone weights
          stay bitwise identical across Base, ShortConv, LLAL, PosChannel, and Poisson Init (apart from
          Poisson Init's deliberate per-head `gamma_h` rescaling of `W_o`).
        """
        std = self.cfg.init_std
        out_std = std / math.sqrt(2 * self.cfg.n_layers)
        i = 0
        for name, p in self.named_parameters():
            if name.endswith(".ffn_conv"):
                _fill_normal(p, self.cfg.ffn_conv_std, (seed << 20) + (1 << 19) + int(name.split(".")[1]))
                continue
            if name.endswith("_pos_bias"):
                continue
            if p.ndim == 1:
                _local(p).fill_(1.0)
            else:
                s = out_std if name.endswith(("wo.weight", "w2.weight", "ffn.w2")) else std
                _fill_normal(p, s, (seed << 20) + i)
            i += 1

        for block in self.moe_blocks:
            block.ffn.expert_bias.zero_()

        for block in self.layers:
            if block.attn.pos_c is not None:
                g = torch.Generator(device=block.attn.pos_c.device).manual_seed(
                    (seed << 20) + (1 << 18) + block.layer_id
                )
                c = torch.randn(self.cfg.d_model, generator=g, device=block.attn.pos_c.device)
                block.attn.pos_c.copy_(c / c.norm() * self.cfg.pos_channel_scale * math.sqrt(self.cfg.d_model))

            if block.attn.q_pos_bias is not None:
                if self.cfg.pos_bias_init == "random":
                    _local(block.attn.q_pos_bias).zero_()
                    _fill_normal(
                        block.attn.k_pos_bias,
                        self.cfg.pos_bias_std,
                        (seed << 20) + (1 << 17) + block.layer_id,
                    )
                else:
                    q_bias, k_bias = structured_pos_biases(self.cfg)
                    _fill_values(block.attn.q_pos_bias, q_bias.flatten())
                    _fill_values(block.attn.k_pos_bias, k_bias)

                if self.cfg.local_zero_out and self.cfg.pos_bias_init != "random":
                    if self.cfg.pos_bias_init in ("poisson", "cauchy", "ladder") and self.cfg.local_heads <= 0:
                        heads = self.cfg.n_heads
                    elif self.cfg.pos_bias_init in ("poisson", "cauchy"):
                        heads = self.cfg.n_heads
                    else:
                        n_local = self.cfg.local_heads if self.cfg.local_heads > 0 else (
                            self.cfg.n_heads if self.cfg.pos_bias_init == "ladder" else max(1, self.cfg.n_heads // 4)
                        )
                        heads = min(n_local, self.cfg.n_heads)
                    _local(block.attn.wo.weight)[:, : heads * self.cfg.v_head_dim].zero_()
                elif self.cfg.wo_isometric and self.cfg.pos_bias_init != "random":
                    scales = wo_isometric_scales(self.cfg, q_bias, k_bias)
                    rescale_wo_heads_(block.attn.wo.weight, scales, v_head_dim=self.cfg.v_head_dim)

        cos, sin = rope_tables(self.cfg.qk_rope_dim, self.cfg.max_seq_len, self.cfg.rope_theta)
        self.rope_cos.copy_(cos)
        self.rope_sin.copy_(sin)

    def forward(
        self,
        tokens: torch.Tensor,
        targets: torch.Tensor | None = None,
        loss_mask: torch.Tensor | None = None,
        aux_layer: int | None = None,
        depth: int | None = None,
    ):
        """Without `targets`, returns logits. With `targets`, returns `(loss, aux_loss)`, where `aux_loss`
        is the early-layer LM loss read out after `aux_layer` through the shared final norm and LM head (LLAL)."""
        t = tokens.shape[1]
        x = self.embed(tokens)
        cos, sin = self.rope_cos[:t], self.rope_sin[:t]
        aux_h = None
        stride = max(1, int(self.activation_checkpoint_stride))
        for block in self.layers if depth is None else self.layers[:depth]:
            if self.activation_checkpointing and self.training and (block.layer_id % stride == 0):
                x = checkpoint(block, x, cos, sin, use_reentrant=False)
            else:
                x = block(x, cos, sin)
            if block.layer_id == aux_layer:
                aux_h = x
        if self.recording:
            _record(self.record, x.shape[0] * x.shape[1], final=x)
        if targets is None:
            return self.head(self.norm(x))
        loss = self._loss(x, targets, loss_mask)
        aux = self._loss(aux_h, targets, loss_mask) if aux_h is not None else None
        return loss, aux

    def _loss(self, h: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        h = h.reshape(-1, h.shape[-1])
        targets = targets.reshape(-1)
        weights = None if mask is None else mask.reshape(-1).float()
        total = h.new_zeros((), dtype=torch.float32)
        for i in range(0, h.shape[0], LOSS_CHUNK):
            part: tuple[torch.Tensor, ...] = (h[i : i + LOSS_CHUNK], targets[i : i + LOSS_CHUNK])
            if weights is not None:
                part += (weights[i : i + LOSS_CHUNK],)
            if torch.is_grad_enabled():
                total = total + checkpoint(self._chunk_loss, *part, use_reentrant=False)
            else:
                total = total + self._chunk_loss(*part)
        return total / (h.shape[0] if weights is None else weights.sum().clamp_min(1.0))

    def _chunk_loss(self, h: torch.Tensor, targets: torch.Tensor, weights: torch.Tensor | None = None) -> torch.Tensor:
        losses = F.cross_entropy(self.head(self.norm(h)).float(), targets, reduction="none")
        return losses.sum() if weights is None else (losses * weights).sum()


def structured_pos_biases(cfg: ModelConfig) -> tuple[torch.Tensor, torch.Tensor]:
    """Build `[n_heads, qk_rope_dim]` query bias and `[qk_rope_dim]` key bias from `ModelConfig`."""
    return structured_rotary_biases(
        cfg.pos_bias_init,
        n_heads=cfg.n_heads,
        rope_dim=cfg.qk_rope_dim,
        head_dim=cfg.qk_nope_dim + cfg.qk_rope_dim,
        rope_theta=cfg.rope_theta,
        local_heads=cfg.local_heads,
        local_amp=cfg.local_amp,
    )


def wo_isometric_scales(cfg: ModelConfig, q_bias: torch.Tensor, k_bias: torch.Tensor) -> torch.Tensor:
    """Compute per-head `gamma_h in (0, 1]` variance-matching scales from `ModelConfig`."""
    return wo_variance_scales(
        n_heads=cfg.n_heads,
        rope_dim=cfg.qk_rope_dim,
        head_dim=cfg.qk_nope_dim + cfg.qk_rope_dim,
        max_seq_len=max(2, cfg.max_seq_len),
        rope_theta=cfg.rope_theta,
        q_bias=q_bias,
        k_bias=k_bias,
    )


def _local(p: torch.Tensor) -> torch.Tensor:
    return p.to_local() if isinstance(p, DTensor) else p


def _fill_values(p: torch.Tensor, full: torch.Tensor) -> None:
    local = _local(p)
    full = full.to(local.device)
    if isinstance(p, DTensor):
        if tuple(p.placements) != (Shard(0),):
            raise ValueError(f"expected a dim-0 shard, got {p.placements}")
        world = p.device_mesh.size()
        chunks = list(full.chunk(world, dim=0))
        chunks += [full[:0]] * (world - len(chunks))
        full = chunks[p.device_mesh.get_local_rank()]
    local.copy_(full)


def _fill_normal(p: torch.Tensor, std: float, seed: int) -> None:
    local = _local(p)
    g = torch.Generator(device=local.device).manual_seed(seed)
    full = torch.randn(p.shape, generator=g, device=local.device) * std
    if isinstance(p, DTensor):
        if tuple(p.placements) != (Shard(0),):
            raise ValueError(f"expected a dim-0 shard, got {p.placements}")
        world = p.device_mesh.size()
        chunks = list(full.chunk(world, dim=0))
        chunks += [full[:0]] * (world - len(chunks))
        full = chunks[p.device_mesh.get_local_rank()]
    local.copy_(full)


def param_counts(cfg: ModelConfig) -> dict[str, int]:
    """Return total parameters and active non-embedding parameters per token."""
    with torch.device("meta"):
        model = Transformer(cfg)
    total = sum(p.numel() for p in model.parameters())
    per_expert = 3 * cfg.d_model * cfg.expert_ffn_dim
    idle = (cfg.n_experts - cfg.top_k) * per_expert * len(model.moe_blocks)
    return {"total": total, "active": total - idle - model.embed.weight.numel()}
