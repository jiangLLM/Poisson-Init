# Drop-in Quickstart Guide

**Poisson Init** (Algorithm 1 of [arXiv:2612.12933](https://arxiv.org/abs/2612.12933)) modifies a rotary attention block in two places at step 0 while leaving RoPE, FlashAttention / `F.scaled_dot_product_attention`, and inference kernels unchanged:

1. **Pre-rotation multi-scale RoPE biases:** add a trainable per-head query bias $b^{\mathrm{q}}_h \in \mathbb{R}^{d_{\mathrm{rope}}}$ and a shared trainable key bias $b^{\mathrm{k}} \in \mathbb{R}^{d_{\mathrm{rope}}}$ (in FP32) immediately before RoPE across **all** attention blocks (`0 .. L-1`).
2. **Variance-preserving $W_o$ rescaling:** multiply each head's initial output-projection slice $\bar{W}_{o,h}$ by $\gamma_h = \min\bigl\{1, \sqrt{N_h / N_{\mathrm{u}}}\bigr\} \in (0, 1]$ so sharp local heads match the step-0 residual write variance of uniform causal attention.

---

## Key Integration Rules

1. **Run $W_o$ rescaling *after* final weight initialization:** Frameworks such as HuggingFace Transformers (`self.post_init()`), nanoGPT/LitGPT (`self.apply(self._init_weights)`), and TorchTitan (`model.init_weights()`) overwrite `nn.Linear` weights after `__init__`. Call `apply_poisson_init(...)` or `poisson_bias.rescale_wo_(attn.wo.weight, ...)` **after** `wo.weight` receives its final standard Gaussian draw, and register parameters **before** wrapping with FSDP2 / DDP.
2. **Exclude 2D `q_pos_bias` from weight decay:** Because `q_pos_bias` has 2D shape `[H, d_rope]` (`p.ndim == 2`), a naive `p.ndim < 2` rule will accidentally decay it! Both `apply_poisson_init` and `PoissonRotaryBias` tag `._no_weight_decay = True`, so filter with:
   ```python
   is_no_decay = p.ndim < 2 or "pos_bias" in name or getattr(p, "_no_weight_decay", False)
   ```
   and train `q_pos_bias` and `k_pos_bias` at the standard **`1x` learning rate**.
3. **Keep biases in FP32 (or use FP32 master weights):** Under pure BF16 without FP32 master weights, `lr = 6e-4` steps can underflow BF16 ULP around $a \approx 3.36$. Keep `q_pos_bias` and `k_pos_bias` in `torch.float32` (default) or use FSDP2 / AMP / Megatron FP32 master states.

---

## 1. Full-RoPE Multi-Head Attention (`[B, T, H, D]`)

```python
import torch.nn as nn
import torch.nn.functional as F
from poisson_init import PoissonRotaryBias, apply_rope


class RotaryMHA(nn.Module):
    def __init__(self, d_model: int = 768, n_heads: int = 16, head_dim: int = 64, max_seq_len: int = 4096):
        super().__init__()
        self.n_heads, self.head_dim, self.max_seq_len = n_heads, head_dim, max_seq_len
        self.wq = nn.Linear(d_model, n_heads * head_dim, bias=False)
        self.wk = nn.Linear(d_model, n_heads * head_dim, bias=False)
        self.wv = nn.Linear(d_model, n_heads * head_dim, bias=False)
        self.wo = nn.Linear(n_heads * head_dim, d_model, bias=False)
        self.poisson_bias = PoissonRotaryBias(n_heads=n_heads, rope_dim=head_dim, head_dim=head_dim)

    def init_weights(self, out_std: float = 0.0025):
        nn.init.normal_(self.wo.weight, mean=0.0, std=out_std)
        self.poisson_bias.reset_parameters()
        self.poisson_bias.rescale_wo_(self.wo.weight, max_seq_len=self.max_seq_len)

    def forward(self, x, cos, sin):
        b, t, _ = x.shape
        q = self.wq(x).view(b, t, self.n_heads, self.head_dim)
        k = self.wk(x).view(b, t, self.n_heads, self.head_dim)
        v = self.wv(x).view(b, t, self.n_heads, self.head_dim)

        q, k = self.poisson_bias(q, k)  # FP32 pre-rotation injection
        q = apply_rope(q, cos[:t], sin[:t]).to(v.dtype)
        k = apply_rope(k, cos[:t], sin[:t]).to(v.dtype)

        y = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True
        ).transpose(1, 2)
        return self.wo(y.reshape(b, t, self.n_heads * self.head_dim))
```

---

## 2. HuggingFace Head-First GQA (`[B, H, T, D]` & `[B, G, T, D]`)

In HuggingFace Transformers (`LlamaAttention`, `Qwen2Attention`, `MistralAttention`), tensors are transposed to `[B, H, T, D]` *before* `apply_rotary_pos_emb`. Pass `head_first=True` so `q_pos_bias` broadcasts across `[B, H, T, D]` while shared `k_pos_bias` (`[D]`) broadcasts across `G` KV heads (`[B, G, T, D]`):

```python
from poisson_init import PoissonRotaryBias, apply_rope

# In Attention.__init__:
self.poisson_bias = PoissonRotaryBias(
    n_heads=num_attention_heads,
    rope_dim=head_dim,
    head_dim=head_dim,
    rope_theta=rope_theta,
    head_first=True,  # expects q: [B, H, T, D] and k: [B, G, T, D]
)

# After model.post_init() (once o_proj.weight has its final standard initialization):
self.poisson_bias.rescale_wo_(self.o_proj.weight, max_seq_len=max_position_embeddings)

# In Attention.forward(), right before your existing apply_rotary_pos_emb (or apply_rope):
q_fp32, k_fp32 = self.poisson_bias(query_states, key_states)
query_states = apply_rope(q_fp32, cos[:T], sin[:T], head_first=True).to(value_states.dtype)
key_states = apply_rope(k_fp32, cos[:T], sin[:T], head_first=True).to(value_states.dtype)
```

---

## 3. Decoupled MLA & Partial RoPE (`head_dim = d_nope + d_rope`)

In DeepSeek-V2/V3 decoupled MLA (or partial-RoPE MHA/GQA), RoPE applies only to `d_rope` coordinates while softmax scales by $1 / \sqrt{d_{\mathrm{nope}} + d_{\mathrm{rope}}}$. Always pass the **full** query-key dimension `head_dim = d_nope + d_rope`:

```python
from poisson_init import PoissonRotaryBias, apply_rope

# H=16 heads, d_nope=64, d_rope=32 -> full head_dim = 96; adds only (16 + 1) * 32 = 544 scalars/block
self.poisson_bias = PoissonRotaryBias(n_heads=16, rope_dim=32, head_dim=96)
# After standard weight init:
self.poisson_bias.rescale_wo_(self.wo.weight, max_seq_len=4096, v_head_dim=96)

# In forward(): q_rope is 4D [B, T, H, 32] and shared k_rope is 3D [B, T, 32]
q_rope, k_rope = self.poisson_bias(q_rope, k_rope)
q_rope = apply_rope(q_rope, cos[:T], sin[:T]).to(q_nope.dtype)
k_rope = apply_rope(k_rope, cos[:T], sin[:T]).to(q_nope.dtype)  # 3D [B, T, 32] supported directly!
```

---

## 4. FSDP2 & Tensor Parallelism (`DTensor` and Megatron-LM)

- **PyTorch FSDP2 & 2D `DTensor` TP (`Shard(0)` / `Shard(1)`):** `rescale_wo_heads_` and `PoissonRotaryBias.reset_parameters()` natively redistribute across `DTensor` placements (both row-sharded FSDP2 `Shard(0)` and column-sharded TP `RowwiseParallel` `Shard(1)`).
- **Non-`DTensor` Tensor Parallelism (Megatron-LM `RowParallelLinear`):** Pass global `n_heads` alongside `tp_rank` and `tp_size` to `apply_poisson_init(..., tp_rank=tp_rank, tp_size=tp_size)` or `PoissonRotaryBias(..., tp_rank=tp_rank, tp_size=tp_size)` so each TP rank receives its exact global lookback slice `[lo:hi]` of $\tau_h = \theta_{\mathrm{base}}^{h / H}$ and $\gamma_h$.

---

## 5. RoPE Layouts & Numerical Verification CLI

Both `rope_layout="split_half"` (`x.chunk(2, dim=-1)`, default) and `rope_layout="interleaved"` (`x[..., 0::2], x[..., 1::2]`) are supported across all functions. Verify discretization total-variation error and $\gamma_h$ variance matching on any custom dimensions with:

```bash
python -m poisson_init.math_check --n-heads 32 --rope-dim 64 --head-dim 128 --rope-theta 500000 --max-seq-len 8192
```
