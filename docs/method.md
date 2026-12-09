# Method

[← Overview](../README.md) · [Integration guide](quickstart.md) · [Paper](https://arxiv.org/abs/2612.12933)

In fine-grained ultra-sparse MoE pretraining, bias-free rotary attention (RoPE) has no initial positional preference in expectation. Its purely positional scoring term begins near a zero-gradient saddle. Because shared-input energy grows with depth, deeper layers escape uniformity first and suppress shallow attention via cross-layer competition—starving upstream MoE routers and routed experts of surrounding context.

**Poisson Init** breaks this step-zero saddle across all blocks **without changing the attention operator, FlashAttention/SDPA kernels, optimizer, or training objective**:

1. **Multi-scale pre-rotation RoPE biases:** Adds a trainable per-head query bias $b^{\mathrm{q}}_{h,f} = e^{-\tau_h \theta_f}(a, 0)^\top$ and a shared trainable key bias $b^{\mathrm{k}}_f = (a, 0)^\top$ before RoPE, with $a^2 = 2\sqrt{d_{\mathrm{qk}}}\ln\rho$ and $\tau_h = \theta_{\mathrm{base}}^{h/H}$. By Frullani's log-frequency integral, head $h$'s step-zero positional attention realizes the **half-plane Poisson kernel** $\kappa_h(\Delta) \propto \tau_h / (\tau_h^2 + \Delta^2)$ whose continuous, long-context form has median lookback $\tau_h$, with no additional tuning hyperparameters.
2. **Variance-preserving $W_o$ rescaling:** Rescales each head's initial output-projection slice $\bar{W}_{o,h}$ by $\gamma_h = \min\bigl\{1, \sqrt{N_h / N_{\mathrm{u}}}\bigr\}$ so concentrated local heads match the step-zero residual variance of uniform causal attention while delivering context and preserving initial gradients into the attention projections.

<p align="center">
  <img src="../assets/figures/fig1_poisson_windows.png" alt="Half-plane Poisson kernel multi-scale windows" width="440" hspace="10" align="middle">
  <img src="../assets/figures/fig_method_arch.png" alt="Poisson Init architecture" width="380" hspace="10" align="middle">
</p>

The biases remain trainable after initialization. Apply output-projection rescaling once, after the final standard weight initialization. See the [integration guide](quickstart.md#key-integration-rules) for initialization order, precision, and optimizer parameter groups.
