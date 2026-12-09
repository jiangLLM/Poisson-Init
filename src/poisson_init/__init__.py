"""Poisson-Kernel Attention Initialization (Poisson Init).

Drop-in pre-rotation RoPE biases and variance-preserving output projection rescaling
from "Poisson-Kernel Attention Initialization for Sparse MoE Pretraining"
(https://arxiv.org/abs/2612.12933).
"""

from __future__ import annotations

from .kernel import (
    PoissonRotaryBias,
    apply_poisson_init,
    apply_rope,
    poisson_rotary_biases,
    rescale_wo_heads_,
    rope_tables,
    structured_rotary_biases,
    wo_variance_scales,
)

__version__ = "0.1.0"

__all__ = [
    "PoissonRotaryBias",
    "__version__",
    "apply_poisson_init",
    "apply_rope",
    "poisson_rotary_biases",
    "rescale_wo_heads_",
    "rope_tables",
    "structured_rotary_biases",
    "wo_variance_scales",
]
