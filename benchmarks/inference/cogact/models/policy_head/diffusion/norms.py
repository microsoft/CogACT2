# Source: cogact/models/policy_head/diffusion/norms.py

"""Fp32 LayerNorm / RMSNorm.

LayerNorm upcasts the input *and* the affine parameters to fp32, runs the
normalization + affine there, then casts back to the input dtype. RMSNorm
upcasts the input, computes the statistics in fp32, and applies the affine in
the input dtype. This mirrors LLaMA / timm qk_norm behavior: under bf16/fp16
training the built-in nn.LayerNorm / nn.RMSNorm do not guarantee fp32 rsqrt on
the input, which hurts stability for small-D normalizations (e.g. per-head
qk_norm).

Upcasting the affine parameters is what makes LayerNorm independent of how the
module itself was cast. With elementwise_affine=False they are None and the
input upcast alone would do, but a module cast to bf16 (as inference does) puts
bf16 weights against the fp32 input and F.layer_norm rejects the mismatch.
"""

from typing import Union, Tuple

import torch
from torch import nn
from torch.nn import functional as F


class LayerNorm(nn.LayerNorm):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w, b = self.weight, self.bias
        if w is not None and w.dtype is not torch.float32:
            w = w.float()
        if b is not None and b.dtype is not torch.float32:
            b = b.float()
        if x.dtype is not torch.float32:
            x_f32 = x.float()
            return F.layer_norm(x_f32, self.normalized_shape, w, b, self.eps).to(x.dtype)
        return F.layer_norm(x, self.normalized_shape, w, b, self.eps)


class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        x = x.to(torch.float32)
        variance = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * x.to(input_dtype)
