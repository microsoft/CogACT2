"""Fp32 LayerNorm / RMSNorm reductions.

LayerNorm converts inputs and affine parameters to fp32 for normalization,
then casts the result to the input dtype. This also supports modules whose
stored affine parameters have been cast to bf16 or fp16.

RMSNorm computes statistics and normalization in fp32, casts normalized values
back to the input dtype, then multiplies by the stored weight. That final
multiplication follows PyTorch dtype promotion; fp32 weights can promote a
bf16/fp16 input's output to fp32.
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
