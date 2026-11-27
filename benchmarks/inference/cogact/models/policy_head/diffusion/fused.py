# Source: cogact/models/policy_head/diffusion/fused.py

"""Compiled operations for the checkpoint's packed DiT path."""

import torch

from .prope import apply_rope


_OPTIONS = {"emulate_precision_casts": True}


@torch.compile(fullgraph=True, dynamic=True, options=_OPTIONS)
def packed_norm_modulate(norm, x, shift, scale, seq_ids):
    for value in (x, shift, scale):
        torch._dynamo.mark_static(value, -1)
    shift = shift.squeeze(1).index_select(0, seq_ids)
    scale = scale.squeeze(1).index_select(0, seq_ids)
    return norm(x) * (1 + scale) + shift


@torch.compile(fullgraph=True, dynamic=True, options=_OPTIONS)
def packed_gate_add(x, branch, gate, seq_ids):
    for value in (x, branch, gate):
        torch._dynamo.mark_static(value, -1)
    return x + gate.squeeze(1).index_select(0, seq_ids) * branch


@torch.compile(fullgraph=True, dynamic=True, options=_OPTIONS)
def qk_norm_rope(q, k, q_norm, k_norm, rope_cs):
    # Packed layout is L,H,D. Keep the token count dynamic.
    for value in (q, k):
        torch._dynamo.mark_static(value, 1)
        torch._dynamo.mark_static(value, -1)
    for value in rope_cs:
        torch._dynamo.mark_static(value, -1)
    return apply_rope(q_norm(q), k_norm(k), rope_cs, 0)
