"""Compiled elementwise operations for packed DiT, preserving eager rounding."""

import torch

from cogact.models.policy_head.diffusion.hwt_rope import apply_rope


_OPTIONS = {"emulate_precision_casts": True}


def _gather_packed_condition(condition, seq_ids):
    """Gather (B, 1, D) conditions at (L,) sequence IDs into (L, D), retaining dtype."""
    values = condition.squeeze(1)
    return values.index_select(0, seq_ids)


@torch.compile(fullgraph=True, dynamic=True, options=_OPTIONS)
def packed_norm_modulate(norm, x, shift, scale, seq_ids):
    """Normalize (L, D) tokens and apply (B, 1, D) shift/scale using (L,) sequence IDs."""
    for value in (x, shift, scale):
        torch._dynamo.mark_static(value, -1)
    shift = _gather_packed_condition(shift, seq_ids)
    scale = _gather_packed_condition(scale, seq_ids)
    return norm(x) * (1 + scale) + shift


@torch.compile(fullgraph=True, dynamic=True, options=_OPTIONS)
def packed_gate_add(x, branch, gate, seq_ids):
    """Add a (L, D) branch to x with (B, 1, D) gates gathered by (L,) sequence IDs."""
    for value in (x, branch, gate):
        torch._dynamo.mark_static(value, -1)
    return x + _gather_packed_condition(gate, seq_ids) * branch


@torch.compile(fullgraph=True, dynamic=True, options=_OPTIONS)
def qk_norm_rope(q, k, q_norm, k_norm, rope_cs):
    # Head dimensions are fixed; the packed token count stays dynamic.
    for value in (q, k):
        torch._dynamo.mark_static(value, 1)
        torch._dynamo.mark_static(value, 2)
    for value in rope_cs:
        torch._dynamo.mark_static(value, -1)
    return apply_rope(q_norm(q), k_norm(k), rope_cs)
