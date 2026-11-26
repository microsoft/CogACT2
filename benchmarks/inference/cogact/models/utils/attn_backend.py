# Source: cogact/models/utils/attn_backend.py

"""Unified attention backend abstraction for CogACT.

Provides a single entry point for selecting and calling between SDPA, Flash
Attention 2 and Flash Attention 4 (CuTeDSL). Used by:
  * The Qwen VL encoders use it for Hugging Face backbone dispatch.
  * ``cogact/models/policy_head/diffusion/models.py`` — for DiT self-attention.

Design goals:
  * Single source of truth for backend selection (auto / sdpa / fa2 / fa4).
  * Transparent handling of "key-padding masks" via varlen / unpad path.
  * Lazy imports so unrelated environments (e.g. CPU-only) keep working.
  * No hard dependency on flash_attn / flash_attn.cute at import time.
"""

from __future__ import annotations

import warnings
from typing import Optional, Tuple

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Backend resolution
# ---------------------------------------------------------------------------

_VALID_BACKENDS = ("auto", "sdpa", "fa2", "fa4", "eager")


# Cached resolution results to avoid repeated capability checks / imports.
_resolved_cache: dict = {}


def _has_flash_attn_2() -> bool:
    try:
        import flash_attn  # noqa: F401
        from flash_attn import flash_attn_func  # noqa: F401
        from flash_attn import flash_attn_varlen_func  # noqa: F401

        return True
    except Exception:
        return False


def _has_flash_attn_4() -> bool:
    try:
        from flash_attn.cute import flash_attn_func  # noqa: F401
        from flash_attn.cute import flash_attn_varlen_func  # noqa: F401

        return True
    except Exception:
        return False


def _cuda_compute_capability() -> Tuple[int, int]:
    if not torch.cuda.is_available():
        return (0, 0)
    return torch.cuda.get_device_capability()


def resolve_attn_backend(name: str) -> str:
    """Resolve ``"auto"`` to a concrete backend name.

    Returns one of ``"sdpa"``, ``"fa2"``, ``"fa4"``, ``"eager"``.

    Selection rule for ``"auto"``:
      * sm >= 10.0 (Blackwell) and ``flash_attn.cute`` importable → ``fa4``
      * sm >= 9.0  (Hopper)    and ``flash_attn.cute`` importable → ``fa4``
      * sm >= 8.0  (Ampere+)   and ``flash_attn`` importable      → ``fa2``
      * otherwise → ``sdpa``
    """
    assert name in _VALID_BACKENDS, (
        f"Unknown attn_backend '{name}'. Must be one of {_VALID_BACKENDS}."
    )

    if name in _resolved_cache:
        return _resolved_cache[name]

    if name != "auto":
        # Validate that explicitly requested backend is actually available.
        if name == "fa2" and not _has_flash_attn_2():
            warnings.warn(
                "[attn_backend] 'fa2' requested but flash_attn not importable; "
                "falling back to 'sdpa'."
            )
            resolved = "sdpa"
        elif name == "fa4" and not _has_flash_attn_4():
            if _has_flash_attn_2():
                warnings.warn(
                    "[attn_backend] 'fa4' requested but flash_attn.cute not "
                    "importable; falling back to 'fa2'."
                )
                resolved = "fa2"
            else:
                warnings.warn(
                    "[attn_backend] 'fa4' requested but neither flash_attn.cute "
                    "nor flash_attn importable; falling back to 'sdpa'."
                )
                resolved = "sdpa"
        else:
            resolved = name
    else:
        major, _ = _cuda_compute_capability()
        if major >= 9 and _has_flash_attn_4():
            resolved = "fa4"
        elif major >= 8 and _has_flash_attn_2():
            resolved = "fa2"
        else:
            resolved = "sdpa"
            warnings.warn(
                "[attn_backend] 'auto' could not use Flash Attention; "
                "falling back to 'sdpa'. Performance and padded-sequence "
                "behavior may differ from Flash Attention."
            )

    _resolved_cache[name] = resolved
    return resolved


def hf_attn_implementation(backend: str) -> Optional[str]:
    """Map our backend name to the kwarg expected by ``from_pretrained``.

    Returns the value to pass as ``attn_implementation``. ``None`` keeps HF's
    auto-dispatch behavior, which is appropriate for the ``"eager"`` fallback.
    """
    resolved = resolve_attn_backend(backend)
    if resolved == "sdpa":
        return "sdpa"
    if resolved == "fa2":
        return "flash_attention_2"
    if resolved == "fa4":
        try:
            from transformers.utils import is_flash_attn_4_available
            if is_flash_attn_4_available():
                return "flash_attention_4"
        except Exception:
            pass
        try:
            from transformers.utils import is_flash_attn_3_available
            if is_flash_attn_3_available():
                return "flash_attention_3"
        except Exception:
            pass
        warnings.warn(
            "[attn_backend] 'fa4' requested for HF backbone but transformers "
            "does not expose flash_attention_3/4; falling back to "
            "flash_attention_2 for the HF model. DiT path can still use fa4."
        )
        return "flash_attention_2"
    if resolved == "eager":
        return "eager"
    raise ValueError(f"Unhandled backend {resolved!r}")


# ---------------------------------------------------------------------------
# Sequence-level (un)pack helpers for input-level packing
# ---------------------------------------------------------------------------


def pack_seq(
    x: torch.Tensor,
    mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, int, torch.Tensor]:
    """Pack ``(B, T, D)`` to ``(total_valid, D)`` once at the input.

    Meant to be called *once* at the entry of a stack of transformer blocks so
    per-layer attention does not pay the unpad/pad cost.

    Args:
        x: ``(B, T, D)``.
        mask: ``(B, T)`` bool, True at valid positions.

    Returns:
        x_packed: ``(total_valid, D)``.
        cu_seqlens: ``(B + 1,)`` int32 prefix-sum of per-sample lengths.
        max_seqlen: int.
        valid_idx: ``(total_valid,)`` long indices into the flattened ``B*T``.
    """
    assert x.dim() == 3, f"pack_seq expects (B,T,D); got {tuple(x.shape)}"
    B, T, D = x.shape
    assert mask.shape == (B, T), (
        f"mask shape {tuple(mask.shape)} != ({B}, {T})"
    )
    if mask.dtype != torch.bool:
        mask = mask.bool()
    seqlens = mask.sum(dim=1).to(torch.int32)
    cu_seqlens = torch.zeros(B + 1, dtype=torch.int32, device=x.device)
    cu_seqlens[1:] = torch.cumsum(seqlens, dim=0)
    max_seqlen = int(seqlens.max().item())
    valid_idx = mask.flatten().nonzero(as_tuple=False).squeeze(-1)
    x_packed = x.reshape(B * T, D).index_select(0, valid_idx)
    return x_packed, cu_seqlens, max_seqlen, valid_idx


def pack_like(valid_idx: torch.Tensor, *tensors):
    """Pack companion tensors along the ``(B, T, ...)`` axis, matching ``pack_seq``.

    Each input is either ``None`` (returned as ``None``) or a tensor whose
    first two dims are ``(B, T)``; trailing dims may be arbitrary.
    """
    outs = []
    for t in tensors:
        if t is None:
            outs.append(None)
            continue
        B, T = t.shape[:2]
        trailing = t.shape[2:]
        flat = t.reshape(B * T, *trailing)
        outs.append(flat.index_select(0, valid_idx))
    return tuple(outs)


def unpack_seq(
    x_packed: torch.Tensor,
    valid_idx: torch.Tensor,
    B: int,
    T: int,
    D: int,
) -> torch.Tensor:
    """Inverse of ``pack_seq``. Returns ``(B, T, D)`` with zeros at pads.

    Uses out-of-place ``index_copy`` so backward through ``x_packed`` works.
    """
    out = torch.zeros(B * T, D, dtype=x_packed.dtype, device=x_packed.device)
    out = out.index_copy(0, valid_idx, x_packed)
    return out.view(B, T, D)


# ---------------------------------------------------------------------------
# DiT-style unified attention call
# ---------------------------------------------------------------------------


def _ensure_fa_dtype(*tensors: torch.Tensor) -> None:
    for t in tensors:
        assert t.dtype in (torch.bfloat16, torch.float16), (
            f"Flash Attention requires bf16/fp16 inputs; got {t.dtype}. "
            "Use backend='sdpa' for fp32 paths (e.g. fp32 ground-truth tests)."
        )


def _call_fa2_varlen(
    qp, kp, vp, cu, max_s, *, is_causal, dropout_p, softcap, cu_k=None, max_k=None,
):
    from flash_attn import flash_attn_varlen_func

    _ensure_fa_dtype(qp, kp, vp)
    return flash_attn_varlen_func(
        qp, kp, vp,
        cu_seqlens_q=cu, cu_seqlens_k=cu if cu_k is None else cu_k,
        max_seqlen_q=max_s, max_seqlen_k=max_s if max_k is None else max_k,
        dropout_p=dropout_p,
        causal=is_causal,
        softcap=softcap,
    )


def _call_fa4_varlen(
    qp, kp, vp, cu, max_s, *, is_causal, dropout_p, softcap, cu_k=None, max_k=None,
):
    from flash_attn.cute import flash_attn_varlen_func

    _ensure_fa_dtype(qp, kp, vp)
    if dropout_p != 0.0:
        warnings.warn(
            "[attn_backend] flash_attn.cute varlen does not support dropout; "
            "passing dropout_p=0.0."
        )
    out = flash_attn_varlen_func(
        qp, kp, vp,
        cu_seqlens_q=cu, cu_seqlens_k=cu if cu_k is None else cu_k,
        max_seqlen_q=max_s, max_seqlen_k=max_s if max_k is None else max_k,
        causal=is_causal,
        softcap=softcap,
    )
    if isinstance(out, tuple):
        out = out[0]
    return out


def call_attention_packed(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    backend: str,
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
    cu_seqlens_k: Optional[torch.Tensor] = None,
    max_seqlen_k: Optional[int] = None,
    is_causal: bool = False,
    dropout_p: float = 0.0,
    softcap: float = 0.0,
) -> torch.Tensor:
    """Pre-packed attention call for input-level packing.

    Args:
        q: ``(L_q, H, D)``; k/v: ``(L_kv, H, D)``.
        backend: must resolve to ``"fa2"`` or ``"fa4"``. (SDPA path falls back
            via the (B,H,T,D) padded route — callers should not pack for SDPA.)
        cu_seqlens: ``(B + 1,)`` int32, prefix-sum of per-sample lengths.
        max_seqlen: int, maximum per-sample Q length.
        cu_seqlens_k, max_seqlen_k: optional independent KV lengths; default to Q lengths.

    Returns:
        ``(L, H, D)`` packed attention output.
    """
    assert q.dim() == k.dim() == v.dim() == 3, "Packed Q/K/V must be (L,H,D)"
    assert k.shape == v.shape and q.shape[1:] == k.shape[1:], "Packed attention head shapes must match"
    assert (cu_seqlens_k is None) == (max_seqlen_k is None), "KV prefix lengths and maximum must be provided together"
    if cu_seqlens_k is None:
        assert q.shape == k.shape, "Different Q/KV lengths require cu_seqlens_k and max_seqlen_k"
    else:
        assert cu_seqlens.shape == cu_seqlens_k.shape, "Q and KV must have the same batch size"
    resolved = resolve_attn_backend(backend)
    if resolved not in ("fa2", "fa4"):
        raise RuntimeError(
            f"call_attention_packed requires fa2/fa4 backend; got {resolved!r}. "
            "Pass q/k/v through SDPA / fused_attn directly on the padded "
            "tensor instead — this entry point only services FA varlen."
        )
    if resolved == "fa2":
        return _call_fa2_varlen(
            q, k, v, cu_seqlens, max_seqlen,
            is_causal=is_causal, dropout_p=dropout_p, softcap=softcap,
            cu_k=cu_seqlens_k, max_k=max_seqlen_k,
        )
    return _call_fa4_varlen(
        q, k, v, cu_seqlens, max_seqlen,
        is_causal=is_causal, dropout_p=dropout_p, softcap=softcap,
        cu_k=cu_seqlens_k, max_k=max_seqlen_k,
    )
