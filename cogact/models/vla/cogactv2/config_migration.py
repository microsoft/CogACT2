"""Normalize a ``CogACTv2`` model config onto the current schema.

A trained checkpoint ships its ``config.yaml`` as a frozen artifact, so configs
written by earlier revisions of the codebase keep showing up at load time.
:func:`normalize_cogactv2_config` is the single place that maps such a config
onto the current schema, so everything downstream can index the current keys
directly instead of carrying per-field fallbacks.

Current schema (``model:`` block), limited to the parts this module touches::

    action_chunk_size: 30
    typed_position_embedding:
      init_std: 0.02
      max_lens: {IMAGE_HEAD: 256}       # optional
    act_head:
      type: flow_matching | diffusion
      position_embedding:
        pe_type: typed | learnable | prope | hwt_rope | t_rope
                 | hwt_rope+raype | t_rope+raype
        rope / prope / raype: {...}     # sub-block per pe_type
      flow_matching_config:             # or diffusion_config
        net: {model_type: DiT-L, ...}   # backbone ctor kwargs
        loss_config: {loss_calculator_type: ..., ...}
        predict_x0: ...                 # head ctor kwargs, flat

The function is idempotent: a config already in the current schema passes
through unchanged.
"""

import copy
from typing import Any, Dict, List

from omegaconf import OmegaConf

from cogact.overwatch import initialize_overwatch

overwatch = initialize_overwatch(__name__)


_HEAD_CONFIG_KEY = {
    "flow_matching": "flow_matching_config",
    "diffusion": "diffusion_config",
}

# Backbone ctor kwargs that older configs kept flat in the head block instead
# of under ``net:``.
_NET_KEYS = (
    "model_type", "max_sequence_length", "ln_elementwise_affine",
    "attn_backend", "time_injection", "qk_norm", "norm_type", "mlp_ratio",
)

# Fields no current backbone accepts. Older configs carry them either inside
# ``net:`` or flat in the head block.
_REMOVED_NET_KEYS = ("is_causal_mask", "attention")

# Head-block fields the model resolves itself at build time.
_REMOVED_HEAD_KEYS = ("action_dim", "token_size", "flow_steps", "cfg_type")

# ``FlowModel`` ctor kwargs. Every other leftover in ``flow_matching_config``
# is a loss field from before ``loss_config:`` existed.
_FLOW_HEAD_KEYS = frozenset({
    "net", "loss_config", "sigma_min", "time_sample_method", "predict_x0",
    "predict_x0_v", "sample_mean", "beta_alpha", "beta_beta", "random_chunk",
    "class_dropout_prob",
})

# Current prope field -> (name it carried in the head-level prope block, default).
_LEGACY_PROPE_KEYS = {
    "prope_dim_ratio": ("prope_dim_ratio", 0.5),
    "base": ("base", 10000.0),
    "use_intrinsic": ("use_intrinsic", True),
    "translation_scale": ("translation_scale", 1.0),
    "slots_per_image": ("rope_slots_per_image", 512),
    "action_start": ("rope_action_start", 3072),
}


def _to_plain_dict(cfg):
    """Return a mutable plain-python copy of a config node.

    OmegaConf nodes are struct-locked, so rewriting the config tree needs a
    detached plain dict. Interpolations are resolved against the node's parent.
    """
    if OmegaConf.is_config(cfg):
        return OmegaConf.to_container(cfg, resolve=True)
    return copy.deepcopy(dict(cfg))


def _drop_keys(block, keys) -> List[str]:
    """Remove ``keys`` from ``block`` and return the ones that were present."""
    dropped = [k for k in keys if k in block]
    for key in dropped:
        block.pop(key)
    return dropped


def normalize_cogactv2_config(configs) -> Dict[str, Any]:
    """Return a plain-dict copy of ``configs`` rewritten to the current schema."""
    cfg = _to_plain_dict(configs)
    changes: List[str] = []

    if "action_chunk_size" not in cfg:
        assert "fwd_pred_next_n" in cfg, "model config requires 'action_chunk_size'"
        cfg["action_chunk_size"] = cfg.pop("fwd_pred_next_n")
        changes.append("fwd_pred_next_n -> action_chunk_size")

    assert "act_head" in cfg, "model config requires an 'act_head' block"
    act_head = cfg["act_head"]

    assert "type" in act_head, "act_head requires a 'type' field"
    head_type = act_head["type"]
    assert head_type in _HEAD_CONFIG_KEY, \
        f"act_head.type must be one of {sorted(_HEAD_CONFIG_KEY)}, got {head_type!r}"

    head_key = _HEAD_CONFIG_KEY[head_type]
    assert head_key in act_head, \
        f"act_head.type={head_type!r} requires an '{head_key}' block"
    head_cfg = act_head[head_key]

    _normalize_position_embedding(cfg, act_head, head_cfg, changes)
    _normalize_net(head_cfg, head_key, changes)

    dropped = _drop_keys(head_cfg, _REMOVED_HEAD_KEYS)
    if dropped:
        changes.append(f"dropped {head_key} fields resolved at build time: {dropped}")

    # Runs last: the sweep claims every key the current schema does not spell
    # out, so removed fields must already be gone.
    if head_type == "flow_matching":
        _normalize_loss_config(head_cfg, changes)

    if changes:
        overwatch.warning(
            "CogACTv2 config follows an older schema; normalized:\n  - "
            + "\n  - ".join(changes)
        )
    return cfg


def _normalize_position_embedding(cfg, act_head, head_cfg, changes):
    """Build ``act_head.position_embedding`` from the older PE switches.

    Two older shapes feed into it: ``act_head.pe_type`` plus a prope block
    under the head config, and — before ``pe_type`` existed — the
    ``typed_position_embedding.enabled`` flag.
    """
    if "position_embedding" not in act_head:
        if "pe_type" in act_head:
            pe_type = act_head.pop("pe_type")
            source = "act_head.pe_type"
        else:
            typed_pe = cfg.get("typed_position_embedding") or {}
            pe_type = "typed" if typed_pe.get("enabled", False) else "learnable"
            source = "typed_position_embedding.enabled"
        pe_cfg = {"pe_type": pe_type}
        legacy_prope = head_cfg.pop("prope", None)
        if legacy_prope is not None:
            pe_cfg["prope"] = {
                name: legacy_prope.get(legacy_name, default)
                for name, (legacy_name, default) in _LEGACY_PROPE_KEYS.items()
            }
            changes.append("head prope block -> act_head.position_embedding.prope")
        act_head["position_embedding"] = pe_cfg
        changes.append(f"{source} -> act_head.position_embedding.pe_type={pe_type!r}")

    typed_pe = cfg.get("typed_position_embedding")
    if isinstance(typed_pe, dict) and "enabled" in typed_pe:
        typed_pe.pop("enabled")
        changes.append(
            "dropped typed_position_embedding.enabled "
            "(superseded by act_head.position_embedding.pe_type)"
        )


def _normalize_net(head_cfg, head_key, changes):
    """Collect the backbone ctor kwargs into the head config's ``net:`` block."""
    if "net" not in head_cfg:
        head_cfg["net"] = {k: head_cfg.pop(k) for k in _NET_KEYS if k in head_cfg}
        changes.append(f"{head_key} flat backbone fields -> {head_key}.net")

    dropped = _drop_keys(head_cfg["net"], _REMOVED_NET_KEYS)
    dropped += _drop_keys(head_cfg, _REMOVED_NET_KEYS)
    if dropped:
        changes.append(f"dropped {head_key} fields no backbone accepts: {sorted(dropped)}")


def _normalize_loss_config(head_cfg, changes):
    """Collect the flat loss weights into ``flow_matching_config.loss_config``."""
    if "loss_config" in head_cfg:
        return
    swept = {k: head_cfg.pop(k) for k in list(head_cfg) if k not in _FLOW_HEAD_KEYS}
    assert swept, "flow_matching_config requires a 'loss_config' block"
    head_cfg["loss_config"] = swept
    changes.append(
        f"flow_matching_config flat loss fields -> loss_config: {sorted(swept)}"
    )
