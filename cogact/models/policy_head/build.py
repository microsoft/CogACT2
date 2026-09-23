"""Policy-head construction factories.

Centralizes the construction of the action-head backbone (``net``) so that
``FlowModel`` / ``DiffusionLoss`` are pure logic modules that take an
already-built ``net`` via dependency injection. Keeps action-head config,
loss config, and net config as three separable concerns.

The release build supports DiT backbones only.
"""

from __future__ import annotations

from typing import Any, Dict

from torch import nn

from cogact.models.policy_head.diffusion.models import DiT


def DiT_T(**kwargs):
    return DiT(depth=3, hidden_size=256, num_heads=4, **kwargs)
def DiT_S(**kwargs):
    return DiT(depth=6, hidden_size=384, num_heads=4, **kwargs)
def DiT_M(**kwargs):
    return DiT(depth=12, hidden_size=384, num_heads=6, **kwargs)
def DiT_B(**kwargs):
    return DiT(depth=12, hidden_size=768, num_heads=12, **kwargs)
def DiT_L(**kwargs):
    return DiT(depth=24, hidden_size=1024, num_heads=16, **kwargs)
def DiT_L_128(**kwargs):
    return DiT(depth=24, hidden_size=1024, num_heads=8, **kwargs)
def DiT_XL(**kwargs):
    return DiT(depth=28, hidden_size=1152, num_heads=16, **kwargs)


NET_MODELS = {
    'DiT-S': DiT_S,
    'DiT-M': DiT_M,
    'DiT-B': DiT_B,
    'DiT-T': DiT_T,
    'DiT-L': DiT_L,
    'DiT-L-128': DiT_L_128,
    'DiT-XL': DiT_XL,
}


def build_net(
    net_config: Dict[str, Any],
    *,
    token_size: int,
    action_dim: int,
    future_action_window_size: int,
    past_action_window_size: int = 0,
    cfg_type: str = "learnable_token",
    class_dropout_prob: float = 0.1,
    learn_sigma: bool = False,
    **extra_kwargs: Any,
) -> nn.Module:
    """Instantiate a DiT action-head backbone.

    ``net_config`` owns the yaml ``net:`` block: ``model_type`` and any other
    backbone constructor kwargs the user wants to set from yaml (``norm_type``,
    ``mlp_ratio``, ``ln_elementwise_affine``, ``attn_backend``,
    ``time_injection``, ...).

    ``extra_kwargs`` carries fields that must be resolved by the outer head
    (e.g. ``pe_config``, ``action_feature_length``, ``use_state``,
    ``max_sequence_length``) and are passed through to the backbone
    constructor.

    Under ``cfg_type == "attn_mask"``, condition dropout is applied by the
    outer head via the attention mask, so the backbone's inner
    ``LabelEmbedder`` must not register the ``uncondition`` parameter — we
    force ``class_dropout_prob=0`` on the backbone side.
    """
    net_config = dict(net_config)
    assert "model_type" in net_config, \
        "net_config requires 'model_type' (e.g. DiT-B, MoT-B)"

    model_type = net_config.pop("model_type")

    inner_dropout = class_dropout_prob if cfg_type == "learnable_token" else 0.0
    net_config["class_dropout_prob"] = inner_dropout

    for key, value in extra_kwargs.items():
        assert key not in net_config, \
            f"net kwarg {key!r} provided by both net_config and outer head"
        net_config[key] = value

    assert model_type in NET_MODELS, \
        f"Unknown net model_type={model_type!r}; available: {sorted(NET_MODELS)}"

    return NET_MODELS[model_type](
        token_size=token_size,
        action_dim=action_dim,
        future_action_window_size=future_action_window_size,
        past_action_window_size=past_action_window_size,
        learn_sigma=learn_sigma,
        **net_config,
    )
