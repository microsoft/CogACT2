"""Sampling presets and first-frame conditioning for the shared CogACT policy head."""

import torch

from cogact.models.policy_head.build import build_net
from cogact.models.policy_head.diffusion.models import DiT
from cogact.models.policy_head.flow_policy import FlowModel as SharedFlowModel


def build_inference_net(net_config, *, first_frame, cfg_type, class_dropout_prob, **kwargs):
    """Load a shared DiT recipe with optional first-frame RoPE coordinates."""
    config = dict(net_config)
    # Older exports include explicit values for settings fixed by the shared DiT.
    for key, value in (("time_injection", "adaln"), ("adaln_style", "shared_mlp"), ("residual_init", "scaled")):
        if config.pop(key, value) != value:
            raise ValueError(f"CogACT2 inference requires {key}={value!r}")
    repeats = config.pop("loop_repeats", 1)
    if type(repeats) is not int or repeats != 1:
        raise ValueError("CogACT2 inference requires loop_repeats=1")
    start, end = config.pop("loop_start", None), config.pop("loop_end", None)
    config.pop("max_sequence_length", None)  # Only used by learned positional embeddings.
    net = build_net(config, cfg_type=cfg_type, class_dropout_prob=class_dropout_prob,
                    first_frame_t=first_frame["t"] if first_frame["enable"] else None, **kwargs)
    if (start, end) != (None, None) and not (type(start) is int and type(end) is int and 0 <= start < end <= net.depth):
        raise ValueError(f"loop_start and loop_end must specify an interval within the {net.depth} blocks")
    return net


def trim_condition_suffix(features, attn_mask, type_ids, patch_ij, visual_token_mask):
    """Remove a shared masked suffix while preserving interior holes and action positions."""
    if attn_mask is None or attn_mask.ndim != 2 or attn_mask.shape != features.shape[:2]:
        raise ValueError("Condition trimming requires a (B,L) mask matching features")
    metadata = (attn_mask, type_ids, patch_ij, visual_token_mask)
    if any(v is not None and v.shape[:2] != features.shape[:2] for v in metadata):
        raise ValueError("Condition metadata must match features before trimming")
    columns = torch.where(attn_mask.bool().any(dim=0))[0]
    end = int(columns[-1].item()) + 1 if columns.numel() else features.shape[1]
    return (features[:, :end], *(v[:, :end] if v is not None else None for v in metadata))


class FlowModel(SharedFlowModel):
    trim_condition_padding = False

    def enable_condition_trimming(self):
        if (not isinstance(self.net, DiT) or self.training or self.net.training or self.cfg_type != "attn_mask"
                or self.net.pe_config["pe_type"] != "hwt_rope" or self.net.attn_backend != "sdpa"):
            raise ValueError("Condition trimming requires eval-mode DiT, hwt_rope and SDPA with condition masks")
        self.trim_condition_padding = True

    def loss(self, *args, **kwargs):
        raise NotImplementedError("Use cogact/models/policy_head/flow_policy.py to compute the training loss")

    def sample(self, action_features, chunk_size, action_mask, sample_step, cfg_scale=1.0,
               sampler_type="uniform", rescale_t=1.0, polynomial_power=None, ground_truth_action=None,
               start_t=1.0, attn_mask=None, type_ids=None, patch_ij=None, rtc=None, auxiliary_condition=None,
               cfg_baseline="all_masked", visual_token_mask=None, inference_seeds=None, **kwargs):
        if self.trim_condition_padding:
            if self.training:
                raise RuntimeError("Condition trimming is inference-only")
            action_features, attn_mask, type_ids, patch_ij, visual_token_mask = trim_condition_suffix(
                action_features, attn_mask, type_ids, patch_ij, visual_token_mask,
            )
        return super().sample(
            action_features, chunk_size, action_mask, sample_step, cfg_scale, sampler_type, rescale_t, polynomial_power,
            ground_truth_action, start_t, attn_mask=attn_mask, type_ids=type_ids, patch_ij=patch_ij,
            rtc=rtc, auxiliary_condition=auxiliary_condition, cfg_baseline=cfg_baseline,
            visual_token_mask=visual_token_mask, inference_seeds=inference_seeds, **kwargs,
        )
