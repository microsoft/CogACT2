# Source: cogact/models/vl_encoder/qwen_system_prompt.py

"""Camera-aware instruction prompt for Qwen feature extraction."""

import torch

from .feature_types import FeatureType
from ...utils.tensor_utils import move_masked_to_left, move_masked_to_left_ids


_VIEW_NAMES = {
    FeatureType.IMAGE_INITIAL_HEAD: "the first-person observation at the episode start",
    FeatureType.IMAGE_HEAD: "the first-person observation",
    FeatureType.IMAGE_LEFT: "the left-wrist close-up",
    FeatureType.IMAGE_RIGHT: "the right-wrist close-up",
    FeatureType.IMAGE_HISTORY_0: "the historical first-person observation",
    FeatureType.IMAGE_HISTORY_1: "the historical first-person observation",
    FeatureType.IMAGE_HISTORY_2: "the historical first-person observation",
    FeatureType.IMAGE_HISTORY_HEAD: "the historical first-person observation",
    FeatureType.IMAGE_HISTORY_LEFT: "the historical left-wrist close-up",
    FeatureType.IMAGE_HISTORY_RIGHT: "the historical right-wrist close-up",
    FeatureType.IMAGE_EXTRA_0: "the third person observation",
    FeatureType.IMAGE_EXTRA_1: "the third person observation",
    FeatureType.IMAGE_EXTRA_2: "the third person observation",
}


def _view_name(image_type, first_frame):
    if first_frame and image_type == FeatureType.IMAGE_HISTORY_HEAD:
        return "the historical first-person observation about a second ago"
    return _VIEW_NAMES[image_type]


def build_qwen_view_label(image_type):
    """Label a user image with the same description used in the system prompt."""
    description = _view_name(image_type, first_frame=True).removeprefix("the ")
    return f"\n{description[0].upper()}{description[1:]}:\n"


def build_qwen_system_prompt(image_types, agent_type="robot"):
    """Describe current and historical views in their supplied order.

    Args:
        image_types: Nonempty sequence of FeatureType image roles. Historical
            camera roles may repeat for multiple temporal observations.
        agent_type: Agent string, "robot" (default) or "human", selecting the
            effector description and instruction format.
    Returns:
        str: System instruction describing the views and requested trajectory.
    """
    assert image_types, "Qwen system prompt requires at least one camera view"
    current_views = [view for view in image_types if view not in (
        FeatureType.IMAGE_HISTORY_0, FeatureType.IMAGE_HISTORY_1,
        FeatureType.IMAGE_HISTORY_2, FeatureType.IMAGE_HISTORY_HEAD,
        FeatureType.IMAGE_HISTORY_LEFT, FeatureType.IMAGE_HISTORY_RIGHT,
        FeatureType.IMAGE_INITIAL_HEAD,
    )]
    if len(set(current_views)) != len(current_views):
        raise ValueError("Qwen system prompt requires distinct camera views")
    if agent_type not in ("human", "robot"):
        raise ValueError(f"Unsupported agent_type: {agent_type!r}")
    first_frame = FeatureType.IMAGE_INITIAL_HEAD in image_types
    views = " followed by ".join(_view_name(view, first_frame) for view in image_types)
    effector = "hand" if agent_type == "human" else "robot end effector"
    if any(view in image_types for view in (
        FeatureType.IMAGE_HEAD,
        FeatureType.IMAGE_EXTRA_0,
        FeatureType.IMAGE_EXTRA_1,
        FeatureType.IMAGE_EXTRA_2,
    )):
        details = (
            f"objects, their locations and graspable surfaces, each {effector}'s current "
            "pose and contact state, scene layout"
        )
    elif len(image_types) == 1:
        hand = "left" if image_types[0] == FeatureType.IMAGE_LEFT else "right"
        details = (
            f"the objects within reach, their graspable surfaces, and the {hand} "
            f"{effector}'s current pose and contact state"
        )
    else:
        details = (
            f"the objects within reach of each {effector}, their graspable surfaces, "
            f"and each {effector}'s current pose and contact state"
        )
    instruction = (
        'instruction "Left hand: <action>. Right hand: <action>."'
        if agent_type == "human" else "instruction"
    )
    trajectory_subject = "both hands" if agent_type == "human" else "the robot end effectors"
    # Keep the FullMoT legacy wording.
    return (
        f"Describe the key features of {views} ({details}), then explain how the user's "
        f"{instruction} should move each {effector} "
        "and modify its interaction with the scene. Predict the short-horizon "
        f"trajectory of {trajectory_subject} that executes the instruction consistently "
        "with the observation."
    )


def strip_qwen_system_tokens(vlm_output, n_system_tokens):
    """Remove per-sample prefixes and align all action-head features and metadata."""
    mask = vlm_output["attention_mask"]
    n_system_tokens = torch.as_tensor(n_system_tokens, device=mask.device)
    if (n_system_tokens.shape != (mask.shape[0],)
            or n_system_tokens.dtype != torch.long
            or not ((n_system_tokens > 0) & (n_system_tokens < mask.sum(1))).all()):
        raise ValueError("n_system_tokens must contain a valid positive prefix length per sample")
    keep = mask & (torch.arange(mask.shape[1], device=mask.device)[None] >= n_system_tokens[:, None])
    outputs = vlm_output["outputs"]
    outputs.hidden_states = tuple(move_masked_to_left(hidden, keep)[0] for hidden in outputs.hidden_states)
    for key, pad_value in (("inputs_embeds", 0), ("patch_ij", -1), ("patch_hw", 1)):
        if vlm_output[key] is not None:
            vlm_output[key], _ = move_masked_to_left(vlm_output[key], keep, pad_value=pad_value)
    vlm_output["type_ids"], vlm_output["attention_mask"] = move_masked_to_left_ids(
        vlm_output["type_ids"], keep, pad_value=FeatureType.OTHER,
    )
    return vlm_output
