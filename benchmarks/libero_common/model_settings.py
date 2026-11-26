"""Shared LIBERO / Plus / Pro model contract; no simulator dependencies.

The caller supplies a compatible checkpoint. Each benchmark protocol defines CFG
and execution length; this module shares loading, input and history settings.
"""

# The LIBERO-family adapter's input/inference contract.
DATASET_CLASS = "LiberoEpisodicDataset"
HISTORY_OFFSET = -30
ROBOT_CHUNK_SIZE = 16
SAMPLING_STEPS = 10
SAMPLER = "uniform"

# Manifest observation names map to simulator keys in model input order.
RGB_OBS_KEYS = {
    "agentview_rgb": "agentview_image",
    "eye_in_hand_rgb": "robot0_eye_in_hand_image",
}
STATE_OBS_KEYS = {
    "eef_pos": "robot0_eef_pos",
    "eef_quat": "robot0_eef_quat",
    "gripper_qpos": "robot0_gripper_qpos",
}
IMAGE_TYPES = (
    "IMAGE_HISTORY_HEAD",
    "IMAGE_HISTORY_RIGHT",
    "IMAGE_HEAD",
    "IMAGE_RIGHT",
)
# Protocols add their CFG values to both the loader options and client contract.
EXPECTED_MODEL_CONFIG = {
    "ema": True,
    "strict_load": True,
    "history_offset": HISTORY_OFFSET,
    "history_state": True,
    "robot_chunk": ROBOT_CHUNK_SIZE,
}

MODEL_OPTIONS = {
    "dataset_class": DATASET_CLASS,
    "has_left": False,
    "has_right": True,
    "use_bf16": False,
    "auto_cast_bf16": True,
    "num_ddim_steps": SAMPLING_STEPS,
    "sampler_type": SAMPLER,
    "attn_backend": "sdpa",
    # bf16_trim and fp32_trim remove the shared masked condition suffix.
    "inference_preset": "none",
}


BACKBONE_PIN = {
    "repo": "Alibaba-DAMO-Academy/RynnBrain1.1-2B",
    "revision": "36069aa841fc58f500d307316cbfdf379777ce8a",
}


def validate_checkpoint(checkpoint):
    """Require the original LIBERO pose/history convention used by the adapter."""
    dataset = checkpoint.config["train_dataset"]["datasets_params"][DATASET_CLASS]
    if dataset.get("data_version") != "old" or dataset["image_history"]["offsets"] != [HISTORY_OFFSET]:
        raise ValueError("Checkpoint does not match the audited observation/history contract")
