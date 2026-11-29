"""RoboDojo evaluation protocol, CogACT model settings, and scheduling."""
import json
from pathlib import Path

# Evaluation protocol

PINS = json.loads((Path(__file__).parent / "setup/versions.json").read_text())
SEEDS = (0, 1, 2)
CONTROL_HZ = 25  # Native ARX X5 control rate for absolute dual-arm EE targets.

# The native evaluator enforces each task's horizon. RoboDojo's
# scripts/internal/summarize_result.py weights these five dimensions equally.
DIMENSIONS = {
    "Generalization": [
        "stack_bowls", "push_T", "pack_objects_into_box", "fold_clothes",
        "hang_mugs", "sweep_blocks", "pour_liquid_into_cup", "make_toast",
        "arrange_largest_number", "sort_nesting_dolls_by_size",
        "store_laptop_and_headphones", "stack_blocks",
    ],
    "Precision": [
        "fasten_screws", "plug_in_charger", "insert_tubes",
        "pour_balls_into_vase", "play_Xylophone", "deposit_coin",
        "insert_key", "build_tower",
    ],
    "Long-Horizon": [
        "put_bottles_into_dustbin", "fill_pen_holder", "classify_objects",
        "play_tic_tac_toe", "fill_egg_holder", "organize_table",
        "make_kong", "play_stacking_toy",
    ],
    "Memory": [
        "cover_blocks", "match_and_pick_from_conveyor", "swap_blocks",
        "swap_T", "press_by_number", "imitate_sorting_sequence",
    ],
    "Open": [
        "align_blocks", "general_pickup", "stack_blocks_by_language",
        "solve_equation", "classify_objects_by_language",
        "pick_from_conveyor_by_image", "store_tools_in_toolbox",
        "pour_by_language",
    ],
}
# Each generalization task splits its 50 layouts per seed between base and random layouts.
NATIVE_EPISODES = {task: 50 for tasks in DIMENSIONS.values() for task in tasks}
for base in DIMENSIONS["Generalization"]:
    NATIVE_EPISODES[base] = NATIVE_EPISODES[base + "_random"] = 25


# Model settings

CFG_BASELINE = "all_masked"
CFG_SCALE = 1.0  # Disables guidance, including vision-only CFG.
REQUIRE_EMA = True  # The shared release loader strictly loads weights_ema.pt.
ROBOT_CHUNK = 30
EXECUTE_STEPS = 20  # Execute this prefix of the predicted chunk before replanning.

SAMPLER = "uniform"
SAMPLING_STEPS = 10
ATTN_BACKEND = "sdpa"
POLICY_SEED = 42
SEED_SCHEME = "episode_control_step_v1"  # Hash the policy seed, task, eval seed, layout and frame.

BACKBONE_PIN = PINS["backbone"]  # RynnBrain 1.1-2B with a DiT-L action head.
DATASET = "UnifiedV2EpisodicDataset"
CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
IMAGE_TYPES = ("IMAGE_HISTORY_HEAD", "IMAGE_HEAD", "IMAGE_LEFT", "IMAGE_RIGHT", "IMAGE_INITIAL_HEAD")
HISTORY_OFFSET = -CONTROL_HZ  # HEAD observation one second before the current control frame.
RESIZE_SHORT_EDGE = 256
AUXILIARY_ROWS = 21  # The service drops these rows before returning the robot chunk.

# Options passed to CogACTService at startup.
MODEL_OPTIONS = {
    "dataset_class": DATASET,
    "cfg_baseline": CFG_BASELINE,
    "cfg_scale": CFG_SCALE,
    "sampler_type": SAMPLER,
    "num_ddim_steps": SAMPLING_STEPS,
    "attn_backend": ATTN_BACKEND,
    "use_bf16": False,  # FP32 model parameters.
    "auto_cast_bf16": True,
    "inference_preset": "none",
    "has_left": True,
    "has_right": True,
}

# Server metadata the evaluator checks before starting a rollout.
EXPECTED_MODEL_CONFIG = {
    "ema": REQUIRE_EMA,
    "strict_load": True,
    "cfg_baseline": CFG_BASELINE,
    "cfg_scale": CFG_SCALE,
    "sampler": SAMPLER,
    "num_ddim_steps": SAMPLING_STEPS,
    "attention": ATTN_BACKEND,
    "robot_chunk": ROBOT_CHUNK,
    "history_offset": HISTORY_OFFSET,
    "history_state": False,
    "image_types": list(IMAGE_TYPES),
    "requires_observation_frame_id": True,
    "resize_short_edge": RESIZE_SHORT_EDGE,
}


# Acceleration / scheduling

# Each worker runs one (task, seed) in a fresh simulator. Workers share the model server.
DEFAULT_SIM_WORKERS = 1
# At batch size 1 the server responds immediately. The wait applies to larger batches.
SERVER_OPTIONS = {"max_batch_size": 1, "batch_wait_ms": 20}


# Checkpoint validation

def validate_checkpoint(checkpoint):
    """Validate the checkpoint's observation and action settings for RoboDojo."""
    config = checkpoint.config
    model = config["model"]
    train_dataset = config["train_dataset"]
    params = train_dataset["datasets_params"]
    data = {**params["common"], **params[DATASET]}
    expected = {
        "action_space": "camera",
        "rotation_type": "6d",
        "add_state_gripper": True,
        "separate_robot_action_features": False,
        "action_chunk_size": ROBOT_CHUNK,
        "translation_action_from_state_type": "abs",
        "rotation_action_from_state_type": "abs",
        "resize_short_edge": RESIZE_SHORT_EDGE,
        "view_number": len(CAMERAS),
        "enable_history_image": True,
        "history_image_position": "prepend",
        "history_image_types": ["IMAGE_HISTORY_HEAD"],
    }
    for key, value in expected.items():
        if data.get(key) != value:
            raise ValueError(f"RoboDojo requires {key}={value!r}, found {data.get(key)!r}")

    first_frame = model.get("first_frame") or {}
    if (
        first_frame.get("enable") is not True
        or first_frame.get("t") != "relative"
        or first_frame.get("mode", "prepend") != "prepend"
        or data.get("image_history", {}).get("seconds") != 1
        or data.get("target_fps") not in (None, CONTROL_HZ)
        or train_dataset.get("post_processor", {}).get("instruction_lower", False)
    ):
        raise ValueError("RoboDojo requires 25 Hz control, the first head-camera frame "
                         "and the frame from one second earlier")

    head = model["act_head"]
    if (
        head["flow_matching_config"]["net"]["model_type"] != "DiT-L"
        or head["position_embedding"]["pe_type"] != "hwt_rope"
        or not head["position_embedding"]["rope"]["history_t_minus_one"]
        or model["action_chunk_size"] != AUXILIARY_ROWS + ROBOT_CHUNK
        or config.get("vla_prepend_rows") != AUXILIARY_ROWS
    ):
        raise ValueError("RoboDojo requires DiT-L with relative HWT RoPE, 21 auxiliary rows and 30 action rows")
