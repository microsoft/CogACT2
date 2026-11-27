"""RoboTwin XPL evaluation protocol, compatible CogACT EMA models, and scheduling."""
import json
from pathlib import Path

# Evaluation protocol: official task configs, expert admission and EE execution.
TASK_CONFIGS = ("demo_clean", "demo_randomized")
EPISODES = 100
SEED_START = 100000
ACTION_TYPE = "ee"
FREQUENCY = 30  # XPL observation metadata; does not override simulator control.
INSTRUCTION_CANDIDATES = 100  # Keep smoke and full runs on the same instructions.
# Horizons are read from upstream _eval_step_limit.yml, without overriding them.

# Model settings: world/raw-tool observations -> canonical camera-space model.
# The shared loader strictly loads weights_ema.pt with use_ema=True.
CFG_BASELINE = "visual_only"
CFG_SCALE = 1.5
DATASET_CLASS = "RobotwinEpisodicDataset"
HISTORY_OFFSET = -30
IMAGE_TYPES = ("IMAGE_HISTORY_0", "IMAGE_HEAD", "IMAGE_LEFT", "IMAGE_RIGHT")
CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
ROBOT_CHUNK_SIZE = 30
# Execute the first 20 predicted targets, then replan from the latest observation.
EXECUTE_STEPS = 20
MODEL_OPTIONS = {
    "dataset_class": DATASET_CLASS,
    "cfg_scale": CFG_SCALE, "cfg_baseline": CFG_BASELINE,
    "has_left": True, "has_right": True,
    "use_bf16": False, "auto_cast_bf16": True,
    "num_ddim_steps": 10, "sampler_type": "uniform", "attn_backend": "sdpa",
}
PINS = json.loads((Path(__file__).parent / "setup" / "versions.json").read_text())
BACKBONE_PIN = PINS["backbone"]
EXPECTED_MODEL_CONFIG = {
    "cfg_scale": CFG_SCALE, "cfg_baseline": CFG_BASELINE, "ema": True,
    "strict_load": True, "history_offset": HISTORY_OFFSET,
    "history_state": False, "robot_chunk": ROBOT_CHUNK_SIZE,
    "attention": "sdpa",
}


# Acceleration / scheduling

# Server-side batching is independent of sim count and model precision.
# Opt in with max_batch_size > 1; CLI --max-batch-size / --batch-wait-ms override.
SERVER_OPTIONS = {"max_batch_size": 1, "batch_wait_ms": 20}

DEFAULT_SIM_WORKERS = 1

# Keep task-level dispatch for an equivalent comparison with the original
# evaluation: preserve its seed selection order and evaluated episodes.
# Dispatch one whole (task_config, task) to each sim_worker.
# Within a task, try seeds in order until enough episodes pass the expert check.
# The official episode-parallel runner fills this quota as expert checks finish;
# faster candidates can take the slots, changing which episodes get evaluated.
# Result equivalence still needs validation. The tradeoff: sims can sit idle
# while slow tasks finish.
# Keep expert checks: this path has no seed cache, and expert output helps build
# the instruction. Skipping them would need a separate equivalence check.
# Queue order: CLI task-config, then task. Sims share one B1 server.
# --sim-workers overrides DEFAULT_SIM_WORKERS.


def validate_checkpoint(checkpoint):
    config = checkpoint.config
    params = config["train_dataset"]["datasets_params"]
    dataset = params[DATASET_CLASS]
    expected = {"action_space": "camera", "state_space": "camera",
                "translation_action_from_state_type": "abs",
                "rotation_action_from_state_type": "abs", "state_include_gripper": True}
    if any(params["common"].get(k) != v for k, v in expected.items()):
        raise ValueError("Checkpoint frame/state convention differs from the adapter")
    if (not dataset["unified_end_frame"] or dataset["image_history"]["offsets"] != [-30]
            or dataset["image_size"] != [352, 256] or dataset["instruction_prefix"] != ""
            or config["model"]["action_chunk_size"] - config["vla_prepend_rows"] != 30):
        raise ValueError("Checkpoint does not match the audited RoboTwin contract")
