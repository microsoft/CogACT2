"""Fixed LIBERO-plus evaluation protocol, CogACT settings, and scheduling.

These are reproduction settings, not tuning defaults. Keep the seed mapping,
view order and chunk/history lengths stable when reorganizing the code.
"""

# Evaluation protocol

# Perturbations render at 256 pixels; ordinary LIBERO uses 512.
RENDER_SIZE = 256

# Canonical suite order and task counts at the pinned upstream commit.
SUITE_COUNTS = {
    "libero_spatial": 2402,
    "libero_object": 2518,
    "libero_goal": 2591,
    "libero_10": 2519,
}
CATEGORIES = (
    "Camera Viewpoints", "Robot Initial States", "Language Instructions",
    "Light Conditions", "Background Textures", "Sensor Noise", "Objects Layout",
)


# CogACTPolicy emits absolute targets. Supporting another mode also requires
# matching action conversion and calibration; these are not independent toggles.
CONTROL_MODE = "absolute"
SETTLE_CONTROL_MODE = "delta"
# Common VLA evaluators wait 10 steps; LIBERO's original metric waits 5.
SETTLE_STEPS = 10
# Hold the arm with delta zeros and open the gripper during settling.
SETTLE_ACTION = (0.0,) * 6 + (-1.0,)

# One episode per perturbed task, with the upstream API's first initial state.
EPISODES = 1

# Merge success/episode counts before division; failures stay in the denominator.
# A full run includes all 10,030 tasks once, regardless of shard/category sizes.
SCORE_AGGREGATION = "sample_weighted"

# Step limit: follow benchmark default (600), read from the pinned LIBERO-plus
# libero/configs/eval/default.yaml at runtime. Count policy actions, excluding
# settling; no per-suite override.


def task_seed(base_seed, suite, task_id):
    """Give each canonical task a distinct model seed, independent of filtering."""
    offset = 0
    for name, count in SUITE_COUNTS.items():
        if name == suite and 0 <= task_id < count:
            return base_seed + offset + task_id
        offset += count
    raise ValueError("Unknown suite/task")


# Model settings

# Keep official language-perturbation instructions; strip bookkeeping from
# other task names at the model-input boundary.
INSTRUCTION_MODE = "instruction_fixed"

from benchmarks.libero_common import model_settings

# Release model: EMA weights, selected via --checkpoint; predict 16 robot actions.
CFG_BASELINE = "visual_only"
CFG_SCALE = 1.5
# Execute the first 8 predictions, then replan from the latest observation.
EXEC_STEPS = 8
# Resize 256 -> 512 with Lanczos before the model's own 256-pixel resize.
TRANSPORT_SIZE = 512

MODEL_OPTIONS = dict(model_settings.MODEL_OPTIONS, cfg_baseline=CFG_BASELINE, cfg_scale=CFG_SCALE)
EXPECTED_MODEL_CONFIG = dict(model_settings.EXPECTED_MODEL_CONFIG, cfg_baseline=CFG_BASELINE, cfg_scale=CFG_SCALE)


# Acceleration / scheduling

# Server-side batching is independent of sim count and model precision.
# Opt in with max_batch_size > 1; CLI --max-batch-size / --batch-wait-ms override.
SERVER_OPTIONS = {"max_batch_size": 1, "batch_wait_ms": 20}

DEFAULT_SIM_WORKERS = 1

# Dispatch unit: one complete perturbed (suite, task_id). EPISODES=1 makes each
# task job exactly one episode, using init_states[0]. Full selection has
# 2,402 + 2,518 + 2,591 + 2,519 = 10,030 dispatchable tasks and 10,030 episodes.
# evaluate.py uses a shared task queue; each free worker takes one perturbed
# task, creates its rollout environment, runs the episode, closes that environment,
# and takes another task. The worker process is reused across tasks.
# --sim-workers overrides DEFAULT_SIM_WORKERS; active sims are capped by selected task count.
# The queue follows the supplied suite and task ID order, defaulting to catalog
# order. Canonical task IDs keep model seeds independent of category filtering
# and dispatch order; completed results may arrive in a different order.
# After calibration, global RNGs reset to base_seed, and env.seed(base_seed) runs
# before reset for each task (default 42), regardless of worker reuse or count.
# The shared server defaults to B1. Extra sims overlap simulation/encoding;
# SERVER_OPTIONS or --max-batch-size explicitly enables FIFO model batching.
# The manifest records sim_workers, selected_tasks, config.eval.n_eval and
# model.batching; every completed task returns one episode result.
