"""Fixed LIBERO evaluation protocol, CogACT settings, and acceleration behavior.

These are reproduction settings, not tuning defaults. Keep the seed mapping,
view order and chunk/history lengths stable when reorganizing the code.
"""

# Evaluation protocol

# This canonical order defines task seeds independently of dispatch order.
SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
EPISODES = 50  # Per task in evaluate mode.
SEED = 42  # Base for simulator task seeds and CogACT action-sampling seeds.

RENDER_SIZE = 512

# CogACTPolicy emits absolute targets. Supporting another mode also requires
# matching action conversion and calibration; these are not independent toggles.
CONTROL_MODE = "absolute"
SETTLE_CONTROL_MODE = "delta"
# Common VLA evaluators wait 10 steps; LIBERO's original metric waits 5.
SETTLE_STEPS = 10
# Hold the arm with delta zeros and open the gripper during settling.
SETTLE_ACTION = (0.0,) * 6 + (-1.0,)

# Step limit: follow benchmark default (600), read from the pinned LIBERO
# libero/configs/eval/default.yaml at runtime. Count policy actions, excluding
# settling; --max-steps explicitly overrides this default when requested.


def task_seed(base_seed, suite, task_id):
    """Use the canonical suite index so sharding and CLI ordering do not change seeds."""
    return base_seed + SUITES.index(suite) * 10 + task_id


# Model settings

from benchmarks.libero_common import model_settings

# Release model: EMA weights, selected via --checkpoint; predict 16 robot actions.
CFG_BASELINE = "visual_only"
CFG_SCALE = 1.5
# Execute the first 8 predictions, then replan from the latest observation.
EXEC_STEPS = 8
TRANSPORT_SIZE = None  # Send rendered pixels; the model resizes to 256.

# The server and client use the same protocol values; shared defaults remain reusable.
MODEL_OPTIONS = dict(model_settings.MODEL_OPTIONS, cfg_baseline=CFG_BASELINE, cfg_scale=CFG_SCALE)
EXPECTED_MODEL_CONFIG = dict(model_settings.EXPECTED_MODEL_CONFIG, cfg_baseline=CFG_BASELINE, cfg_scale=CFG_SCALE)


# Acceleration / scheduling

# Server-side batching is independent of sim count and model precision.
# Opt in with max_batch_size > 1; CLI --max-batch-size / --batch-wait-ms override.
SERVER_OPTIONS = {"max_batch_size": 1, "batch_wait_ms": 20}

DEFAULT_SIM_WORKERS = 1

# Dispatch unit: one complete (suite, task_id), including all requested episodes.
# evaluate.py uses a shared task queue; each free worker takes one task and runs
# its episodes sequentially from index 0 before taking another. Environment RNG
# advances within the task, so splitting episodes requires a separate seed/state
# design; it is not an interchangeable scheduling option.
# --sim-workers overrides DEFAULT_SIM_WORKERS; active sims are capped by selected tasks.
# Submit suites and their task IDs in CLI order, defaulting to SUITES and ascending IDs.
# The shared server defaults to B1. Extra sims overlap simulation/encoding;
# SERVER_OPTIONS or --max-batch-size explicitly enables FIFO model batching.
# The manifest records sim_workers, task_schedule and model.batching.
