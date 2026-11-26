"""Four-dimensional LIBERO-Pro protocol, CogACT settings, and scheduling.

Keep canonical suite IDs, init-row identity and model seed mapping stable.
Whole-task dispatch preserves environment reuse and sequential reset history.
"""

# Evaluation protocol

BASE_SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
DIMENSIONS = {"Obj": "object", "Pos": "swap", "Sem": "lan", "Task": "task"}
MAX_STEPS = dict(zip(BASE_SUITES, (220, 280, 300, 520)))
EPISODES = 50  # Default per task; --episodes can select a shorter init-row prefix.
SEED = 7
RENDER_SIZE = 256
CONTROL_MODE = "absolute"
SETTLE_CONTROL_MODE = "delta"
SETTLE_STEPS = 10
SETTLE_ACTION = (0.0,) * 6 + (-1.0,)


def suite_name(base_suite, dimension):
    return base_suite + "_" + DIMENSIONS[dimension]


# Canonical benchmark suite order, also used by the model seed mapping below.
SUITES = {
    suite_name(base, dimension): (base, dimension)
    for dimension in DIMENSIONS for base in BASE_SUITES
}


def task_seed(seed, suite, task_id):
    """Keep model sampling independent of CLI order and worker count."""
    return seed + list(SUITES).index(suite) * 10 + task_id


def parse_task_key(key):
    """Decode an exact task selection, e.g. libero_10_object:3."""
    suite, separator, task = key.rpartition(":")
    if not separator or suite not in SUITES or not task.isdecimal() or not 0 <= int(task) < 10:
        raise ValueError("Expected a canonical Pro suite:task_id with task_id in 0..9")
    return suite, int(task)


# Model settings

from benchmarks.libero_common import model_settings

# EMA weights are selected via --checkpoint; predict 16 robot actions.
CFG_BASELINE = "visual_only"
CFG_SCALE = 1.5
EXEC_STEPS = 8  # Execute the first 8 of 16 predicted actions before replanning.
TRANSPORT_SIZE = None  # Send rendered pixels without resizing in the adapter.

MODEL_OPTIONS = dict(model_settings.MODEL_OPTIONS, cfg_baseline=CFG_BASELINE, cfg_scale=CFG_SCALE)
EXPECTED_MODEL_CONFIG = dict(model_settings.EXPECTED_MODEL_CONFIG, cfg_baseline=CFG_BASELINE, cfg_scale=CFG_SCALE)


# Acceleration / scheduling

# Server-side batching is independent of sim count and model precision.
# Opt in with max_batch_size > 1; CLI --max-batch-size / --batch-wait-ms override.
SERVER_OPTIONS = {"max_batch_size": 1, "batch_wait_ms": 20}

DEFAULT_SIM_WORKERS = 1

# Dispatch unit: one complete (dimension, base suite, task_id); 160 tasks x 50
# episodes = 8,000 episodes. Each task reuses one environment for init rows 0..49.
# Reset global RNG before creating the rollout env and call env.seed(base_seed)
# once per task (default 7). Sequential resets retain the task's RNG progression;
# episodes are not split.
# --sim-workers overrides DEFAULT_SIM_WORKERS; active sims are capped by selected tasks.
# Submit exact --task-keys in the given order, or iterate dimensions, suites
# and task IDs in selection order. Each free worker takes the next whole task.
# The shared server defaults to B1. Extra sims overlap simulation/encoding;
# SERVER_OPTIONS or --max-batch-size explicitly enables FIFO model batching.
# The manifest records dispatch_level/units, environment_lifecycle, sim_workers,
# task_schedule and model.batching. Model seed identity is independent of workers.
