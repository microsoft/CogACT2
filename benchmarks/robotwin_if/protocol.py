"""RoboTwin-Instr evaluation with fixed scene/instruction blocks and a CogACT end-effector policy."""
import json
from pathlib import Path

from benchmarks.robotwin import protocol as robotwin_model

# Evaluation protocol
# The bundled RoboTwin-Instr files come from the release branch at the recorded commit.
PINS = json.loads((Path(__file__).parent / "setup/versions.json").read_text())
MANIFEST_DIRECTORY = "seed-manifests/20-blocks"
BLOCKS = 20  # Six tasks, 120 balanced blocks, 460 episodes.
INSTRUCTION_TYPE = "unseen"
# Run play_once for task metadata/instructions, then reset the SAME seed for
# the model. A normal expert return is sufficient, even when plan_success is
# false. Do not call the
# expert success checker or retry a negative verdict. Real exceptions invalidate
# the run. The upstream RoboTwin-Instr evaluator also checks expert success.
# Manifest seeds were already qualified; a later expert replay can fail on a
# valid seed. Its planning/task verdict must not prevent model evaluation.
EXPERT_MODE = "initialize_only"
ACTION_TYPE = "ee"  # Absolute world/raw-tool xyz + wxyz + normalized gripper.
# Step limit: follow benchmark default; no horizon override.
# Read each task's action_limit from seed-manifests/20-blocks/suite.yml,
# falling back to tasks/envs/_if_eval.py::IF_EVAL_STEP_LIMITS in pinned upstream.
# Current defaults: press_lift_stapler=250; pick_diverse_object=400;
# attribute_select=400; arm_select=400; stack_sequence=1200; place_relative=400.
# One step is one policy env.take_action() call, not an inference or physics step.
# Expert initialization is followed by a reset and does not consume this budget.
# Check the budget before every action, including within an EXECUTE_STEPS chunk.
# Read tasks, seeds and modes from upstream.
# No seed refill or expert-based filtering. Native POLICY success checkers,
# including Attribute's pair gate, stay unchanged. Policy failures count once.
# Score: modes equally weighted within each task, then six tasks equally weighted.

# Model settings
# Share RoboTwin's camera/tool convention. --checkpoint selects a compatible
# model and the public server records its actual identity.
CFG_BASELINE = "visual_only"
CFG_SCALE = 1.5
ROBOT_CHUNK_SIZE = 30
EXECUTE_STEPS = 20
HISTORY_OFFSET = robotwin_model.HISTORY_OFFSET
IMAGE_TYPES = robotwin_model.IMAGE_TYPES
BACKBONE_PIN = robotwin_model.BACKBONE_PIN
validate_checkpoint = robotwin_model.validate_checkpoint
MODEL_OPTIONS = {**robotwin_model.MODEL_OPTIONS,
                 "cfg_baseline": CFG_BASELINE, "cfg_scale": CFG_SCALE}
EXPECTED_MODEL_CONFIG = dict(robotwin_model.EXPECTED_MODEL_CONFIG)
EXPECTED_MODEL_CONFIG.update(cfg_baseline=CFG_BASELINE, cfg_scale=CFG_SCALE,
                             robot_chunk=ROBOT_CHUNK_SIZE)
# The common loader explicitly uses use_ema=True and strict=True.

# Acceleration / scheduling

# Server-side batching is independent of sim count and model precision.
# Opt in with max_batch_size > 1; CLI --max-batch-size / --batch-wait-ms override.
SERVER_OPTIONS = {"max_batch_size": 1, "batch_wait_ms": 20}
# Share RoboTwin's default simulator count; --sim-workers overrides it.
DEFAULT_SIM_WORKERS = robotwin_model.DEFAULT_SIM_WORKERS
DISPATCH_LEVEL = "block"
# Dispatch one complete (task, block) to a fresh sim process. Its 2–8 episodes
# run in original manifest order, sharing Attribute's paired-expert cache.
# Full suite: 6 tasks x 20 blocks = 120 work items. --sim-workers caps concurrent
# block processes across the selected tasks.
# Submit --block-keys in the given order. With --tasks, submit each task's
# blocks in manifest order. The default task order comes from the suite manifest.
# No seed refill. Block isolation changes the reference's per-task cache lifetime;
# source/seed/score contracts stay fixed, but score equivalence needs validation.
# One B1 HTTP server; model history is local to each sim, RNG keyed by seed/chunk.
# This isolates model sampling from scheduling, not cuRobo's oracle nondeterminism.
