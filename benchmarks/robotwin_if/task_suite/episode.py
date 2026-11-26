"""RoboTwin-Instr task loading, instruction generation and native episode verdicts.

Extracted from policies/xvla/eval.py and policies/evaluation.py at the revision
in ../setup/versions.json. See LICENSE for the upstream license.
"""
from copy import deepcopy
import os
from pathlib import Path
import random
import sys

from .if_benchmark.seed_contracts import RETIRED_TASKS, observed_mode

def load_task(target, task_name, task_config):
    if task_name in RETIRED_TASKS:
        raise ValueError(f"Task {task_name} is retired")
    # Reuse RoboTwin's config/embodiment resolution, without running collection.
    target = Path(target).resolve()
    os.chdir(target)
    sys.path[:0] = [str(target / "script"), str(target), str(target / "description/utils")]
    import collect_data
    captured = {}
    original = collect_data.run
    collect_data.run = lambda task, config: captured.update(task=task, config=deepcopy(config))
    try:
        collect_data.main(task_name=task_name, task_config=task_config)
    finally:
        collect_data.run = original
    config = captured["config"]
    config.update(eval_mode=True, render_freq=0, need_plan=True, save_data=False,
                  collect_data=False, eval_video_log=False, eval_video_save_dir=None,
                  policy_name="cogact", ckpt_setting="release")
    return captured["task"], config


def instruction_for(task, episode_info, split, seed):
    if split == "task-name":
        return task.replace("_", " ")
    from generate_episode_instructions import generate_episode_descriptions
    state = random.getstate()
    try:
        # Arm pairs share a template, changing only the instructed arm.
        paired = task == "arm_select"
        random.seed(seed // 2 if paired else seed)
        descriptions = generate_episode_descriptions(task, [episode_info["info"]], 1)[0][split]
    finally:
        random.setstate(state)
    if not descriptions:
        raise ValueError(f"No {split} instruction generated for {task}")
    return descriptions[0]


def episode_mode(task, env):
    if hasattr(env, "policy_instruction"):
        return env.mode
    return observed_mode(task, env)


def finalize_episode_success(env, record):
    """Finalize a normal rollout after its last complete action, never on error.

    Tasks with deferred verdicts can assess the full trace. All other tasks keep
    their existing early-success behavior. Call before serializing any artifacts.
    """
    succeeded_during_actions = record['success']
    finalize = getattr(env, 'finalize_policy_success', None)
    if finalize is not None:
        record['success'] = bool(finalize())
    record['status'] = 'success' if record['success'] else 'failure'
    record['termination'] = 'task_success' if succeeded_during_actions else 'action_limit'
