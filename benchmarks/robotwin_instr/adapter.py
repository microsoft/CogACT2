"""Legacy CogACT expert setup and native RoboTwin observation/action conversion."""
from copy import deepcopy
import random

import numpy as np

from benchmarks.robotwin.adapter import Model
from benchmarks.robotwin_instr.task_suite import episode as native

CAMERAS = ("head_camera", "left_camera", "right_camera")


def setup_episode(env, config, task, seed, split, record, recorder=None):
    """Run the expert for task metadata, then reset for policy evaluation.

    An expert that returns normally does
    not need to succeed. Do not call check_success here: Attribute's checker
    can run another expert and populate its pair cache. Actual exceptions still
    propagate. Policy rollouts retain the benchmark's native success checker.
    """
    random.seed(seed)
    env.setup_demo(now_ep_num=0, seed=seed, is_test=True, **config)
    if native.episode_mode(task, env) != record["mode"]:
        raise RuntimeError("Expert scene mode does not match the seed contract")
    info = deepcopy(env.play_once())
    record.update(expert_completed=True, expert_plan_success=bool(env.plan_success))
    env.close_env()
    if recorder is not None:
        recorder.expert(info)

    random.seed(seed)
    env.setup_demo(now_ep_num=0, seed=seed, is_test=True, **config)
    if native.episode_mode(task, env) != record["mode"]:
        raise RuntimeError("Policy scene mode does not match the seed contract")
    if task == "arm_select" and env._init_box_z is None:
        raise RuntimeError("arm_select did not initialize its policy success baseline")
    if hasattr(env, "start_policy_rollout"):
        env.start_policy_rollout()
    if hasattr(env, "policy_instruction"):
        instruction = env.policy_instruction(split)
        if env.mode != info.get("mode"):
            raise RuntimeError("Expert and policy modes differ")
    else:
        instruction = native.instruction_for(task, info, split, seed)
    env.set_instruction(instruction)
    record.update(instruction=instruction, step_limit=env.step_lim)
    obs = env.get_obs()
    return instruction, obs


def observation(raw, instruction):
    """Rename native fields; calibration and raw-tool frames are unchanged."""
    vision = {}
    for native, name in zip(CAMERAS, ("cam_head", "cam_left_wrist", "cam_right_wrist")):
        camera = raw["observation"][native]
        vision[name] = dict(color=camera["rgb"], intrinsic_matrix=camera["intrinsic_cv"],
                            extrinsics_matrix=camera["extrinsic_cv"])
    state = {}
    for arm in ("left", "right"):
        state[arm + "_ee_pose"] = raw["endpose"][arm + "_endpose"]
        state[arm + "_ee_joint_state"] = [raw["endpose"][arm + "_gripper"]]
    return dict(vision=vision, state=state, instruction=instruction)


def action_vector(action):
    """Native take_action(ee): left xyz/wxyz/grip, right xyz/wxyz/grip."""
    # Match the existing XPL -> native EE boundary's float32 targets.
    return np.concatenate([np.asarray(action[arm + field], dtype=np.float32)
                           for arm in ("left", "right")
                           for field in ("_ee_pose", "_ee_joint_state")])
