"""LIBERO-family environment setup and episode loop, using upstream success signals.

Callers supply protocol settings, a policy and upstream-loaded initial states.
Observation/history/action adaptation lives in adapter.py.
"""
from pathlib import Path

from benchmarks.libero_common import model_settings


def build_eval_config(episodes, settings):
    """Build shared settings; each suite receives its own step limit before running."""
    if (settings.CONTROL_MODE, settings.SETTLE_CONTROL_MODE) != ("absolute", "delta"):
        raise ValueError("This LIBERO adapter requires absolute model actions and delta settling")

    from easydict import EasyDict
    from libero.libero import get_libero_path

    return EasyDict({
        "eval": {
            "n_eval": episodes,
            "control_mode": settings.CONTROL_MODE,
            "settle_control_mode": settings.SETTLE_CONTROL_MODE,
            "settle_steps": settings.SETTLE_STEPS,
            "settle_action": list(settings.SETTLE_ACTION),
        },
        "device": "cpu",
        "bddl_folder": get_libero_path("bddl_files"),
        "init_states_folder": get_libero_path("init_states"),
        "data": {
            "img_h": settings.RENDER_SIZE,
            "img_w": settings.RENDER_SIZE,
            "obs": {"modality": {"rgb": list(model_settings.RGB_OBS_KEYS),
                                 "low_dim": list(model_settings.STATE_OBS_KEYS)}},
            "obs_key_mapping": {**model_settings.RGB_OBS_KEYS, **model_settings.STATE_OBS_KEYS},
        },
    })


def evaluate_episodes(config, policy, task, init_states, env_seed=None):
    """Use upstream tasks with the selected settling and native absolute control.

    The upstream metric constructs its env internally without a controller-mode
    hook. This local loop uses its init-state order and done signal; settling
    follows the explicit settings in protocol.py.
    """
    from libero.libero.envs import OffScreenRenderEnv

    env = OffScreenRenderEnv(
        bddl_file_name=str(Path(config.bddl_folder) / task.problem_folder / task.bddl_file),
        camera_heights=config.data.img_h,
        camera_widths=config.data.img_w,
    )
    try:
        if env_seed is not None:
            env.seed(env_seed)
        success_steps = []
        for episode_index in range(config.eval.n_eval):
            env.reset()
            controller = env.env.robots[0].controller  # Reset may replace the controller.
            controller.use_delta = config.eval.settle_control_mode == "delta"
            policy.reset()
            obs = env.set_init_state(init_states[episode_index % len(init_states)])
            # Zero arm motion is a delta; the final component opens the gripper.
            for _ in range(config.eval.settle_steps):
                obs, _, _, _ = env.step(config.eval.settle_action)
            controller.use_delta = config.eval.control_mode == "delta"

            # One entry per episode, including timeouts. Never count settle steps.
            success_steps.append(None)
            for step in range(1, config.eval.max_steps + 1):
                obs, _, done, _ = env.step(policy.get_action(obs))
                # LIBERO's done is its original task-success predicate.
                if done:
                    success_steps[-1] = step
                    break
        return success_steps
    finally:
        env.close()
