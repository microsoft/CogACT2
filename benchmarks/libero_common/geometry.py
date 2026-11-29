"""Read LIBERO camera and controller geometry without taking probe actions."""
from contextlib import contextmanager
from pathlib import Path

from scipy.spatial.transform import Rotation


@contextmanager
def calibration_environment(task, bddl_folder, image_size, control_mode):
    """Keep calibration reset/lifetime separate from the scored rollout environment."""
    from libero.libero.envs import OffScreenRenderEnv

    env = OffScreenRenderEnv(
        bddl_file_name=str(Path(bddl_folder) / task.problem_folder / task.bddl_file),
        camera_heights=image_size, camera_widths=image_size,
    )
    try:
        obs = env.reset()
        env.env.robots[0].controller.use_delta = control_mode == "delta"
        yield env, obs
    finally:
        env.close()


def read_geometry(env, obs, image_size):
    """Read the transform and normalized camera intrinsics used by model inputs."""
    from robosuite.utils.camera_utils import get_camera_intrinsic_matrix

    controller = env.env.robots[0].controller
    eef_to_controller = Rotation.from_quat(obs["robot0_eef_quat"]).as_matrix().T @ controller.ee_ori_mat
    intrinsics = []
    for camera in ("agentview", "robot0_eye_in_hand"):
        matrix = get_camera_intrinsic_matrix(env.env.sim, camera, image_size, image_size)
        matrix[:2] /= image_size
        intrinsics.append(matrix.tolist())
    return {"eef_to_controller": eef_to_controller.tolist(), "intrinsics": intrinsics,
            "image_shape": list(obs["agentview_image"].shape)}


def calibration(task, bddl_folder, image_size, control_mode):
    with calibration_environment(task, bddl_folder, image_size, control_mode) as (env, obs):
        return read_geometry(env, obs, image_size)
