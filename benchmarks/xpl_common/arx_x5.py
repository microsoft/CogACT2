"""Canonical ARX X5 tool poses and grippers shared by the dual-arm simulators."""
import numpy as np
from scipy.spatial.transform import Rotation


# Raw tool frame <-> training canonical frame; self-inverse, right-multiplied.
R_FIX = np.array([[0, 0, 1], [0, -1, 0], [1, 0, 0]])


def finite(value, shape, name):
    value = np.asarray(value)
    if value.shape != shape or not np.isfinite(value).all():
        raise ValueError(f"Invalid {name}: expected finite {shape}, got {value.shape}")
    return value


def canonical_state(obs):
    state = {}
    for arm in ("left", "right"):
        pose = finite(obs["state"][f"{arm}_ee_pose"], (7,), arm).astype(np.float32)
        if not np.isclose(np.linalg.norm(pose[3:]), 1, atol=1e-3):
            raise ValueError("Expected normalized wxyz quaternion")
        prefix = f"ROBOT_{arm.upper()}"
        state[prefix + "_TRANS"] = pose[:3].tolist()
        state[prefix + "_ROT_MAT"] = (Rotation.from_quat(pose[[4, 5, 6, 3]]).as_matrix() @ R_FIX).tolist()
        grip = finite(obs["state"][f"{arm}_ee_joint_state"], (1,), arm + " gripper").astype(np.float32)
        state[prefix + "_GRIPPER"] = (1 - grip).tolist()
    return state


def absolute_ee_actions(response, execute_steps, chunk_size):
    expected = dict(translation_type="abs", rotation_type="abs", action_space="camera",
                    camera_to_robot_converted=True, needs_step_by_step=False)
    if response.get("action_type_info") != expected:
        raise ValueError("Model action frame contract mismatch")
    actions = response["action"]
    for arm in ("LEFT", "RIGHT"):
        for field, shape in (("TRANS", (3,)), ("ROT_MAT", (3, 3)), ("GRIPPER", (1,))):
            finite(actions[f"ROBOT_{arm}_{field}"], (chunk_size, *shape), field)
    if not 1 <= execute_steps <= chunk_size:
        raise ValueError("Execution prefix exceeds the predicted chunk")
    result = []
    for index in range(execute_steps):
        action = {}
        for arm in ("left", "right"):
            prefix = f"ROBOT_{arm.upper()}"
            trans = actions[prefix + "_TRANS"][index]
            rotation = np.asarray(actions[prefix + "_ROT_MAT"][index]) @ R_FIX
            quat = Rotation.from_matrix(rotation).as_quat()[[3, 0, 1, 2]]
            action[arm + "_ee_pose"] = np.concatenate([trans, quat]).tolist()
            grip = float(np.asarray(actions[prefix + "_GRIPPER"][index]).reshape(-1)[0])
            action[arm + "_ee_joint_state"] = np.array([1 - grip], dtype=np.float32).tolist()
        result.append(action)
    return result
