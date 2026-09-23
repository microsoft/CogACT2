from scipy.spatial.transform import Rotation as R
import numpy as np
import torch
from cogact.datasets.utils.rotation_conversions import matrix_to_rotation_6d_ext, rotation_6d_to_matrix_ext

# Legacy name mapping for backward compatibility.
# Old names are silently mapped to new names so that existing configs/code keep working.
_TRANSLATION_LEGACY_MAP = {
    "sub_state": "global_init",
    "sub_prev": "global_prev",
}

_ROTATION_LEGACY_MAP = {
    "sub_state_delta_rot": "global_init",
    "sub_prev_delta_rot": "global_prev",
    "abs_rot_sub_state": "global_init_feat_diff",
}

def _normalize_translation_action_type(name):
    return _TRANSLATION_LEGACY_MAP.get(name, name)

def _normalize_rotation_action_type(name):
    return _ROTATION_LEGACY_MAP.get(name, name)

def detect_flip_in_quaternion(quaternions):
    if len(quaternions.shape) == 1:
        return quaternions
    for i in range(1, len(quaternions)):
        dot_product = np.dot(quaternions[i], quaternions[i - 1])
        if dot_product < 0:
            quaternions[i] = -quaternions[i]
    return quaternions

def get_rotation_feature_key_name(rotation_type="euler"):
    if rotation_type == "euler" or rotation_type is None:
        key_name = "EULER"
    elif rotation_type == "quaternion" or rotation_type == "quat":
        key_name = "QUAT"
    elif rotation_type.startswith("6d"):
        key_name = "6D"
    elif rotation_type == "matrix":
        key_name = "MAT"
    else:
        raise NotImplementedError(f"Unsupported rotation type: {rotation_type}")
    return key_name

def roation_matrix_to_1d_feature(rot_matrix, rotation_type="euler"):
    if isinstance(rot_matrix, list):
        rot_matrix = np.array(rot_matrix)
    if isinstance(rot_matrix, np.ndarray):
        rot_matrix_scipy = R.from_matrix(rot_matrix)
        rot_matrix_np = rot_matrix
    elif isinstance(rot_matrix, R):
        rot_matrix_scipy = rot_matrix
        rot_matrix_np = rot_matrix.as_matrix()
    else:
        raise ValueError("rot_matrix must be either a numpy array or a scipy Rotation object.")
    if rotation_type == "euler" or rotation_type is None:
        rot = rot_matrix_scipy.as_euler('xyz')
    elif rotation_type == "quaternion" or rotation_type == "quat":
        rot = rot_matrix_scipy.as_quat()
        rot = detect_flip_in_quaternion(rot)
    elif rotation_type.startswith("6d"):
        option = rotation_type.split('_')
        plane = "xy" if len(option) < 2 else option[1]
        rot = matrix_to_rotation_6d_ext(torch.from_numpy(rot_matrix_np), plane=plane).numpy()
    elif rotation_type == "matrix":
        rot = rot_matrix_np.reshape(-1, 9)
    else:
        raise NotImplementedError(f"Unsupported rotation type: {rotation_type}")
    return rot

def rotation_1d_feature_to_matrix(rot_feature, rotation_type="euler"):
    """
    Convert rotation features to rotation matrix representation.
    
    This function takes rotation data in various formats (Euler angles, quaternions, 
    or 6D rotation representation) and converts it to a 3x3 rotation matrix.
    
    Args:
        rot_feature (np.ndarray): The rotation feature vector. Shape depends on rotation_type:
            - For euler: (..., 3) representing XYZ Euler angles in radians
            - For quaternion: (..., 4) representing quaternion [x, y, z, w]
            - For 6d: (..., 6) representing 6D rotation representation
        rotation_type (str, optional): The type of rotation representation. 
            Defaults to "euler". Supported values:
            - "euler" or None: Euler angles (XYZ order)
            - "quaternion" or "quat": Quaternion representation
            - "6d" or "6d_<plane>_<vector>": 6D rotation representation with optional 
              plane specification (default "xy") and vector ordering (default "first")
    
    Returns:
        np.ndarray: Rotation matrix of shape (..., 3, 3)
    
    Raises:
        AssertionError: If rot_feature shape doesn't match expected dimensions for rotation_type
        NotImplementedError: If rotation_type is not supported
    
    Examples:
        >>> euler_angles = np.array([0.1, 0.2, 0.3])
        >>> rot_mat = get_rotation_matrix_from_feature(euler_angles, "euler")
        >>> print(rot_mat.shape)  # (3, 3)
        
        >>> quat = np.array([0, 0, 0, 1])  # Identity quaternion
        >>> rot_mat = get_rotation_matrix_from_feature(quat, "quaternion")
    """
    if rotation_type == "euler" or rotation_type is None:
        # Convert Euler angles (xyz order) to rotation matrix
        assert rot_feature.shape[-1] == 3
        rot_matrix = R.from_euler('xyz', rot_feature).as_matrix()
    elif rotation_type == "quaternion" or rotation_type == "quat":
        # Convert quaternion(xyzw order) to rotation matrix
        assert rot_feature.shape[-1] == 4
        rot_matrix = R.from_quat(rot_feature).as_matrix()
    elif rotation_type.startswith("6d"):
        # Convert 6D rotation representation to rotation matrix
        assert rot_feature.shape[-1] == 6
        option = rotation_type.split('_')
        # Parse optional plane specification (default: "xy")
        plane = "xy" if len(option) < 2 else option[1]
        # Parse optional vector ordering (default: "first")
        first_vector = "first" if len(option) < 3 else option[2]
        rot_matrix = rotation_6d_to_matrix_ext(torch.from_numpy(rot_feature), plane=plane, first_vector=first_vector).numpy()
    elif rotation_type == "matrix":
        # Directly reshape to rotation matrix
        assert rot_feature.shape[-1] == 9
        # Preserve original shape for proper dimensionality
        original_shape = rot_feature.shape[:-1]  # All dims except last
        # do svd to ensure it's a valid rotation matrix
        u, _, vh = np.linalg.svd(rot_feature.reshape(-1, 3, 3))
        rot_matrix = np.matmul(u, vh)
        # Restore original batch dimensions
        rot_matrix = rot_matrix.reshape(*original_shape, 3, 3)
    else:
        raise NotImplementedError(f"Unsupported rotation type: {rotation_type}")
    return rot_matrix

def joint_state_to_action(joint_state, joint_action_from_state_type="abs",
                          action_joint=None):
    """
    Convert joint angle state sequence to action representation.

    Args:
        joint_state: (n+1, D) absolute joint angle state trajectory
                     when action_joint is not None, shape is (n, D)
        joint_action_from_state_type: "abs" | "prev" | "init"
        action_joint: (n, D) optional, if provided used directly as absolute target

    Returns:
        joint_action: (n, D) converted action
    """
    if action_joint is not None:
        target = action_joint
        if joint_action_from_state_type == "abs":
            return target
        elif joint_action_from_state_type == "prev":
            return target - joint_state    # target[i] - state[i]
        elif joint_action_from_state_type == "init":
            return target - joint_state[0:1]  # target[i] - state[0]
        else:
            raise ValueError(f"Unknown joint_action_from_state_type: {joint_action_from_state_type}")
    else:
        target = joint_state[1:]
        ref_state = joint_state[:-1]
        if joint_action_from_state_type == "abs":
            return target
        elif joint_action_from_state_type == "prev":
            return target - ref_state
        elif joint_action_from_state_type == "init":
            return target - joint_state[0:1]
        else:
            raise ValueError(f"Unknown joint_action_from_state_type: {joint_action_from_state_type}")


def joint_action_to_state(joint_state_init, joint_action,
                          joint_action_from_state_type="abs"):
    """
    Convert action representation back to absolute joint angles (for inference).

    Args:
        joint_state_init: (D,) initial joint angle state (current state at inference)
        joint_action: (chunk_size, D) predicted action
        joint_action_from_state_type: "abs" | "prev" | "init"

    Returns:
        abs_joints: (chunk_size, D) absolute joint angle trajectory
    """
    if joint_action_from_state_type == "abs":
        return joint_action
    elif joint_action_from_state_type == "prev":
        # delta from previous -> cumulative sum + init
        return np.cumsum(joint_action, axis=0) + joint_state_init
    elif joint_action_from_state_type == "init":
        # delta from init -> just add init
        return joint_action + joint_state_init
    else:
        raise ValueError(f"Unknown joint_action_from_state_type: {joint_action_from_state_type}")


def state_to_action_1d_feature(trans, rot, translation_action_from_state_type="sub_state", rotation_action_from_state_type="sub_state_delta_rot", rotation_type="euler", action_trans=None, action_rot=None) -> np.ndarray:
    """
    Convert absolute state (and optionally separate action) trajectories to
    action representations for model input.

    When *action_trans* / *action_rot* are **not** supplied the function behaves
    exactly as before: *trans* and *rot* are treated as a state sequence of
    length n+1 and the action targets are derived as ``state[1:]`` while the
    reference states are ``state[:-1]`` (or ``state[0]``).

    When *action_trans* / *action_rot* **are** supplied they are used directly
    as the absolute action targets (T_{i+1}, R_{i+1}) while *trans* / *rot*
    are used as the reference state sequence (T_i, R_i).  Both sequences must
    have the same length n in this case.

    Args:
        trans (np.ndarray): Absolute translation state trajectory.
            Shape (n+1, 3) when action_trans is None, or (n, 3) when action_trans is provided.
        rot (np.ndarray): Absolute rotation state trajectory (rotation matrices).
            Shape (n+1, 3, 3) when action_rot is None, or (n, 3, 3) when action_rot is provided.
        translation_action_from_state_type (str): Method for computing translation actions.
            Supported values (new names preferred, old names still work):
            - "abs": Absolute target position T_{i+1}
            - "global_init" (old: "sub_state"): T_{i+1} - T_0 (displacement from initial, world frame)
            - "global_prev" (old: "sub_prev"): T_{i+1} - T_i (frame-to-frame, world frame)
            - "local_init": R_0^T @ (T_{i+1} - T_0) (displacement from initial, initial body frame)
            - "local_prev": R_i^T @ (T_{i+1} - T_i) (frame-to-frame, current body frame, SE(3)-invariant)
        rotation_action_from_state_type (str): Method for computing rotation actions.
            Supported values (new names preferred, old names still work):
            - "abs": Absolute target rotation R_{i+1}
            - "global_init" (old: "sub_state_delta_rot"): R_{i+1} @ R_0^{-1} (left-multiply delta from initial)
            - "global_prev" (old: "sub_prev_delta_rot"): R_{i+1} @ R_i^{-1} (left-multiply delta, frame-to-frame)
            - "global_init_feat_diff" (old: "abs_rot_sub_state"): feat(R_{i+1}) - feat(R_0) (feature space diff)
            - "local_init": R_0^T @ R_{i+1} (right-multiply delta from initial)
            - "local_prev": R_i^T @ R_{i+1} (right-multiply delta, frame-to-frame, SE(3)-invariant)
        rotation_type (str): Target rotation representation ("euler", "quat", "6d", etc.)
        action_trans (np.ndarray, optional): Absolute action translation targets of shape (n, 3).
            If None, derived from trans[1:].
        action_rot (np.ndarray, optional): Absolute action rotation matrices of shape (n, 3, 3).
            If None, derived from rot[1:].

    Returns:
        tuple: (trans_feature, rotation_key_name, rotation_feature)
    """
    # Normalize legacy names
    translation_action_from_state_type = _normalize_translation_action_type(translation_action_from_state_type)
    rotation_action_from_state_type = _normalize_rotation_action_type(rotation_action_from_state_type)
    
    if "local" in translation_action_from_state_type:
        assert translation_action_from_state_type == rotation_action_from_state_type, "Local translation and rotation action types must be the same since they both require the same reference frame (initial or previous)."

    # --- Decompose into reference state and action target ---
    if action_trans is None:
        # Derive from state sequence: state has length n+1
        trans_action = trans[1:]   # T_{i+1}  (n, 3)
        trans_state = trans[:-1]   # T_i      (n, 3)
    else:
        trans_action = action_trans  # T_{i+1}  (n, 3)
        trans_state = trans          # T_i      (n, 3)
    trans_init = trans[0]            # T_0      (3,)

    if action_rot is None:
        rot_action = rot[1:]    # R_{i+1}  (n, 3, 3)
        rot_state = rot[:-1]    # R_i      (n, 3, 3)
    else:
        rot_action = action_rot  # R_{i+1}  (n, 3, 3)
        rot_state = rot          # R_i      (n, 3, 3)
    rot_init = rot[0]            # R_0      (3, 3)

    # --- Translation ---
    if translation_action_from_state_type == "abs":
        trans_feature = trans_action
    elif translation_action_from_state_type == "global_init":
        trans_feature = trans_action - trans_init
    elif translation_action_from_state_type == "global_prev":
        assert trans_action.shape[0] == trans_state.shape[0], \
            f"trans_action and trans_state must have the same length for global_prev, got {trans_action.shape[0]} and {trans_state.shape[0]}"
        trans_feature = trans_action - trans_state
    elif translation_action_from_state_type == "local_init":
        # R_0^T @ (T_{i+1} - T_0) for each step
        diff = trans_action - trans_init  # (n, 3)
        trans_feature = np.matmul(rot_init.T, diff[..., np.newaxis]).squeeze(-1)  # (3,3) @ (n,3,1) -> (n,3,1) -> (n,3)
    elif translation_action_from_state_type == "local_prev":
        # R_i^T @ (T_{i+1} - T_i) for each step
        assert trans_action.shape[0] == trans_state.shape[0], \
            f"trans_action and trans_state must have the same length for local_prev, got {trans_action.shape[0]} and {trans_state.shape[0]}"
        diff = trans_action - trans_state  # (n, 3)
        rot_prev_T = np.transpose(rot_state, (0, 2, 1))  # (n, 3, 3)
        trans_feature = np.matmul(rot_prev_T, diff[..., np.newaxis]).squeeze(-1)  # (n,3,3) @ (n,3,1) -> (n,3)
    else:
        raise ValueError(f"Unsupported translation_action_from_state_type: {translation_action_from_state_type}")

    # --- Rotation ---
    rotation_key_name = get_rotation_feature_key_name(rotation_type)
    if rotation_action_from_state_type == "abs":
        rotation_feature = roation_matrix_to_1d_feature(rot_action, rotation_type)
    elif rotation_action_from_state_type == "global_init":
        # R_{i+1} @ R_0^{-1}  (left-multiply delta)
        rot_prev = R.from_matrix(rot_init)
        rot_next = R.from_matrix(rot_action)
        delta_rot = rot_next * rot_prev.inv()
        rotation_feature = roation_matrix_to_1d_feature(delta_rot, rotation_type)
    elif rotation_action_from_state_type == "global_prev":
        # R_{i+1} @ R_i^{-1}  (left-multiply delta, frame-to-frame)
        assert rot_action.shape[0] == rot_state.shape[0], \
            f"rot_action and rot_state must have the same length for global_prev, got {rot_action.shape[0]} and {rot_state.shape[0]}"
        rot_prev = R.from_matrix(rot_state)
        rot_next = R.from_matrix(rot_action)
        delta_rot = rot_next * rot_prev.inv()
        rotation_feature = roation_matrix_to_1d_feature(delta_rot, rotation_type)
    elif rotation_action_from_state_type == "global_init_feat_diff":
        # feat(R_{i+1}) - feat(R_0)  (feature space difference)
        action_rotation_feature = roation_matrix_to_1d_feature(rot_action, rotation_type)
        init_rotation_feature = roation_matrix_to_1d_feature(rot_init, rotation_type)
        rotation_feature = action_rotation_feature - init_rotation_feature
    elif rotation_action_from_state_type == "local_init":
        # R_0^T @ R_{i+1}  (right-multiply delta from initial)
        rot_prev = R.from_matrix(rot_init)
        rot_next = R.from_matrix(rot_action)
        delta_rot = rot_prev.inv() * rot_next
        rotation_feature = roation_matrix_to_1d_feature(delta_rot, rotation_type)
    elif rotation_action_from_state_type == "local_prev":
        # R_i^T @ R_{i+1}  (right-multiply delta, frame-to-frame)
        assert rot_action.shape[0] == rot_state.shape[0], \
            f"rot_action and rot_state must have the same length for local_prev, got {rot_action.shape[0]} and {rot_state.shape[0]}"
        rot_prev = R.from_matrix(rot_state)
        rot_next = R.from_matrix(rot_action)
        delta_rot = rot_prev.inv() * rot_next
        rotation_feature = roation_matrix_to_1d_feature(delta_rot, rotation_type)
    else:
        raise ValueError(f"Unsupported rotation_action_from_state_type: {rotation_action_from_state_type}")
    return trans_feature, rotation_key_name, rotation_feature

def action_1d_feature_to_state(trans_state, rot_state, trans_action, rot_action, translation_action_from_state_type="sub_state", rotation_action_from_state_type="sub_state_delta_rot", rotation_type="euler"):
    """
    Given the current state and action, compute the future state (inverse of state_to_action_1d_feature).

    Args:
        trans_state (np.ndarray): Current absolute 3D position, shape (3,).
        rot_state (np.ndarray): Current absolute rotation matrix, shape (3, 3).
        trans_action (np.ndarray): Translation action features, shape (n, 3).
        rot_action (np.ndarray): Rotation action features, shape (n, d).
        translation_action_from_state_type (str): See state_to_action_1d_feature for options.
        rotation_action_from_state_type (str): See state_to_action_1d_feature for options.
        rotation_type (str): Rotation representation format.

    Returns:
        tuple: (trans_future (n,3), rot_future (n,3,3)) - future absolute states.
    """
    # Normalize legacy names
    translation_action_from_state_type = _normalize_translation_action_type(translation_action_from_state_type)
    rotation_action_from_state_type = _normalize_rotation_action_type(rotation_action_from_state_type)

    trans_state = np.array(trans_state)

    # --- Rotation (computed first, needed by local_prev translation) ---
    if rotation_action_from_state_type == "abs":
        rot_future = rotation_1d_feature_to_matrix(rot_action, rotation_type)
    elif rotation_action_from_state_type == "global_init":
        # R_{i+1} = delta_rot @ R_0
        rot_prev = R.from_matrix(rot_state)
        delta_rot = R.from_matrix(rotation_1d_feature_to_matrix(rot_action, rotation_type))
        rot_future = (delta_rot * rot_prev).as_matrix()
    elif rotation_action_from_state_type == "global_prev":
        # R_{i+1} = delta_rot_i @ R_i  (cumulative)
        rot_future = []
        current_state = R.from_matrix(rot_state)
        for i in range(rot_action.shape[0]):
            delta_rot = R.from_matrix(rotation_1d_feature_to_matrix(rot_action[i], rotation_type))
            current_state = delta_rot * current_state
            rot_future.append(current_state.as_matrix())
        rot_future = np.array(rot_future)
    elif rotation_action_from_state_type == "global_init_feat_diff":
        # feat(R_{i+1}) = feat(R_0) + action
        rot_state_feat = roation_matrix_to_1d_feature(rot_state, rotation_type)
        abs_rot = rot_state_feat[None, :] + rot_action
        rot_future = rotation_1d_feature_to_matrix(abs_rot, rotation_type)
    elif rotation_action_from_state_type == "local_init":
        # R_{i+1} = R_0 @ delta_rot
        rot_prev = R.from_matrix(rot_state)
        delta_rot = R.from_matrix(rotation_1d_feature_to_matrix(rot_action, rotation_type))
        rot_future = (rot_prev * delta_rot).as_matrix()
    elif rotation_action_from_state_type == "local_prev":
        # R_{i+1} = R_i @ delta_rot_i  (cumulative)
        rot_future = []
        current_state = R.from_matrix(rot_state)
        for i in range(rot_action.shape[0]):
            delta_rot = R.from_matrix(rotation_1d_feature_to_matrix(rot_action[i], rotation_type))
            current_state = current_state * delta_rot
            rot_future.append(current_state.as_matrix())
        rot_future = np.array(rot_future)
    else:
        raise ValueError(f"Unsupported rotation_action_from_state_type: {rotation_action_from_state_type}")

    # --- Translation ---
    if translation_action_from_state_type == "abs":
        trans_future = trans_action
    elif translation_action_from_state_type == "global_init":
        # T_{i+1} = T_0 + action
        trans_future = trans_state[None, :] + trans_action
    elif translation_action_from_state_type == "global_prev":
        # T_{i+1} = T_i + action_i  (cumulative)
        trans_future = []
        current_state = trans_state.copy()
        for i in range(trans_action.shape[0]):
            current_state = current_state + trans_action[i]
            trans_future.append(current_state.copy())
        trans_future = np.array(trans_future)
    elif translation_action_from_state_type == "local_init":
        # T_{i+1} = R_0 @ action + T_0
        trans_future = np.matmul(rot_state, trans_action[..., np.newaxis]).squeeze(-1) + trans_state[None, :]
    elif translation_action_from_state_type == "local_prev":
        # T_{i+1} = R_i @ action_i + T_i  (cumulative, uses rot at each step)
        trans_future = []
        current_trans = trans_state.copy()
        current_rot = rot_state.copy()
        for i in range(trans_action.shape[0]):
            current_trans = current_rot @ trans_action[i] + current_trans
            trans_future.append(current_trans.copy())
            # Update rotation for next step (use recovered rot_future)
            if i < rot_future.shape[0] - 1:  # Not needed after last step
                current_rot = rot_future[i]
        trans_future = np.array(trans_future)
    else:
        raise ValueError(f"Unsupported translation_action_from_state_type: {translation_action_from_state_type}")

    return trans_future, rot_future


