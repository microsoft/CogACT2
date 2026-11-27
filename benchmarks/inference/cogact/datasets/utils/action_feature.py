# Source: cogact/datasets/utils/action_feature.py

import numpy as np
import torch

class ActionFeature(object):
    HUMAN_LEFT_HAND = (0, 60)
    HUMAN_RIGHT_HAND = (60, 120)

    HUMAN_LEFT_TRANS = (0, 3)
    HUMAN_LEFT_ROT_EULER = (3, 6)
    HUMAN_LEFT_ROT_6D = (6, 12)
    HUMAN_LEFT_ROT_MAT = (6, 15)
    HUMAN_LEFT_MANO_EULER = (15, 60)
    HUMAN_LEFT_ROT = (3, 15)

    HUMAN_RIGHT_TRANS = (60, 63)
    HUMAN_RIGHT_ROT_EULER = (63, 66)
    HUMAN_RIGHT_ROT_6D = (66, 72)
    HUMAN_RIGHT_ROT_MAT = (66, 75)
    HUMAN_RIGHT_MANO_EULER = (75, 120)
    HUMAN_RIGHT_ROT = (63, 75)

    # Robot left hand: trans(3), joints(7), gripper(1), all rotations (euler+quat+6d+mat, 3+4+6+9=22)
    ROBOT_LEFT_TRANS = (122, 125)
    ROBOT_LEFT_JOINTS_6DOF = (125, 131)
    ROBOT_LEFT_JOINTS = (125, 132)
    ROBOT_LEFT_GRIPPER = (132, 133)
    ROBOT_LEFT_ROT_EULER = (133, 136)
    ROBOT_LEFT_ROT_QUAT = (136, 140) # in xyzw scalar-last order
    ROBOT_LEFT_ROT_6D = (140, 146)
    ROBOT_LEFT_ROT_MAT = (146, 155)
    ROBOT_LEFT_ROT = (133, 155)  # all rotation dims concatenated
    ROBOT_LEFT_XHAND = (155, 167)
    ROBOT_LEFT_ALL = (122, 167)

    # Robot right hand: trans(3), joints(7), gripper(1), all rotations (euler+quat+6d+mat, 3+4+6+9=22)
    ROBOT_RIGHT_TRANS = (167, 170)
    ROBOT_RIGHT_JOINTS_6DOF = (170, 176)
    ROBOT_RIGHT_JOINTS = (170, 177)
    ROBOT_RIGHT_GRIPPER = (177, 178)
    ROBOT_RIGHT_ROT_EULER = (178, 181)
    ROBOT_RIGHT_ROT_QUAT = (181, 185)
    ROBOT_RIGHT_ROT_6D = (185, 191)
    ROBOT_RIGHT_ROT_MAT = (191, 200)
    ROBOT_RIGHT_ROT = (178, 200)  # all rotation dims concatenated
    ROBOT_RIGHT_XHAND = (200, 212)
    ROBOT_RIGHT_ALL = (167, 212)

    PROGRESS = (269, 270)

    # --- 6D-rotation mode layout for human hands ---
    # When mano_rotation_type=="6d", each hand uses 99 dims:
    #   trans(3) + wrist_rot_6d(6) + mano_6d(15×6=90) = 99
    # Left  hand occupies [270, 369),  right hand [369, 468).
    # HUMAN_LEFT_HAND_6D = (270, 369)
    # HUMAN_LEFT_TRANS_6D = (270, 273)
    # HUMAN_LEFT_WRIST_ROT_6D = (273, 279)
    # HUMAN_LEFT_MANO_ROT_6D = (279, 369)

    # HUMAN_RIGHT_HAND_6D = (369, 468)
    # HUMAN_RIGHT_TRANS_6D = (369, 372)
    # HUMAN_RIGHT_WRIST_ROT_6D = (372, 378)
    # HUMAN_RIGHT_MANO_ROT_6D = (378, 468)

    LOCAL_LEFT_TRANS = (292, 295)
    LOCAL_LEFT_ROT_6D = (295, 301)
    LOCAL_RIGHT_TRANS = (301, 304)
    LOCAL_RIGHT_ROT_6D = (304, 310)

    ALL_FEATURES = (0, 470)

    # Unified v2 robot-space action slots. Rotation representations are exclusive.
    ROBOT_SPACE_LEFT_TRANS = (212, 215)
    ROBOT_SPACE_LEFT_ROT_EULER = (215, 218)
    ROBOT_SPACE_LEFT_ROT_QUAT = (218, 222)
    ROBOT_SPACE_LEFT_ROT_6D = (222, 228)
    ROBOT_SPACE_LEFT_ROT_MAT = (222, 231)
    ROBOT_SPACE_LEFT_ROT = (215, 231)

    ROBOT_SPACE_RIGHT_TRANS = (231, 234)
    ROBOT_SPACE_RIGHT_ROT_EULER = (234, 237)
    ROBOT_SPACE_RIGHT_ROT_QUAT = (237, 241)
    ROBOT_SPACE_RIGHT_ROT_6D = (241, 247)
    ROBOT_SPACE_RIGHT_ROT_MAT = (241, 250)
    ROBOT_SPACE_RIGHT_ROT = (234, 250)

    # ======= vision_task_v1 vision / cam-frame robot slots (250-265) =======
    # Used by workspace/yaobo/vision_task_v1/dataset.py to express
    # vision-task targets and synthetic camera-frame gripper trajectories.
    IMAGE_XY            = (250, 252)   # 2d   normalized image-plane coords (x/W, y/H)
    POINT_XYZ           = (252, 255)   # 3d   camera-frame xyz, meters
    CAM_ROBOT_RIGHT_TRANS   = (255, 258)   # 3d   cam-frame right EE translation, meters
    CAM_ROBOT_RIGHT_ROT_6D  = (258, 264)   # 6d   cam-frame right EE rotation (6D)
    CAM_ROBOT_RIGHT_GRIPPER = (264, 265)   # 1d   0 = open, 1 = close
    CAM_ROBOT_LEFT_TRANS    = (282, 285)   # 3d   cam-frame left EE translation, meters
    CAM_ROBOT_LEFT_ROT_6D   = (285, 291)   # 6d   cam-frame left EE rotation (6D)
    CAM_ROBOT_LEFT_GRIPPER  = (291, 292)   # 1d   0 = open, 1 = close

    # vision_task_v2 bbox_3d_pose_size supervision: OBB pose (t + R6D) + size.
    # Overlaps HUMAN_*_HAND_6D by column range but is never co-used with human
    # training in vision_task_v2 (masks are mutually exclusive at runtime).
    BBOX_3D_POSE_TRANS  = (270, 273)   # 3d  cam-frame OBB center, meters
    BBOX_3D_POSE_ROT_6D = (273, 279)   # 6d  rot6d of canonicalized R
    BBOX_3D_POSE_SIZE   = (279, 282)   # 3d  side lengths along canonical (x, y, z)

    # Suffix mapping for multi-type action slots
    TYPE_SUFFIX_MAP = {0: "", 1: "_T1", 2: "_T2"}

    @classmethod
    def feature_dict_to_numpy(cls, action_feature_dict):
        if len(action_feature_dict) == 0:
            return np.zeros((1, cls.ALL_FEATURES[1]), dtype=np.float32), np.zeros((1, cls.ALL_FEATURES[1]), dtype=bool)
        is_batch = True
        for key in action_feature_dict:
            if len(action_feature_dict[key].shape) == 1:
                action_feature_dict[key] = action_feature_dict[key][None, :]
                is_batch = False
        batch_size = next(iter(action_feature_dict.values())).shape[0]
        features = np.zeros((batch_size, cls.ALL_FEATURES[1]), dtype=np.float32)
        feature_mask = np.zeros((batch_size, cls.ALL_FEATURES[1]), dtype=bool)

        for key, value in action_feature_dict.items():
            assert len(value.shape) == 2
            start, end = getattr(cls, key)
            k = value.shape[1]
            features[:, start:start + k] = value
            feature_mask[:, start:start + k] = True
        if not is_batch:
            features = features[0]
            feature_mask = feature_mask[0]
        return features, feature_mask

    # @classmethod
    # def get_dict_from_concatenated_action_feature(cls, feature, feature_mask):
    #     action_feature_dict = {}
    #     consts = {
    #         name: getattr(cls, name)
    #         for name in dir(cls)
    #         if name.isupper() and "ALL" not in name
    #     }
    #     for key, (start, end) in consts.items():
    #         k = np.sum(feature_mask[0, start:end])
    #         if k == 0:
    #             continue
    #         action_feature_dict[key] = feature[:, start:start + k]
    #     return action_feature_dict

    @classmethod
    def feature_numpy_to_dict(cls, feature, feature_mask, keys=None):
        # 记录原始 shape（最后一维是特征维度）
        original_shape = feature.shape
        feature_dim = original_shape[-1]
        prefix_shape = original_shape[:-1]  # 前缀维度（如 B, T, ...）

        # reshape 成 (N, D) 统一处理
        feature = feature.reshape(-1, feature_dim)
        feature_mask = feature_mask.reshape(-1, feature_dim)
        N, D = feature.shape

        action_feature_dict = {}

        if keys is not None:
            consts = {key: getattr(cls, key) for key in keys}
        else:
            consts = {
                name: getattr(cls, name)
                for name in dir(cls)
                if name.isupper() and "ALL" not in name
                and isinstance(getattr(cls, name), tuple)
            }

        if keys is None:
            # The 6-DoF aliases overlap the first six dimensions of the 7-DoF
            # joint slots, so use the mask to emit only the matching key.
            for side in ("LEFT", "RIGHT"):
                full_key = f"ROBOT_{side}_JOINTS"
                six_dof_key = f"ROBOT_{side}_JOINTS_6DOF"
                if not hasattr(cls, full_key) or not hasattr(cls, six_dof_key):
                    continue
                full_start, full_end = getattr(cls, full_key)
                six_start, six_end = getattr(cls, six_dof_key)
                full_active = np.all(feature_mask[:, full_start:full_end])
                six_active = np.all(feature_mask[:, six_start:six_end])
                seventh_inactive = not np.any(feature_mask[:, six_end:full_end])
                if full_active:
                    consts.pop(six_dof_key, None)
                elif six_active and seventh_inactive:
                    consts.pop(full_key, None)

        for key, (start, end) in consts.items():
            mask_slice = feature_mask[:, start:end]  # shape: (N, d)
            if not np.all(mask_slice):
                continue
            k = int(mask_slice.sum(axis=1).max())  # 最大有效长度
            value = feature[:, start:start + k]    # shape: (N, k)

            # reshape 回 prefix_shape + (k,)
            new_shape = prefix_shape + (k,)
            value = value.reshape(new_shape)
            action_feature_dict[key] = value

        return action_feature_dict

    @classmethod
    def get_mask(cls, keys):
        mask = np.zeros((1, cls.ALL_FEATURES[1]), dtype=bool)
        for key in keys:
            start, end = getattr(cls, key)
            mask[0, start:end] = True
        return mask

    @classmethod
    def to_dict(cls):
        """Export all uppercase tuple attributes (dimension mappings) as a dict."""
        return {
            name: list(getattr(cls, name))
            for name in sorted(dir(cls))
            if name.isupper() and isinstance(getattr(cls, name), tuple)
        }

    @classmethod
    def from_dict(cls, d):
        """Restore dimension mapping attributes from a dict, removing old ones first."""
        # Remove all existing uppercase tuple attributes
        for name in list(vars(cls)):
            if name.isupper() and isinstance(getattr(cls, name, None), tuple):
                delattr(cls, name)
        # Set new attributes from dict
        for name, value in d.items():
            setattr(cls, name, tuple(value))

class StateFeature(ActionFeature):
    ALL_FEATURES = (0, 504)
    HUMAN_LEFT_BETA = (470, 480)
    HUMAN_RIGHT_BETA = (480, 490)
    FRANKA_GRIPPER = (490, 492)
    # Flange-frame fingertip positions for the parallel-jaw gripper, used by
    # vision_task_v1's robot-action tasks. 4 tips × 3 dims, ordered
    # (tip_left_open, tip_right_open, tip_left_closed, tip_right_closed).
    GRIPPER_SHAPE = (492, 504)

    @classmethod
    def action_feature_to_state_feature(cls, action_feature, action_mask):
        import numpy as np

        is_torch = "torch" in str(type(action_feature))

        total_F  = StateFeature.ALL_FEATURES[1]
        action_F = ActionFeature.ALL_FEATURES[1]

        out_shape = action_feature.shape[:-1] + (total_F,)

        # --- allocate ---
        if is_torch:
            state_feature = torch.zeros(
                out_shape,
                dtype=action_feature.dtype,
                device=action_feature.device
            )
            state_feature_mask = torch.zeros(
                out_shape,
                dtype=torch.bool,
                device=action_feature.device
            )
        else:
            state_feature = np.zeros(out_shape, dtype=action_feature.dtype)
            state_feature_mask = np.zeros(out_shape, dtype=bool)

        # --- fill ---
        state_feature[..., :action_F] = action_feature
        state_feature_mask[..., :action_F] = action_mask  # already bool

        return state_feature, state_feature_mask
