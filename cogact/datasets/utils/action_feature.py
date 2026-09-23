import numpy as np
import torch

class ActionFeature(object):
    # Robot left hand: trans(3), joints(7), gripper(1), all rotations (euler+quat+6d+mat, 3+4+6+9=22)
    ROBOT_LEFT_TRANS = (122, 125)
    ROBOT_LEFT_JOINTS = (125, 132)
    ROBOT_LEFT_GRIPPER = (132, 133)
    ROBOT_LEFT_ROT_EULER = (133, 136)
    ROBOT_LEFT_ROT_QUAT = (136, 140) # in xyzw scalar-last order
    ROBOT_LEFT_ROT_6D = (140, 146)
    ROBOT_LEFT_ROT_MAT = (146, 155)
    ROBOT_LEFT_ROT = (133, 155)  # all rotation dims concatenated
    ROBOT_LEFT_ALL = (122, 167)

    # Robot right hand: trans(3), joints(7), gripper(1), all rotations (euler+quat+6d+mat, 3+4+6+9=22)
    ROBOT_RIGHT_TRANS = (167, 170)
    ROBOT_RIGHT_JOINTS = (170, 177)
    ROBOT_RIGHT_GRIPPER = (177, 178)
    ROBOT_RIGHT_ROT_EULER = (178, 181)
    ROBOT_RIGHT_ROT_QUAT = (181, 185)
    ROBOT_RIGHT_ROT_6D = (185, 191)
    ROBOT_RIGHT_ROT_MAT = (191, 200)
    ROBOT_RIGHT_ROT = (178, 200)  # all rotation dims concatenated
    ROBOT_RIGHT_ALL = (167, 212)

    PROGRESS = (269, 270)

    ALL_FEATURES = (0, 470)
    
    # ======= Type 1 slots (212+): secondary action type =======
    # Used when rotation_type / translation_action_from_state_type contain "+"
    # e.g. "6d+euler" means type0=6d (existing RIGHT slots), type1=euler (T1 slots)
    ROBOT_RIGHT_TRANS_T1     = (212, 215)    # 3d  type1 translation
    ROBOT_RIGHT_ROT_EULER_T1 = (215, 218)    # 3d  type1 euler rotation
    ROBOT_RIGHT_ROT_QUAT_T1  = (218, 222)    # 4d  type1 quat rotation
    ROBOT_RIGHT_ROT_6D_T1    = (222, 228)    # 6d  type1 6d rotation
    ROBOT_RIGHT_ROT_MAT_T1   = (222, 231)    # 9d  type1 mat rotation (overlaps 6D start)
    ROBOT_RIGHT_ROT_T1       = (215, 231)    # 16d type1 rotation union

    # ======= Type 2 slots (231+): reserved for future =======
    ROBOT_RIGHT_TRANS_T2     = (231, 234)    # 3d  type2 translation
    ROBOT_RIGHT_ROT_EULER_T2 = (234, 237)    # 3d  type2 euler rotation
    ROBOT_RIGHT_ROT_QUAT_T2  = (237, 241)    # 4d  type2 quat rotation
    ROBOT_RIGHT_ROT_6D_T2    = (241, 247)    # 6d  type2 6d rotation
    ROBOT_RIGHT_ROT_MAT_T2   = (241, 250)    # 9d  type2 mat rotation (overlaps 6D start)
    ROBOT_RIGHT_ROT_T2       = (234, 250)    # 16d type2 rotation union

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
    FRANKA_GRIPPER = (490, 492)
    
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
