# Source: cogact/inference/extra_params.py

"""Build legacy extra-feature inputs for model inference.

This module is expected to be gradually removed. Camera geometry such as FOV,
intrinsics, and extrinsics should eventually be injected through RoPE-based
position encoding instead of being encoded as additional features.
"""

import numpy as np
import torch

from ..datasets.utils.action_feature import ActionFeature, StateFeature
from ..datasets.utils.action_state_transform import (
    get_rotation_feature_key_name,
    roation_matrix_to_1d_feature,
)
from ..utils.camera_utils import (
    compute_fov_from_normalized_intrinsic,
    pad_fov_views,
    world_3d_to_camera_3d,
)


def find_view_index(image_types, target_name, default=None):
    """Locate the unique view matching ``target_name``."""
    if image_types is None:
        if default is not None:
            return default
        raise AssertionError(f"image_types is required to locate {target_name}")
    matches = []
    for i, image_type in enumerate(image_types):
        name = image_type.name if hasattr(image_type, "name") else str(image_type)
        if name.upper() == target_name.upper():
            matches.append(i)
    if len(matches) == 1:
        return matches[0]
    if not matches and default is not None:
        return default
    raise AssertionError(
        f"image_types must contain exactly one {target_name}, found {len(matches)}"
    )


def _fov_view_number(configs, dataset_class):
    """Return the number of views expected by the legacy FOV encoder."""
    dataset_params = configs.get("train_dataset", {}).get("datasets_params", {})
    for key in (dataset_class, "common"):
        view_number = dataset_params.get(key, {}).get("view_number")
        if view_number is not None:
            return int(view_number)
    return 1


def construct_extra_params(configs, dataset_class, extra_encoder_configs,
                           norm_manager, intrinsics_per_view, extrinsics_per_view,
                           image_types, state, image_list, T_ref_list=None,
                           verbose=False, **kwargs):
    """Construct legacy extra-encoder inputs, keeping the last three FOV views
    when a three-view encoder receives additional prepended history intrinsics.
    After normalization, zero-pad FOV to the encoder's configured num_tokens
    capacity when present, matching training collator padding.

    Args:
        configs: Mapping of model and training dataset configuration.
        dataset_class: Dataset name used to resolve view count and normalization.
        extra_encoder_configs: Mapping of enabled encoder names to settings.
        norm_manager: Normalization manager used by encoders requesting scaling.
        intrinsics_per_view: Normalized camera intrinsics (B,V,3,3), or None
            when no enabled encoder requires them. Bridge and RT1 use their
            training datasets' zero FOV without camera calibration.
        extrinsics_per_view: World-to-camera matrices (B,V,4,4), or None
            when no enabled encoder requires them.
        image_types: Per-sample view tags (B,V) identifying head and wrist views.
        state: List of B robot-state mappings used for pose features.
        image_list: Batched images; determines B when state is empty.
        T_ref_list: Optional B world-to-reference matrices (4,4); None uses world.
        verbose: Whether to print constructed input names; defaults to False.
        **kwargs: Optional history_action arrays passed to the history encoder.

    Returns:
        Dict of CUDA tensors keyed by encoder input name, with leading batch
        dimension B and encoder-specific feature dimensions, plus optional masks.
    """
    extra_kwargs = {}
    B = len(state) if state else len(image_list)

    def _get_head(b):
        idx = find_view_index(
            image_types[b] if image_types is not None else None,
            "IMAGE_HEAD", default=None,
        )
        K = np.asarray(intrinsics_per_view[b][idx], dtype=np.float32) if intrinsics_per_view is not None else None
        E = np.asarray(extrinsics_per_view[b][idx], dtype=np.float32) if extrinsics_per_view is not None else None
        return idx, K, E

    def _get_gripper(b):
        idx = find_view_index(
            image_types[b] if image_types is not None else None,
            "IMAGE_RIGHT", default=None,
        )
        K = np.asarray(intrinsics_per_view[b][idx], dtype=np.float32) if intrinsics_per_view is not None else None
        E = np.asarray(extrinsics_per_view[b][idx], dtype=np.float32) if extrinsics_per_view is not None else None
        return idx, K, E

    def _cam_in_ref(world2cam, b):
        """Return cam2ref, falling back to cam2world without a reference transform."""
        c2w = np.linalg.inv(world2cam).astype(np.float32)
        if T_ref_list is None:
            return c2w
        return (T_ref_list[b].astype(np.float32) @ c2w).astype(np.float32)

    for name, cfg in extra_encoder_configs.items():
        if name == "fov":
            if dataset_class in ("BridgeEpisodicDataset", "RT1EpisodicDataset"):
                # These datasets emit a raw zero FOV, including when use_norm is enabled.
                fov_tensor = np.zeros((B, 1, 2), dtype=np.float32)
                if "num_tokens" in cfg:
                    fov_tensor = pad_fov_views(fov_tensor, cfg["num_tokens"])
                extra_kwargs["fov"] = torch.tensor(fov_tensor, dtype=torch.float32).to("cuda")
                continue
            assert intrinsics_per_view is not None, \
                "Model requires 'fov' extra encoder, but 'intrinsics_per_view' not provided"
            n_views = _fov_view_number(configs, dataset_class)
            fov_batch = []
            for i in range(B):
                Ks = intrinsics_per_view[i]
                if (configs.get("model", {}).get("first_frame") or {}).get("enable") and image_types is not None:
                    from ..utils.first_frame import current_view_indices
                    Ks = [Ks[j] for j in current_view_indices(image_types[i])]
                elif dataset_class == "LiberoEpisodicDataset" and image_types is not None:
                    Ks = [Ks[find_view_index(image_types[i], name)]
                          for name in ("IMAGE_HEAD", "IMAGE_RIGHT")]
                elif n_views == 3 and len(Ks) > 3:
                    Ks = Ks[-3:]
                assert len(Ks) == n_views, (
                    f"Model requires fov for {n_views} views, but batch {i} has "
                    f"{len(intrinsics_per_view[i])} intrinsics"
                )
                fov_batch.append(np.stack([
                    compute_fov_from_normalized_intrinsic(np.asarray(K, dtype=np.float32))
                    for K in Ks
                ]))
            fov_tensor = np.stack(fov_batch, axis=0)
            # RobotwinEpisodicDataset returns raw FOV regardless of use_norm.
            if dataset_class != "RobotwinEpisodicDataset" and cfg.get("use_norm", True):
                fov_tensor = norm_manager.normalize("fov", fov_tensor)
            if "num_tokens" in cfg:
                fov_tensor = pad_fov_views(fov_tensor, cfg["num_tokens"])
            extra_kwargs["fov"] = torch.tensor(fov_tensor, dtype=torch.float32).to("cuda")

        elif name == "head_camera_in_world":
            assert extrinsics_per_view is not None, \
                "Model requires 'head_camera_in_world' extra encoder, but 'extrinsics_per_view' not provided"
            hciw_batch = []
            for i in range(B):
                _, _, E = _get_head(i)
                c2r = _cam_in_ref(E, i)
                hciw_batch.append(np.concatenate([c2r[:3, 3], c2r[:3, :3].flatten()]))
            hciw_tensor = np.stack(hciw_batch, axis=0)
            if cfg.get("use_norm", True):
                hciw_tensor = norm_manager.normalize("head_camera_in_world", hciw_tensor)
            extra_kwargs["head_camera_in_world"] = torch.tensor(hciw_tensor, dtype=torch.float32).to("cuda")

        elif name == "ee_in_head_camera":
            assert extrinsics_per_view is not None, \
                "Model requires 'ee_in_head_camera' extra encoder, but 'extrinsics_per_view' not provided"
            assert state is not None, \
                "Model requires 'ee_in_head_camera' extra encoder, but 'state' not provided"

            model_rotation_rep = configs["train_dataset"]["datasets_params"]["common"]["rotation_type"]
            state_rotation_type = configs["train_dataset"]["datasets_params"]["common"].get("state_rotation_type", None) \
                or model_rotation_rep.split("+")[0]
            rotation_key_name = get_rotation_feature_key_name(state_rotation_type)

            ee_feat_batch = []
            ee_mask_batch = []
            for i in range(B):
                _, _, E = _get_head(i)
                c2w = np.linalg.inv(E).astype(np.float32)
                state_trans = np.asarray(state[i]["ROBOT_RIGHT_TRANS"], dtype=np.float32)
                state_rot_mat = np.asarray(state[i]["ROBOT_RIGHT_ROT_MAT"], dtype=np.float32)
                cam_trans, cam_rot = world_3d_to_camera_3d(state_trans, state_rot_mat, c2w)
                ee_dic = {
                    "ROBOT_RIGHT_TRANS": cam_trans,
                    f"ROBOT_RIGHT_ROT_{rotation_key_name}": roation_matrix_to_1d_feature(cam_rot, state_rotation_type),
                }
                ee_feat, ee_mask = StateFeature.feature_dict_to_numpy(ee_dic)
                ee_feat_batch.append(ee_feat)
                ee_mask_batch.append(ee_mask)

            ee_feat_tensor = np.stack(ee_feat_batch, axis=0)
            ee_mask_tensor = np.stack(ee_mask_batch, axis=0)
            if cfg.get("use_norm", True):
                ee_feat_tensor = norm_manager.normalize("ee_in_head_camera", ee_feat_tensor)
                ee_feat_tensor *= ee_mask_tensor
            extra_kwargs["ee_in_head_camera"] = torch.tensor(ee_feat_tensor, dtype=torch.float32).to("cuda")
            extra_kwargs["ee_in_head_camera_mask"] = torch.tensor(ee_mask_tensor, dtype=torch.bool).to("cuda")

        elif name == "end_camera_fov":
            assert intrinsics_per_view is not None, \
                "Model requires 'end_camera_fov' extra encoder, but 'intrinsics_per_view' not provided"
            fov_batch = []
            for i in range(B):
                _, K, _ = _get_gripper(i)
                fov_batch.append(compute_fov_from_normalized_intrinsic(K))
            fov_tensor = np.stack(fov_batch, axis=0)
            if cfg.get("use_norm", True):
                fov_tensor = norm_manager.normalize("end_camera_fov", fov_tensor)
            extra_kwargs["end_camera_fov"] = torch.tensor(fov_tensor, dtype=torch.float32).to("cuda")

        elif name == "end_camera_in_world":
            assert extrinsics_per_view is not None, \
                "Model requires 'end_camera_in_world' extra encoder, but 'extrinsics_per_view' not provided"
            eciw_batch = []
            for i in range(B):
                _, _, E = _get_gripper(i)
                c2r = _cam_in_ref(E, i)
                eciw_batch.append(np.concatenate([c2r[:3, 3], c2r[:3, :3].flatten()]))
            eciw_tensor = np.stack(eciw_batch, axis=0)
            if cfg.get("use_norm", True):
                eciw_tensor = norm_manager.normalize("end_camera_in_world", eciw_tensor)
            extra_kwargs["end_camera_in_world"] = torch.tensor(eciw_tensor, dtype=torch.float32).to("cuda")

        elif name == "history_state":
            extra_kwargs["history_state"] = torch.as_tensor(kwargs["history_state"], dtype=torch.float32).to("cuda")
            extra_kwargs["history_state_mask"] = torch.as_tensor(kwargs["history_state_mask"], dtype=torch.bool).to("cuda")

        elif name == "history_action":
            L = cfg["num_tokens"]
            ha_raw = kwargs.get("history_action", None)
            ha_feat_batch = []
            ha_mask_batch = []
            for i in range(B):
                ha_item = ha_raw[i] if ha_raw is not None else None
                if ha_item is not None:
                    assert isinstance(ha_item, dict), \
                        f"history_action must be a dict, got {type(ha_item)}"
                    ha_dic = {k: np.array(v, dtype=np.float32)[-L:]
                              for k, v in ha_item.items()}
                    first_key = next(iter(ha_dic))
                    assert ha_dic[first_key].shape[0] >= L, \
                        f"history_action length {ha_dic[first_key].shape[0]} < required {L}"
                else:
                    assert state is not None and state[i] is not None, \
                        "history_action not provided and state is None, cannot construct fallback"
                    current_joints = np.array(state[i]["ROBOT_RIGHT_JOINTS"], dtype=np.float32)
                    current_gripper = np.array(state[i].get("ROBOT_RIGHT_GRIPPER", [0.0]), dtype=np.float32)
                    ha_dic = {
                        "ROBOT_RIGHT_JOINTS": np.tile(current_joints, (L, 1)),
                        "ROBOT_RIGHT_GRIPPER": np.tile(current_gripper.reshape(1, -1), (L, 1)),
                    }
                feat, mask = ActionFeature.feature_dict_to_numpy(ha_dic)
                ha_feat_batch.append(feat)
                ha_mask_batch.append(mask.astype(np.float32))
            ha_tensor = np.stack(ha_feat_batch, axis=0)
            ha_mask = np.stack(ha_mask_batch, axis=0)
            if cfg.get("use_norm", True):
                ha_tensor = norm_manager.normalize("history_action", ha_tensor)
                ha_tensor *= ha_mask
            extra_kwargs["history_action"] = torch.tensor(ha_tensor, dtype=torch.float32).to("cuda")
            if cfg.get("concat_mask", False):
                extra_kwargs["history_action_mask"] = torch.tensor(ha_mask, dtype=torch.bool).to("cuda")

    if verbose and extra_kwargs:
        print(f"Constructed extra params: {list(extra_kwargs.keys())}")

    return extra_kwargs
