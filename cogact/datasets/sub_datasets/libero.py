import random
import json
import h5py
import numpy as np
from PIL import Image
import os

from cogact.datasets.utils.action_feature import ActionFeature, StateFeature
from cogact.datasets.episodic_dataset import EpisodicDataset
from cogact.datasets.utils.video_utils import load_video_decord, image_augmentation_with_params
from cogact.datasets.utils import action_state_transform
from cogact.datasets.utils.interpolation import pad_or_interpolate_action_chunk
from cogact.datasets.utils.augment_utils import sample_perspective_rot_flip_with_traj_constraint, warp_perspective

from cogact.datasets.utils.action_norm import get_action_norm_key, NormManager
from cogact.models.vl_encoder.feature_types import FeatureType
from cogact.utils.camera_utils import world_3d_to_camera_3d, normalize_intrinsic, resize_intrinsic
from scipy.spatial.transform import Rotation as R


def world_3d_to_camera_2d(world_trans, cam2world, intrinsic):
    """Project world 3D points to camera 2D pixel coordinates.

    Args:
        world_trans: (N, 3) world-space 3D positions
        cam2world: (4, 4) camera-in-world extrinsic matrix
        intrinsic: (3, 3) camera intrinsic matrix
    Returns:
        (N, 2) 2D pixel coordinates
    """
    world2cam = np.linalg.inv(cam2world)
    world_homo = np.concatenate([world_trans, np.ones_like(world_trans[:, :1])], axis=1)  # (N, 4)
    cam_3d = (world2cam @ world_homo.T).T[:, :3]  # (N, 3)
    cam_2d = (intrinsic @ cam_3d.T).T  # (N, 3)
    pixel_2d = cam_2d[:, :2] / (cam_2d[:, 2:3] + 1e-6)  # (N, 2)
    return pixel_2d


def apply_augment_3d(image, intrinsic, cam2world, state_traj_world,
                     tgt_size=None, augment_3d_params={}, skip_warp=False):
    """Apply 3D perspective augmentation to an image.

    Actions are in robot space, so only the image is warped and intrinsic/extrinsic are updated.

    Args:
        image: (H, W, 3) source image (agentview)
        intrinsic: (3, 3) camera intrinsic matrix (pixel-space)
        cam2world: (4, 4) camera-in-world extrinsic matrix
        state_traj_world: (N, 3) world-space state trajectory for constraint
        tgt_size: (tgt_width, tgt_height) target image size, None means keep original
        augment_3d_params: dict of extra params passed to sample_perspective_rot_flip_with_traj_constraint
        skip_warp: if True, skip the actual warp_perspective call (only update intrinsic/extrinsic)
    Returns:
        new_image: (tgt_H, tgt_W, 3) warped image (or original image if skip_warp)
        new_intrinsic: (3, 3) updated intrinsic (pixel-space)
        new_cam2world: (4, 4) updated extrinsic (camera-in-world)
        or None if augmentation is skipped / fails
    """
    h, w = image.shape[:2]
    tgt_width, tgt_height = tgt_size if tgt_size is not None else (w, h)

    # Normalize intrinsic to [0, 1]
    norm_intrinsic = intrinsic.copy()
    norm_intrinsic[0] = norm_intrinsic[0] / w
    norm_intrinsic[1] = norm_intrinsic[1] / h

    # Project state trajectory to 2D for constraint (None means no constraint)
    if state_traj_world is not None:
        pixel_2d = world_3d_to_camera_2d(state_traj_world, cam2world, intrinsic)
        traj_2d_norm = pixel_2d / np.array([[w, h]], dtype=np.float32)
        traj_2d_norm = np.clip(traj_2d_norm, 0, 1)
    else:
        traj_2d_norm = None

    try:
        new_norm_intrinsic, R_trans, M_flip = sample_perspective_rot_flip_with_traj_constraint(
            norm_intrinsic, tgt_aspect=float(w) / h, trajectory_uv=traj_2d_norm,
            **augment_3d_params,
        )
    except Exception as e:
        print(f"[libero] Error in augment_3d sampling: {e}")
        return None

    # Warp the image (skip if only updating intrinsic/extrinsic)
    if not skip_warp:
        new_image = warp_perspective(
            src_image=image,
            src_intrinsics=norm_intrinsic,
            tgt_intrinsics=new_norm_intrinsic,
            R=R_trans,
            tgt_width=tgt_width,
            tgt_height=tgt_height,
        )
    else:
        new_image = image

    # Denormalize new intrinsic to pixel space
    new_intrinsic = new_norm_intrinsic.copy()
    new_intrinsic[0] = new_intrinsic[0] * tgt_width
    new_intrinsic[1] = new_intrinsic[1] * tgt_height

    # Update extrinsic: R_trans rotates old_camera -> new_camera
    # cam2world_new = cam2world_old @ R_trans^T  (in 4x4 form)
    R_aug_4x4 = np.eye(4, dtype=np.float32)
    R_aug_4x4[:3, :3] = R_trans
    new_cam2world = cam2world @ np.linalg.inv(R_aug_4x4)

    return new_image, new_intrinsic, new_cam2world


class LiberoEpisodicDataset(EpisodicDataset):
    def __init__(self,
                 dataset_folder,
                 metadata_file="episodes_all.json",
                 rotation_type="6d",
                 translation_action_from_state_type="abs",
                 rotation_action_from_state_type="abs",
                 action_chunk_fill_mode="padding",
                 action_source="action",
                 action_chunk_size=25,
                 min_action_length=1,
                 resize=False,
                 image_size=(256, 256),
                 random_drop_state_rate=0.0,
                 random_drop_any_image_rate=0.0,
                 input_image_ids=None,
                 instruction_prefix="",
                 state_rotation_type=None,  # if None, use rotation_type[0]
                 # LMDB
                 use_lmdb=False,
                 lmdb_path=None,
                 use_action_norm=False,
                 use_state_norm=False,
                 norm_type="gaussian",
                 norm_clip_value=100.0,
                 image_aug=False,
                 image_augmentation_params=None,
                 augment_3d=False,
                 augment_3d_params={},
                 augment_3d_gripper=False,
                 augment_3d_gripper_params={},
                 data_version="old",
                 action_space="robot",
                 skip_init_norm=False,
                 state_include_gripper=False,
                 mask_padding_action=False,
                 **kwargs
                 ):
        super().__init__(dataset_folder, metadata_file, **kwargs)
        assert data_version in ("old", "new"), f"data_version must be 'old' or 'new', got '{data_version}'"
        self.data_version = data_version
        if self.data_version == "new" and "_abs_" not in dataset_folder:
            assert translation_action_from_state_type == "abs", \
                f"New data format only supports abs translation action, got '{translation_action_from_state_type}'"
            assert rotation_action_from_state_type == "abs", \
                f"New data format only supports abs rotation action, got '{rotation_action_from_state_type}'"
            assert action_source == "action", \
                f"New data format only supports action source, got '{action_source}'"
        self.rotation_type = rotation_type
        self.translation_action_from_state_type = translation_action_from_state_type
        self.rotation_action_from_state_type = rotation_action_from_state_type
        self.action_chunk_fill_mode = action_chunk_fill_mode
        self.action_source = action_source  # "action" = read from H5 action keys, "state" = compute from state sequence
        self.action_chunk_size = action_chunk_size
        self.min_action_length = min_action_length
        self.resize = resize
        self.image_size = image_size
        self.instruction_prefix = instruction_prefix
        self.random_drop_state_rate = random_drop_state_rate
        self.random_drop_any_image_rate = random_drop_any_image_rate
        self.input_image_ids = input_image_ids if input_image_ids is not None else [0, 1]
        # idx 0 = agentview = IMAGE_HEAD, idx 1 = eye_in_hand = IMAGE_RIGHT
        self.image_type_map = {0: FeatureType.IMAGE_HEAD, 1: FeatureType.IMAGE_RIGHT}
        self.use_action_norm = use_action_norm
        self.use_state_norm = use_state_norm
        self.norm_type = norm_type
        self.norm_clip_value = norm_clip_value
        self.image_aug = image_aug
        self.augment_3d = augment_3d
        self.augment_3d_params = augment_3d_params
        self.augment_3d_gripper = augment_3d_gripper
        self.augment_3d_gripper_params = augment_3d_gripper_params
        self.state_include_gripper = state_include_gripper
        self.mask_padding_action = mask_padding_action
        self.image_augmentation_params = image_augmentation_params or {}
        if len(instruction_prefix) > 0 and not instruction_prefix.endswith(" "):
            self.instruction_prefix += " "

        # Parse multi-type "+" concatenated parameters
        self.rotation_types = self.rotation_type.split("+")
        self.trans_action_types = self.translation_action_from_state_type.split("+")
        self.rot_action_types = self.rotation_action_from_state_type.split("+")
        self.action_spaces = action_space.split("+")
        self.num_action_types = len(self.rotation_types)
        # State always uses type 0's rotation representation unless specified
        self.state_rotation_type = self.rotation_types[0] if state_rotation_type is None else state_rotation_type
        # Validate: all multi-type lists must have the same length
        assert len(self.trans_action_types) == self.num_action_types, \
            f"translation_action_from_state_type has {len(self.trans_action_types)} types but rotation_type has {self.num_action_types}"
        assert len(self.rot_action_types) == self.num_action_types, \
            f"rotation_action_from_state_type has {len(self.rot_action_types)} types but rotation_type has {self.num_action_types}"
        # action_spaces: if only 1, broadcast to all types
        if len(self.action_spaces) == 1:
            self.action_spaces = self.action_spaces * self.num_action_types
        assert len(self.action_spaces) == self.num_action_types, \
            f"action_space has {len(self.action_spaces)} types but rotation_type has {self.num_action_types}"

        self.load(dataset_folder, metadata_file)

        # LMDB config
        if use_lmdb:
            self.init_lmdb(lmdb_path)

        if not skip_init_norm:
            self.init_norm(dataset_folder)

    def init_norm(self, dataset_folder):
        statistics_path = os.path.join(dataset_folder, "dataset_statistics.json")

        # Build unnorm_key: for multi-type, generate one key per type and join with "+"
        unnorm_key_parts = []
        for i in range(self.num_action_types):
            coord = self.action_spaces[i]
            is_robot = (coord == "robot")
            key = get_action_norm_key(
                base_name=os.path.basename(dataset_folder),
                rotation_type=self.rotation_types[i],
                translation_action_from_state_type=self.trans_action_types[i],
                rotation_action_from_state_type=self.rot_action_types[i],
                is_robot_space=is_robot,
                stride=1,
                number_steps=self.action_chunk_size,
                other_suffix=self.action_chunk_fill_mode + "_src_" + self.action_source if self.data_version == "old" else self.action_chunk_fill_mode
            )
            unnorm_key_parts.append(key)
        unnorm_key = "+".join(unnorm_key_parts)

        # Load all normalizers via NormManager (handles "+" merge internally)
        self.norm_manager = NormManager()
        self.norm_manager.load_from_statistics(
            statistics_path,
            self.norm_type,
            unnorm_key,
            clip_value=self.norm_clip_value,
        )
        # Keep individual references for backward compatibility
        self.action_norm = self.norm_manager.norms["action"]
        self.state_norm = self.norm_manager.norms["state"]

        # Get short_statistics_dict and effective unnorm_key from NormManager
        short_statistics_dict = self.norm_manager.get_last_short_statistics_dict()
        effective_unnorm_key = self.norm_manager.get_last_unnorm_key()
        self.norm_config = {
                "use_action_norm": self.use_action_norm,
                "use_state_norm": self.use_state_norm,
                "norm_type": self.norm_type,
                "clip_value": self.norm_clip_value,
                "unnorm_key": effective_unnorm_key,
                "statistics_dict": short_statistics_dict,
            }
    
    def __len__(self):
        return len(self.lengths)

    def get_lengths(self):
        # 减去 min_action_length 确保每个有效帧后面至少有 min_action_length 个动作
        return [max(0, item - self.min_action_length) for item in self.lengths]

    def _compute_action_for_type(self, type_index,
                                  state_trans, state_rot,
                                  action_trans, action_rot,
                                  gripper, action_chunk_size,
                                  cam2world=None):
        """Compute action feature dict for a specific action type.

        Uses state_to_action_1d_feature() for all type combinations.
        If action_space == "camera", transforms the trajectory from world to camera frame first.

        Args:
            type_index: 0, 1, 2... which action type
            state_trans: (remaining, 3) world-space state positions from frame_id onwards
            state_rot: (remaining, 3, 3) world-space state rotations
            action_trans: (remaining, 3) world-space absolute action positions
            action_rot: (remaining, 3, 3) world-space absolute action rotations
            gripper: (remaining, 1) gripper actions
            action_chunk_size: target chunk length
            cam2world: (4, 4) camera extrinsic, required when action_space == "camera"

        Returns:
            (dict, int): action feature dict with suffixed keys, real_length
        """
        trans_type = self.trans_action_types[type_index]
        rot_type = self.rot_action_types[type_index]
        rotation_type = self.rotation_types[type_index]
        action_space = self.action_spaces[type_index]  # "robot" or "camera"
        suffix = ActionFeature.TYPE_SUFFIX_MAP[type_index]

        # Coordinate transform: camera space needs world-to-camera conversion
        if action_space == "camera":
            assert cam2world is not None, "cam2world required for camera space"
            state_trans, state_rot = world_3d_to_camera_3d(state_trans, state_rot, cam2world)
            action_trans, action_rot = world_3d_to_camera_3d(action_trans, action_rot, cam2world)

        # Pad / interpolate
        state_trans_pad, state_rot_pad, gripper_pad, real_length = \
            pad_or_interpolate_action_chunk(state_trans, state_rot, gripper,
                                            action_chunk_size, self.action_chunk_fill_mode)
        action_trans_pad, action_rot_pad, _, _ = \
            pad_or_interpolate_action_chunk(action_trans, action_rot, gripper,
                                            action_chunk_size, self.action_chunk_fill_mode)

        # Compute action via state_to_action_1d_feature — supports all 6 combinations
        action_right_trans, rotation_key_name, action_right_rot = \
            action_state_transform.state_to_action_1d_feature(
                state_trans_pad, state_rot_pad,
                action_trans=action_trans_pad, action_rot=action_rot_pad,
                translation_action_from_state_type=trans_type,
                rotation_action_from_state_type=rot_type,
                rotation_type=rotation_type
            )

        action_gripper = gripper_pad[:action_right_trans.shape[0]]

        # Build dict with suffixed keys: type 0 → "ROBOT_RIGHT_TRANS", type 1 → "ROBOT_RIGHT_TRANS_T1"
        result = {
            f"ROBOT_RIGHT_TRANS{suffix}": action_right_trans,
            f"ROBOT_RIGHT_ROT_{rotation_key_name}{suffix}": action_right_rot,
        }
        # Gripper only in type 0 (no duplication)
        if type_index == 0:
            result["ROBOT_RIGHT_GRIPPER"] = action_gripper

        return result, real_length
    
    def get_frame(self, episode_id, frame_id, action_chunk_size=0, skip_video=False):

        h5_path = os.path.join(self.data_folder, self.filenames[episode_id] + ".h5")
        with h5py.File(h5_path, 'r') as h5_file:
            if self.data_version == "old":
                # State: (T, 1, 7) -> (T, 7), xyz + quaternion(xyzw)
                state_pose = h5_file["state/end_space/pose"][:].squeeze(axis=1)  # (T, 7)
                # Action absolute: (T, 1, 7) -> (T, 7), xyz + quaternion(xyzw)
                action_pose = h5_file["action/end_space/pose"][:].squeeze(axis=1)  # (T, 7)
                # Action delta: (T, 1, 7) -> (T, 7), xyz_delta + quaternion_delta(xyzw)
                action_pose_delta = h5_file["action/end_space/pose_delta"][:].squeeze(axis=1)  # (T, 7)
                # Gripper action: (T, 1)
                gripper_action = h5_file["action/actuator_space/value"][:]  # (T, 1)
                # Gripper state: (T, 2)
                if self.state_include_gripper:
                    gripper_state = h5_file["state/actuator_space/value"][:]  # (T, 2)
                # Camera: agentview is index 0, eye_in_hand is index 1
                # Intrinsic: (2, 3, 3), static
                agentview_intrinsic = h5_file["state/camera_space/intrinsic"][0].astype(np.float32)  # (3, 3)
                # Extrinsic: (T, 2, 4, 4), agentview is static (index 0)
                agentview_extrinsic = h5_file["state/camera_space/extrinsic"][frame_id, 0].astype(np.float32)  # (4, 4)
                # eye_in_hand camera: index 1, extrinsic is dynamic (changes every frame)
                gripper_intrinsic = h5_file["state/camera_space/intrinsic"][1].astype(np.float32)  # (3, 3)
                gripper_extrinsic = h5_file["state/camera_space/extrinsic"][frame_id, 1].astype(np.float32)  # (4, 4)
            else:  # new
                # State: (T, 1, 7) -> (T, 7), xyz + quaternion(xyzw)
                state_pose = h5_file["end_space/state/pose"][:].squeeze(axis=1)  # (T, 7)
                # Action (abs only): (T, 1, 7) -> (T, 7), xyz + quaternion(xyzw)
                action_pose = h5_file["end_space/action/pose"][:].squeeze(axis=1)  # (T, 7)
                action_pose_delta = None  # new format has no delta
                # Gripper action: (T, 1)
                gripper_action = h5_file["actuator_space/action/value"][:]  # (T, 1)
                # Gripper state: (T, 2)
                if self.state_include_gripper:
                    gripper_state = h5_file["actuator_space/state/value"][:]  # (T, 2)
                # Camera: agentview is index 0, eye_in_hand is index 1
                # Intrinsic: (2, 3, 3), static
                agentview_intrinsic = h5_file["camera_space/intrinsic"][0].astype(np.float32)  # (3, 3)
                # Extrinsic: (T, 2, 4, 4), agentview is static (index 0)
                agentview_extrinsic = h5_file["camera_space/extrinsic"][frame_id, 0].astype(np.float32)  # (4, 4)
                # eye_in_hand camera: index 1, extrinsic is dynamic (changes every frame)
                gripper_intrinsic = h5_file["camera_space/intrinsic"][1].astype(np.float32)  # (3, 3)
                gripper_extrinsic = h5_file["camera_space/extrinsic"][frame_id, 1].astype(np.float32)  # (4, 4)

        instruction = self.instruction[episode_id]

        if skip_video:
            # Create dummy zero images for skip_video mode (512x512)
            dummy_image = np.zeros((512, 512, 3), dtype=np.uint8)
            image_list = [dummy_image, dummy_image]
        else:
            filename = self.filenames[episode_id]
            global_frame_id = self.starts[episode_id] + frame_id

            if self.use_lmdb:
                lmdb_env = self.get_or_init_lmdb_env()
                frame_agentview = lmdb_env.get_frame(
                    video_path=filename,
                    view_name="agentview",
                    frame_idx=global_frame_id,
                    key_func=self.get_lmdb_key,
                )
                frame_eye_in_hand = lmdb_env.get_frame(
                    video_path=filename,
                    view_name="eye_in_hand",
                    frame_idx=global_frame_id,
                    key_func=self.get_lmdb_key,
                )
                image_list = [frame_agentview, frame_eye_in_hand]
            else:
                agentview_path = os.path.join(self.video_agentview_folder, filename + ".mp4")
                eye_in_hand_path = os.path.join(self.video_eye_in_hand_folder, filename + ".mp4")
                image_list_agentview = load_video_decord(agentview_path, frame_index=[global_frame_id])[0]
                image_list_eye_in_hand = load_video_decord(eye_in_hand_path, frame_index=[global_frame_id])[0]
                image_list = [image_list_agentview[0], image_list_eye_in_hand[0]]

        # === 3D augmentation (perspective warp) on agentview only ===
        # Actions are in robot space, so we only warp the image and update intrinsic/extrinsic.
        # When skip_video, skip warp_perspective but still update intrinsic/extrinsic.
        if self.augment_3d and random.random() < 0.7:
            # Use state trajectory (current frame onwards) as constraint
            state_traj_world = state_pose[frame_id:, :3]  # (remaining, 3)
            tgt_size = self.image_size if self.resize else None
            aug_result = apply_augment_3d(
                image=image_list[0],
                intrinsic=agentview_intrinsic,
                cam2world=agentview_extrinsic,
                state_traj_world=state_traj_world,
                tgt_size=tgt_size,
                augment_3d_params=self.augment_3d_params,
                skip_warp=skip_video,
            )
            if aug_result is not None:
                image_list[0], agentview_intrinsic, agentview_extrinsic = aug_result

        # === 3D augmentation (perspective warp) on gripper view (eye_in_hand) ===
        # No trajectory constraint for gripper view: the gripper extrinsic is per-frame,
        # so projecting the full future trajectory into a single frame's camera produces
        # mostly out-of-frame points, causing the constraint to degenerate.
        # Instead, we rely on conservative fov_range / center_augmentation params.
        if self.augment_3d_gripper and random.random() < 0.7:
            tgt_size = self.image_size if self.resize else None
            aug_result_gripper = apply_augment_3d(
                image=image_list[1],
                intrinsic=gripper_intrinsic,
                cam2world=gripper_extrinsic,
                state_traj_world=None,
                tgt_size=tgt_size,
                augment_3d_params=self.augment_3d_gripper_params,
                skip_warp=skip_video,
            )
            if aug_result_gripper is not None:
                image_list[1], gripper_intrinsic, gripper_extrinsic = aug_result_gripper

        # Apply image post processing (augmentation, resizing, etc.)
        if not skip_video and (self.image_aug or self.resize):
            if self.resize and len(image_list) > 0:
                # Scale head/gripper K to match the post-resize image so downstream
                # intrinsic_normalized / fov / end_camera_in_world stay consistent.
                tgt_w, tgt_h = self.image_size
                agentview_intrinsic = resize_intrinsic(
                    agentview_intrinsic, image_list[0].shape[:2], (tgt_h, tgt_w),
                )
                if len(image_list) > 1:
                    gripper_intrinsic = resize_intrinsic(
                        gripper_intrinsic, image_list[1].shape[:2], (tgt_h, tgt_w),
                    )
            new_image_list = []
            for img in image_list:
                img = Image.fromarray(img)
                if self.image_aug:
                    img = image_augmentation_with_params([img], instruction=instruction, **self.image_augmentation_params)[0]
                if self.resize:
                    img = img.resize(self.image_size, Image.LANCZOS)
                new_image_list.append(np.array(img))
            image_list = new_image_list
        image_mask = [True] * len(image_list)

        # Decide which raw views (0 = head, 1 = gripper) to drop.
        drop_set = set()
        if self.random_drop_any_image_rate > 0.0 and len(image_list) > 0:
            if random.random() < self.random_drop_any_image_rate:
                drop_set.add(random.randint(0, len(image_list) - 1))

        # Single-pass filter: keep input_image_ids, then drop any that fell in drop_set.
        keep_ids = [i for i in self.input_image_ids if i not in drop_set]
        image_list = [image_list[i] for i in keep_ids]
        image_mask = [image_mask[i] for i in keep_ids]
        image_types = [self.image_type_map[i] for i in keep_ids]

        # === State: current frame ===
        # state_pose: (T, 7) = xyz + quaternion(xyzw)
        state_trans = state_pose[frame_id, :3]  # (3,)
        state_quat = state_pose[frame_id, 3:7]  # (4,) xyzw
        state_rot = R.from_quat(state_quat).as_matrix()  # (3, 3)

        # Use state_rotation_type for state feature representation
        rotation_key_name = action_state_transform.get_rotation_feature_key_name(self.state_rotation_type)

        # === Action ===
        if self.action_source == "action":
            # Multi-type not supported for action_source == "action"
            assert self.num_action_types == 1, \
                f"Multi-type (num_action_types={self.num_action_types}) is not supported with action_source='action'. Use action_source='state' instead."
            # Read action directly from H5 action keys
            # trans: abs -> action/end_space/pose xyz, sub_prev -> action/end_space/pose_delta xyz
            # rot:   abs -> action/end_space/pose quat, sub_prev_delta_rot -> action/end_space/pose_delta quat
            if self.translation_action_from_state_type == "abs":
                right_trans = action_pose[frame_id:, :3]  # (remaining, 3)
            elif self.translation_action_from_state_type == "sub_prev" or self.translation_action_from_state_type == "global_prev":
                right_trans = action_pose_delta[frame_id:, :3]  # (remaining, 3)
            else:
                raise ValueError(f"Unsupported translation_action_from_state_type: {self.translation_action_from_state_type}")

            if self.rotation_action_from_state_type == "abs":
                action_quat_seq = action_pose[frame_id:, 3:7]  # (remaining, 4)
            elif self.rotation_action_from_state_type == "sub_prev_delta_rot" or self.rotation_action_from_state_type == "global_prev":
                action_quat_seq = action_pose_delta[frame_id:, 3:7]  # (remaining, 4)
            else:
                raise ValueError(f"Unsupported rotation_action_from_state_type: {self.rotation_action_from_state_type}")

            right_rot = R.from_quat(action_quat_seq).as_matrix()  # (remaining, 3, 3)
            right_gripper = gripper_action[frame_id:, :]  # (remaining, 1)
            target_length = action_chunk_size

            right_trans, right_rot, right_gripper, real_length = pad_or_interpolate_action_chunk(right_trans, right_rot, right_gripper, target_length, self.action_chunk_fill_mode)

            action_rot_feature = action_state_transform.roation_matrix_to_1d_feature(right_rot, self.rotation_type)
            action_feature_dic = {
                "ROBOT_RIGHT_TRANS": right_trans,
                f"ROBOT_RIGHT_ROT_{rotation_key_name}": action_rot_feature,
                "ROBOT_RIGHT_GRIPPER": right_gripper,
            }
        elif self.action_source == "state":
            # Multi-type path (also used for single-type "state" source)
            # Prepare world-space trajectories from frame_id onwards
            right_trans_state = state_pose[frame_id:, :3]  # (remaining, 3)
            right_rot_state = R.from_quat(state_pose[frame_id:, 3:7]).as_matrix()  # (remaining, 3, 3)
            right_trans_action_abs = action_pose[frame_id:, :3]  # (remaining, 3)
            right_rot_action_abs = R.from_quat(action_pose[frame_id:, 3:7]).as_matrix()  # (remaining, 3, 3)
            right_gripper = gripper_action[frame_id:, :]  # (remaining, 1)

            # Build merged action dict from all types
            action_feature_dic = {}
            real_length = None
            for i in range(self.num_action_types):
                type_dic, type_real_length = self._compute_action_for_type(
                    i,
                    right_trans_state.copy(), right_rot_state.copy(),
                    right_trans_action_abs.copy(), right_rot_action_abs.copy(),
                    right_gripper, action_chunk_size,
                    cam2world=agentview_extrinsic,
                )
                action_feature_dic.update(type_dic)
                if real_length is None:
                    real_length = type_real_length
        else:
            raise ValueError(f"Unsupported action_source: {self.action_source}, must be 'action' or 'state'")

        state_feature_dic = {
            "ROBOT_RIGHT_TRANS": state_trans,
            f"ROBOT_RIGHT_ROT_{rotation_key_name}": action_state_transform.roation_matrix_to_1d_feature(state_rot, self.state_rotation_type),
        }
        if self.state_include_gripper:
            state_feature_dic["FRANKA_GRIPPER"] = gripper_state[frame_id]  # (2,)

        action_feature, action_feature_mask = ActionFeature.feature_dict_to_numpy(action_feature_dic)
        state_feature, state_feature_mask = StateFeature.feature_dict_to_numpy(state_feature_dic)
        if self.action_chunk_fill_mode == "padding" and self.mask_padding_action:
            mask_offset = real_length
            if mask_offset < action_feature.shape[0]:
                action_feature_mask[mask_offset:] = False
        if self.use_action_norm:
            action_feature = self.action_norm.normalize(action_feature)
            action_feature *= action_feature_mask
        if self.use_state_norm:
            state_feature = self.state_norm.normalize(state_feature)
            state_feature *= state_feature_mask

        if self.random_drop_state_rate > 0.0:
            if random.random() < self.random_drop_state_rate:
                state_feature_mask[:] = False
                state_feature[:] = 0.0

        # Stack head + gripper as view-major (V, 3, 3) / (V, 4, 4) for PRoPE/RayPE.
        head_h, head_w = image_list[0].shape[:2]
        grip_h, grip_w = image_list[1].shape[:2] if len(image_list) > 1 else (head_h, head_w)
        intrinsic_normalized = np.stack([
            normalize_intrinsic(agentview_intrinsic, head_h, head_w),
            normalize_intrinsic(gripper_intrinsic, grip_h, grip_w),
        ]).astype(np.float32)
        cam2world_stack = np.stack([agentview_extrinsic, gripper_extrinsic]).astype(np.float32)

        return_dict = {
            "task_name": "libero",
            "instruction": self.instruction_prefix + instruction,
            "action_list": action_feature,
            "action_list_mask": action_feature_mask,
            "state_list": state_feature,
            "state_list_mask": state_feature_mask,
            "image_list": image_list,
            "image_mask": image_mask,
            "image_types": image_types,
            "intrinsic": agentview_intrinsic,
            "extrinsic": agentview_extrinsic,
            "gripper_intrinsic": gripper_intrinsic,
            "gripper_extrinsic": gripper_extrinsic,
            "intrinsic_normalized": intrinsic_normalized,
            "cam2world": cam2world_stack,
        }
        return return_dict

    def load(self, dataset_folder: str, metadata_file: str = "episodes_all.json"):
        metadata_path = os.path.join(dataset_folder, metadata_file)
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)

        episodes = metadata["episodes"]

        self.filenames = []
        self.starts = []
        self.ends = []
        self.lengths = []
        self.instruction = []

        for ep in episodes:
            self.filenames.append(ep["filename"])
            start = ep["start_frame"]
            end = ep["end_frame"]
            self.starts.append(start)
            self.ends.append(end)
            self.lengths.append(end - start + 1)
            # instruction is a list, take the first one
            self.instruction.append(ep["instruction"][0])

        self.data_folder = os.path.join(dataset_folder, "data")
        self.video_agentview_folder = os.path.join(dataset_folder, "video_agentview")
        self.video_eye_in_hand_folder = os.path.join(dataset_folder, "video_eye_in_hand")

    # ============== LMDB Methods ==============

    LMDB_VIEW_NAMES = ['agentview', 'eye_in_hand']

    @staticmethod
    def get_lmdb_key(video_path: str, view_name: str, frame_idx: int) -> str:
        """Generate LMDB key. Format: {video_path}:{view_name}:{frame_idx:05d}"""
        return f"{video_path}:{view_name}:{frame_idx:05d}"

    @classmethod
    def get_lmdb_video_list(cls, dataset_folder: str, metadata_file: str) -> list:
        """
        Return list of (video_path, view_name, video_file_path) tuples for LMDB build.
        """
        metadata_path = os.path.join(dataset_folder, metadata_file)
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)

        unique_filenames = sorted(set(ep["filename"] for ep in metadata["episodes"]))

        view_folders = {
            "agentview": os.path.join(dataset_folder, "video_agentview"),
            "eye_in_hand": os.path.join(dataset_folder, "video_eye_in_hand"),
        }

        result = []
        for filename in unique_filenames:
            for view_name in cls.LMDB_VIEW_NAMES:
                video_file_path = os.path.join(view_folders[view_name], filename + ".mp4")
                result.append((filename, view_name, video_file_path))

        return result
