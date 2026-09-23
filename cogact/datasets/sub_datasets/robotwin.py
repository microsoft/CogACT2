import json
import random
import h5py
import numpy as np
from PIL import Image
import os

from cogact.datasets.utils.action_feature import ActionFeature, StateFeature
from cogact.datasets.episodic_dataset import EpisodicDataset
from cogact.datasets.utils import action_state_transform
from cogact.datasets.utils.video_utils import image_augmentation_with_params
from cogact.datasets.utils.action_norm import get_action_norm_key, load_action_norm
from cogact.datasets.utils.interpolation import pad_or_interpolate_action_chunk
from cogact.models.vl_encoder.feature_types import FeatureType
from cogact.utils.camera_utils import world_3d_to_camera_3d, normalize_intrinsic

import re
from scipy.spatial.transform import Rotation as R


# Unified end-effector frame relabel (right-handed):
#     +Z = down-jaw    +Y = open/close    +X = wrist-camera side
# Applied as R_new = R_old @ ROBOTWIN_R_TOOL_RELABEL. Only used when
# RobotwinEpisodicDataset.unified_end_frame=True.
ROBOTWIN_R_TOOL_RELABEL = np.array([
    [0.0,  0.0, 1.0],
    [0.0, -1.0, 0.0],
    [1.0,  0.0, 0.0],
], dtype=np.float32)

class RobotwinEpisodicDataset(EpisodicDataset):
    # ===========================================================
    # Mirror augmentation configuration
    # ===========================================================

    # Tasks that have left-right symmetry and can be mirror-augmented.
    # When a task name (space-separated, e.g. "stack blocks two") appears
    # here, a mirrored duplicate of every episode for that task is added to
    # the training index (50 episodes → 50 original + 50 mirrored = 100 total).
    #
    MIRROR_AUG_TASKS: list[str] = [
        "put_object_cabinet"
    ]

    # Reflection matrix for the sagittal (x = 0) plane in world frame.
    #
    # Derived from the aloha-agilex config.yml entries:
    #   global_trans_matrix: [[1,0,0],[0,-1,0],[0,0,-1]]
    #   robot_pose:          [[0, -0.65, 0.0, 0.707, 0, 0, 0.707]]
    #
    # The robot is positioned at x = 0 and faces the +Y direction, so its
    # left-right symmetry axis lies in the YZ plane.  Reflecting a world-
    # frame position across x = 0 therefore maps the left arm onto the
    # right arm and vice-versa.
    #
    # Position  :  p'   = M_mirror @ p        =>  x' = -x,  y' = y,  z' = z
    # Rotation  :  R'   = M_mirror @ R @ M_mirror  (M_mirror is its own inverse)
    #
    WORLD_FRAME_MIRROR_MATRIX: np.ndarray = np.array(
        [[-1, 0, 0],
         [ 0, 1, 0],
         [ 0, 0, 1]], dtype=np.float64
    )
    def __init__(self,
                 dataset_folder,
                 metadata_file="episodic_dataset.npy",
                 data_format="raw",  # "raw" or "unified"
                 rotation_type="6d",
                 translation_action_from_state_type="abs",
                 rotation_action_from_state_type="abs",
                 action_chunk_fill_mode="padding",
                 action_chunk_size=30,
                 min_action_length=1,
                 view_number=None,
                 action_space="robot",
                 resize=False,
                 image_size=(224, 224),
                 random_drop_state_rate=0.0,
                 instruction_prefix="",
                 use_episode_json_instruction=False,
                 # Action norm
                 use_action_norm=False,
                 use_state_norm=False,
                 norm_type="gaussian",
                 norm_clip_value=100.0,
                 # LMDB
                 use_lmdb=False,
                 lmdb_path=None,
                 # Image augmentation
                 image_aug=False,
                 image_augmentation_params=None,
                 # Single-view image dropout (default off)
                 random_drop_one_view_rate=0.0,
                 # Mirror (left-right) augmentation
                 mirror_aug=False,
                 mirror_aug_tasks=None,   # None → use class-level MIRROR_AUG_TASKS
                 mirror_only_aug=False,   # If True, keep only mirrored entries for aug tasks
                 # Data filtering
                 clean_only=True,
                 skip_loop_episodes=True,   # 跳过 skip_episodes_loop_trajectory.json 里列出的污染 episode
                 # Tail-frame sampling
                 tail_sample_enabled: bool = False,
                 tail_window_size: int = 0,
                 tail_sample_count: int = 1,
                 tail_skip_last: int = 3,
                 # Unified end-effector frame: relabel state/action rotations
                 # via ROBOTWIN_R_TOOL_RELABEL so gripper axes become +Z=down-jaw,
                 # +Y=open/close, +X=wrist-cam side; gripper values flip to
                 # open=0, close=1.
                 unified_end_frame: bool = False,
                 **kwargs
                 ):
        super().__init__(dataset_folder, metadata_file, **kwargs)
        self.data_format = data_format
        self.rotation_type = rotation_type
        self.translation_action_from_state_type = translation_action_from_state_type
        self.rotation_action_from_state_type = rotation_action_from_state_type
        self.action_chunk_fill_mode = action_chunk_fill_mode
        self.action_chunk_size = action_chunk_size
        self.min_action_length = min_action_length
        self.unified_end_frame = unified_end_frame
        assert action_space in ("robot", "camera"), (
            f"action_space must be 'robot' or 'camera', got {action_space!r}"
        )
        self.action_space = action_space
        # Camera view configuration (order is important for view_number slicing)
        self.view_order = ["head", "left", "right", "front"]
        # h5 state cam index order is [unknown_worldcam, head, left, right(, front?)],
        # NOT the meta/camera_space/names order. front index unverified.
        self.h5_cam_index_map = {"head": 1, "left": 2, "right": 3, "front": None}
        # View name -> FeatureType. "front" is a third additional fixed camera
        # placed in front of the scene; we map it to IMAGE_EXTRA_0 so the
        # head/left/right slots keep their canonical wrist-camera semantics.
        self.image_type_map = {
            "head":  FeatureType.IMAGE_HEAD,
            "left":  FeatureType.IMAGE_LEFT,
            "right": FeatureType.IMAGE_RIGHT,
            "front": FeatureType.IMAGE_EXTRA_0,
        }
        max_views = len(self.view_order)
        if view_number is None:
            view_number = max_views # Use all views by default
        if not isinstance(view_number, int) or view_number <= 0 or view_number > max_views:
            raise ValueError(f"view_number must be an integer between 1 and {max_views}, got {view_number}")
        # Public property used throughout the codebase
        self.view_number = view_number
        self.resize = resize
        self.image_size = image_size
        self.instruction_prefix = instruction_prefix
        self.use_episode_json_instruction = use_episode_json_instruction
        self.random_drop_state_rate = random_drop_state_rate
        self.use_action_norm = use_action_norm
        self.use_state_norm = use_state_norm
        self.norm_type = norm_type
        self.norm_clip_value = norm_clip_value
        self.image_aug = image_aug
        self.image_augmentation_params = image_augmentation_params or {}
        self.random_drop_one_view_rate = float(random_drop_one_view_rate)
        assert 0.0 <= self.random_drop_one_view_rate <= 1.0, (
            f"random_drop_one_view_rate must be in [0.0, 1.0], "
            f"got {self.random_drop_one_view_rate}"
        )
        self.mirror_aug = mirror_aug
        self.mirror_aug_tasks = set(mirror_aug_tasks) if mirror_aug_tasks is not None else set(self.MIRROR_AUG_TASKS)
        self.mirror_only_aug = mirror_only_aug
        self.clean_only = clean_only
        self.skip_loop_episodes = skip_loop_episodes
        # Tail-frame sampling: when enabled, get_lengths exposes
        # T - tail_window_size + tail_sample_count slots per episode and
        # get_frame resamples tail-slots from [T - tail_window_size,
        # T - 1 - tail_skip_last]. min_action_length is unused when enabled.
        self.tail_sample_enabled = bool(tail_sample_enabled)
        self.tail_window_size = int(tail_window_size)
        self.tail_sample_count = int(tail_sample_count)
        self.tail_skip_last = int(tail_skip_last)
        if self.tail_sample_enabled:
            assert self.tail_window_size > 0, (
                f"tail_window_size must be > 0 when tail_sample_enabled=True "
                f"(zero-sized tail window means there is nothing to sample), "
                f"got tail_window_size={self.tail_window_size}"
            )
            assert 0 < self.tail_sample_count <= self.tail_window_size, (
                f"tail_sample_count must satisfy "
                f"0 < tail_sample_count <= tail_window_size; "
                f"got tail_sample_count={self.tail_sample_count}, "
                f"tail_window_size={self.tail_window_size}"
            )
            assert 0 <= self.tail_skip_last < self.tail_window_size, (
                f"tail_skip_last must satisfy "
                f"0 <= tail_skip_last < tail_window_size; "
                f"got tail_skip_last={self.tail_skip_last}, "
                f"tail_window_size={self.tail_window_size}"
            )
            effective_pool = self.tail_window_size - self.tail_skip_last
            assert effective_pool >= self.tail_sample_count, (
                f"tail effective pool size "
                f"(tail_window_size - tail_skip_last) = {effective_pool} "
                f"must be >= tail_sample_count={self.tail_sample_count}; "
                f"otherwise every episode is forced to repeat-sample the same "
                f"frame. Got tail_window_size={self.tail_window_size}, "
                f"tail_skip_last={self.tail_skip_last}, "
                f"tail_sample_count={self.tail_sample_count}"
            )
        if len(instruction_prefix) > 0 and not instruction_prefix.endswith(" "):
            self.instruction_prefix += " "
        self.h5_files = []
        self.video_paths = []
        self.task_names: list[str] = []  # underscore task name per episode, e.g. "stack_blocks_two"
        self.is_mirror: list[bool] = []  # True for mirrored-copy index entries
        # H5 file handle cache for improved loading speed
        self._current_h5_file = None
        self._current_episode_id = None
        
        # Factory pattern: select load/get methods based on data_format
        if self.data_format == "raw":
            self._load_metadata_fn = self._load_raw_metadata
            self._get_data_fn = self._get_raw_data
        elif self.data_format == "unified":
            self._load_metadata_fn = self._load_unified_metadata
            self._get_data_fn = self._get_unified_data
        else:
            raise ValueError(f"Unknown data_format: {data_format}. Supported formats: 'raw', 'unified'")

        if self.use_episode_json_instruction and self.mirror_aug:
            raise ValueError(
                f"use_episode_json_instruction=True conflicts with mirror_aug=True: "
                f"JSON instructions explicitly encode handedness (e.g. 'using the left arm') "
                f"and cannot be reliably swapped by string substitution. Disable one of them. "
                f"Current values: use_episode_json_instruction={self.use_episode_json_instruction}, "
                f"mirror_aug={self.mirror_aug}."
            )

        self.load(dataset_folder)

        # Mark all original episodes as non-mirrored.
        self.is_mirror = [False] * len(self.lengths)

        # Append mirrored duplicate index entries so that both the original
        # and its mirror appear as separate samples (dataset doubling).
        if self.mirror_aug and self.mirror_aug_tasks:
            self._build_mirror_entries()
            # Optionally drop all non-mirrored entries for aug tasks so that the dataset
            # contains only augmented (mirrored) samples for aug tasks.
            if self.mirror_only_aug:
                self._filter_to_mirrored_only()

        # LMDB config (only supported for unified format)
        if use_lmdb:
            if self.data_format != "unified":
                raise ValueError(
                    f"LMDB is only supported for data_format='unified', got '{self.data_format}'. "
                    f"The raw format stores images inside HDF5 files, not as separate video files."
                )
            self.init_lmdb(lmdb_path)

        if self.use_action_norm or self.use_state_norm:
            self.init_norm(dataset_folder)

    def init_norm(self, dataset_folder):
        statistics_path = os.path.join(dataset_folder, "dataset_statistics_yaobo.json")
        other_suffix = "interpolation"
        if self.unified_end_frame:
            other_suffix = other_suffix + "_unified_end_frame"
        unnorm_key = get_action_norm_key(
                base_name="robotwin", # hard-code although now have no subset, but we keep the base_name key in case we want to add more subsets in the future
                rotation_type=self.rotation_type,
                translation_action_from_state_type=self.translation_action_from_state_type,
                rotation_action_from_state_type=self.rotation_action_from_state_type,
                stride=1,
                number_steps=self.action_chunk_size,
                other_suffix=other_suffix,
                action_space=self.action_space,
            )
        self.action_norm, short_statistics_dict = load_action_norm(
                statistics_path,
                self.norm_type,
                unnorm_key,
                "action",
                clip_value=self.norm_clip_value,
            )
        self.state_norm, _ = load_action_norm(
                statistics_path,
                self.norm_type,
                unnorm_key,
                "state",
                clip_value=self.norm_clip_value,
            )
        self.norm_config = {
                "use_action_norm": self.use_action_norm,
                "use_state_norm": self.use_state_norm,
                "norm_type": self.norm_type,
                "clip_value": self.norm_clip_value,
                "unnorm_key": unnorm_key,
                "statistics_dict": short_statistics_dict,
            }

    def _load_skip_episode_set(self, dataset_folder: str) -> set[str]:
        """读 ``skip_episodes_loop_trajectory.json`` 并返回 h5 basename 集合。

        在 ``skip_loop_episodes=False`` 或文件不存在时返回空集，调用方应把
        "空集 → 不过滤" 当作正常分支处理。
        """
        if not self.skip_loop_episodes:
            return set()
        skip_path = os.path.join(dataset_folder, "skip_episodes_loop_trajectory.json")
        if not os.path.exists(skip_path):
            return set()
        with open(skip_path, "r", encoding="utf-8") as f:
            spec = json.load(f)
        return {e["h5_basename"] for e in spec.get("episodes", [])}

    def _episode_json_path(self, episode_id: int) -> str:
        """Derive episode JSON path from the h5 file path (unified format).

        Layout: <folder>/<robot>/data/<basename>.h5 → <folder>/<robot>/episode/<basename>.json
        """
        h5_path = self.h5_files[episode_id]
        data_dir = os.path.dirname(h5_path)
        robot_dir = os.path.dirname(data_dir)
        basename = os.path.splitext(os.path.basename(h5_path))[0]
        return os.path.join(robot_dir, "episode", basename + ".json")

    def _sample_episode_json_instruction(self, episode_id: int) -> str:
        """Read the episode JSON on disk and return a randomly sampled instruction."""
        json_path = self._episode_json_path(episode_id)
        with open(json_path, "r", encoding="utf-8") as f:
            pool = json.load(f)["episodes"][0].get("instruction") or []
        if not pool:
            raise ValueError(f"empty instruction list in {json_path}")
        return pool[np.random.randint(len(pool))]

    def __del__(self):
        """Cleanup: close any open H5 file handle."""
        self.close()
    
    def close(self):
        """Explicitly close the cached H5 file handle."""
        if self._current_h5_file is not None:
            self._current_h5_file.close()
            self._current_h5_file = None
            self._current_episode_id = None
    
    def __len__(self):
        return len(self.lengths)

    def get_lengths(self):
        if self.tail_sample_enabled:
            # Drop episodes with T <= tail_window_size (no body region left);
            # otherwise expose T - tail_window_size + tail_sample_count slots.
            return [
                (T - self.tail_window_size + self.tail_sample_count)
                if T > self.tail_window_size else 0
                for T in self.lengths
            ]
        # Subtract min_action_length to ensure each valid frame has at least min_action_length actions after it
        return [max(0, item - self.min_action_length) for item in self.lengths]
    
    def _get_h5_handle(self, episode_id: int):
        """Get cached H5 file handle, reopening only when episode changes.
        
        Args:
            episode_id: Episode index
            
        Returns:
            Open h5py.File handle
        """
        if self._current_episode_id != episode_id:
            if self._current_h5_file is not None:
                self._current_h5_file.close()
            h5_path = self.h5_files[episode_id]
            self._current_h5_file = h5py.File(h5_path, 'r')
            self._current_episode_id = episode_id
        return self._current_h5_file
    
    def _get_camera_images(self, f, frame_idx: int = 0) -> dict[str, np.ndarray]:
        """Extract head, left, right, front camera images from an HDF5 file handle.
        
        Args:
            f: Open h5py.File handle
            frame_idx: Frame index to extract (default: 0)
        
        Returns:
            Dict with keys 'head', 'left', 'right', 'front' containing RGB images as numpy arrays
        """
        from io import BytesIO
        
        # Use configured view order and view_number to control how many
        # camera streams are actually decoded from the HDF5 file.
        cameras = self.view_order[: self.view_number]
        images = {}
        
        for cam in cameras:
            rgb_data = f[f'observation/{cam}_camera/rgb'][frame_idx]
            # Decode compressed image bytes
            img = Image.open(BytesIO(rgb_data))
            img_array = np.array(img)
            # Added BGR to RGB conversion. The images stored in the HDF5 file are in BGR format (OpenCV convention), so we flip the channel order with [:, :, ::-1] to get proper RGB for display with matplotlib/PIL.
            if len(img_array.shape) == 3 and img_array.shape[2] == 3:
                img_array = img_array[:, :, ::-1]  # BGR -> RGB
            images[cam] = img_array

        return images

    def _load_single_view_frame(self, episode_id: int, view_name: str, frame_idx: int) -> np.ndarray:
        """Load one camera's RGB frame for a given episode (used for history frames).

        Mirrors the three image-loading paths used by the current-frame loaders
        (LMDB / raw HDF5 / unified video) so history frames are decoded the same
        way as the live views.
        """
        if self.use_lmdb:
            lmdb_env = self.get_or_init_lmdb_env()
            frame = lmdb_env.get_frame(
                video_path=self.video_paths[episode_id],
                view_name=view_name,
                frame_idx=frame_idx,
                key_func=self.get_lmdb_key,
            )
            if frame is None:
                key = self.get_lmdb_key(self.video_paths[episode_id], view_name, frame_idx)
                raise KeyError(f"history frame not found in LMDB: {key}")
            return frame

        if self.data_format == "raw":
            from io import BytesIO
            f = self._get_h5_handle(episode_id)
            rgb_data = f[f'observation/{view_name}_camera/rgb'][frame_idx]
            img = np.array(Image.open(BytesIO(rgb_data)))
            if img.ndim == 3 and img.shape[2] == 3:
                img = img[:, :, ::-1]  # BGR -> RGB
            return img

        # unified, non-LMDB: read a single frame from the corresponding video.
        from cogact.datasets.utils.video_utils import load_video_frame
        cam_folder = {
            "head": "video_headcam", "left": "video_leftcam",
            "right": "video_rightcam", "front": "video_frontcam",
        }[view_name]
        h5_path = self.h5_files[episode_id]
        robot_dir = os.path.dirname(os.path.dirname(h5_path))
        mp4 = os.path.basename(h5_path).replace('.h5', '.mp4')
        video_path = os.path.join(robot_dir, cam_folder, mp4)
        if os.path.exists(video_path):
            return load_video_frame(video_path, frame_idx)
        print(f"Warning: {video_path} not found. Using a black frame instead.")
        return np.zeros((480, 640, 3), dtype=np.uint8)

    def _get_proprio_info(self, f) -> dict:
        """Extract proprioceptive information from an HDF5 file handle (RAW format).
        
        Args:
            f: Open h5py.File handle
        
        Returns:
            Dict containing:
                - left_xyz: (T, 3) left end-effector position
                - left_rot: (T, 3, 3) left end-effector rotation matrix
                - right_xyz: (T, 3) right end-effector position
                - right_rot: (T, 3, 3) right end-effector rotation matrix
                - left_gripper: (T,) left gripper state
                - right_gripper: (T,) right gripper state
        """
        left_endpose = f['endpose/left_endpose'][:]    # (T, 7): xyz + quaternion
        right_endpose = f['endpose/right_endpose'][:]  # (T, 7): xyz + quaternion
        left_gripper = f['endpose/left_gripper'][:]    # (T,)
        right_gripper = f['endpose/right_gripper'][:]  # (T,)
        
        # Extract xyz translation (first 3 elements)
        left_xyz = left_endpose[:, :3]
        right_xyz = right_endpose[:, :3]
        
        # Extract quaternion (stored as wxyz) and convert to 3x3 rotation matrix
        left_quat_wxyz = left_endpose[:, 3:7]
        right_quat_wxyz = right_endpose[:, 3:7]
        
        # Input quaternions are wxyz, so request SciPy's scalar-first convention.
        left_rot = R.from_quat(left_quat_wxyz, scalar_first=True).as_matrix()   # (T, 3, 3)
        right_rot = R.from_quat(right_quat_wxyz, scalar_first=True).as_matrix() # (T, 3, 3)
    
        return {
            'left_xyz': left_xyz,
            'left_rot': left_rot,
            'right_xyz': right_xyz,
            'right_rot': right_rot,
            'left_gripper': left_gripper,
            'right_gripper': right_gripper,
        }

    # =====================================================================
    # RAW Format Methods
    # =====================================================================
    def _get_raw_data(self, episode_id: int, frame_id: int, skip_video: bool = False) -> tuple[dict, dict, str]:
        """Get data for a specific frame in RAW format.
        
        Args:
            episode_id: Episode index
            frame_id: Frame index within the episode
            skip_video: If True, skip loading camera images to speed up processing
            
        Returns:
            Tuple of (images_dict, proprio_info, instruction) where:
                - images_dict: Dict with keys 'head', 'left', 'right', 'front' containing RGB images
                  (empty dict if skip_video=True)
                - proprio_info: Dict containing proprioceptive information
                - instruction: Task instruction string
        """
        f = self._get_h5_handle(episode_id)
        images_dict = {} if skip_video else self._get_camera_images(f, frame_idx=frame_id)
        proprio_info = self._get_proprio_info(f)
        instruction = self.instruction[episode_id]
        return images_dict, proprio_info, instruction

    # =====================================================================
    # General VLA Format Methods
    # =====================================================================
    def _load_unified_metadata(self, folder: str):
        """Load metadata for unified format.
        
        Args:
            folder: Path to the dataset folder containing processed unified format data
            
        Expected structure:
            folder/
            ├── {robot}/
            │   ├── data/          # HDF5 files with format: {id:08d}-{task}__{embodiment}__episode{n}.h5
            │   ├── episode/       # Episode metadata JSON files
            │   ├── video_headcam/
            │   ├── video_leftcam/
            │   ├── video_rightcam/
            │   └── video_frontcam/
            
        This method populates:
            - self.lengths: List of episode lengths
            - self.h5_files: List of HDF5 file paths
            - self.instruction: List of task instructions
        """
        import json
        import glob
        
        # Find all robot folders (e.g., aloha-agilex, arx-x5, franka, piper, ur5)
        robot_folders = [d for d in os.listdir(folder) 
                        if os.path.isdir(os.path.join(folder, d))]
        
        self.lengths = []
        self.instruction = []
        self.task_names = []

        skip_set = self._load_skip_episode_set(folder)
        n_skipped_total = 0

        for robot_folder in sorted(robot_folders):
            data_folder = os.path.join(folder, robot_folder, "data")
            episode_folder = os.path.join(folder, robot_folder, "episode")

            if not os.path.exists(data_folder):
                continue

            # Get all .h5 files sorted by name
            h5_files = sorted(glob.glob(os.path.join(data_folder, "*.h5")))

            # Filter to clean-only episodes when requested
            if self.clean_only:
                h5_files = [f for f in h5_files if 'clean' in os.path.basename(f)]

            # Drop episodes listed in skip_episodes_loop_trajectory.json
            if skip_set:
                before = len(h5_files)
                h5_files = [f for f in h5_files if os.path.basename(f) not in skip_set]
                n_skipped_total += before - len(h5_files)
            
            for h5_path in h5_files:
                # Get corresponding episode metadata
                h5_basename = os.path.basename(h5_path)
                episode_json_path = os.path.join(episode_folder, h5_basename.replace(".h5", ".json"))
                
                # Read episode length from h5 file
                with h5py.File(h5_path, 'r') as f:
                    episode_length = f['state/end_space/pose'].shape[0]
                
                self.lengths.append(episode_length)
                self.h5_files.append(h5_path)
                # Video path for LMDB keying: {robot_folder}/{basename_without_ext}
                self.video_paths.append(f"{robot_folder}/{os.path.splitext(h5_basename)[0]}")
                
                # Use task name as instruction to keep consistently with raw format for now.
                # Fallback: extract task name from filename
                # Format: {id:08d}-{task}__{embodiment}__episode{n}.h5
                task_name = h5_basename.split('-', 1)[1].split('__')[0]  # e.g. "stack_blocks_two"
                instruction = task_name.replace('_', ' ')

                self.task_names.append(task_name)
                self.instruction.append(instruction)

        if skip_set:
            print(f"[RobotwinEpisodicDataset] skip_loop_episodes=True: "
                  f"removed {n_skipped_total} episodes from {len(skip_set)} listed in "
                  f"skip_episodes_loop_trajectory.json")

    def _get_unified_data(self, episode_id: int, frame_id: int, skip_video: bool = False) -> tuple[dict, dict, str]:
        """Get data for a specific frame in unified format.
        
        Args:
            episode_id: Episode index
            frame_id: Frame index within the episode
            skip_video: If True, skip loading video frames to speed up processing
            
        Returns:
            Tuple of (images_dict, proprio_info, instruction) where:
                - images_dict: Dict with keys 'head', 'left', 'right', 'front' containing RGB images
                  (empty dict if skip_video=True)
                - proprio_info: Dict containing proprioceptive information with keys:
                    - left_xyz: (T, 3) left end-effector position
                    - left_rot: (T, 3, 3) left end-effector rotation matrix
                    - right_xyz: (T, 3) right end-effector position
                    - right_rot: (T, 3, 3) right end-effector rotation matrix
                    - left_gripper: (T,) left gripper state
                    - right_gripper: (T,) right gripper state
                - instruction: Task instruction string
        """
        f = self._get_h5_handle(episode_id)
        
        if skip_video:
            images = {}
        elif self.use_lmdb:
            lmdb_env = self.get_or_init_lmdb_env()
            video_path = self.video_paths[episode_id]
            images = {}
            for cam_name in self.view_order[:self.view_number]:
                frame = lmdb_env.get_frame(
                    video_path=video_path,
                    view_name=cam_name,
                    frame_idx=frame_id,
                    key_func=self.get_lmdb_key,
                )
                if frame is None:
                    key = self.get_lmdb_key(video_path, cam_name, frame_id)
                    raise KeyError(f"Frame not found in LMDB: {key}")
                images[cam_name] = frame
        else:
            from io import BytesIO
            
            # Get video paths based on h5 file path
            h5_path = self.h5_files[episode_id]
            h5_dir = os.path.dirname(h5_path)
            robot_dir = os.path.dirname(h5_dir)
            h5_basename = os.path.basename(h5_path).replace('.h5', '.mp4')
            
            # Load videos for each camera view
            # Note: Videos are stored separately in video_{cam} folders
            from cogact.datasets.utils.video_utils import load_video_frame
            
            video_paths = {
                'head': os.path.join(robot_dir, 'video_headcam', h5_basename),
                'left': os.path.join(robot_dir, 'video_leftcam', h5_basename),
                'right': os.path.join(robot_dir, 'video_rightcam', h5_basename),
                'front': os.path.join(robot_dir, 'video_frontcam', h5_basename),
            }
            
            images = {}
            # Only load the first view_number cameras according to view_order.
            for cam_name in self.view_order[: self.view_number]:
                video_path = video_paths.get(cam_name, None)
                if video_path is None:
                    raise KeyError(f"Unknown camera view '{cam_name}' in view_order for unified Robotwin dataset")
                if os.path.exists(video_path):
                    # Load specific frame from video
                    images[cam_name] = load_video_frame(video_path, frame_id)
                else:
                    # Fallback: create black image if video doesn't exist 
                    print(f"Warning: {video_path} not found. Using a black frame instead.")
                    images[cam_name] = np.zeros((480, 640, 3), dtype=np.uint8)
        
        # Get proprioceptive information from state/end_space/pose
        # Format: [N, 2, 7] where 7 = [tx, ty, tz, qx, qy, qz, qw]
        end_pose = f['state/end_space/pose'][:]  # (T, 2, 7)
        
        # Extract left and right arm poses
        left_xyz = end_pose[:, 0, :3]   # (T, 3)
        left_quat_xyzw = end_pose[:, 0, 3:7]  # (T, 4) - already in xyzw format
        
        right_xyz = end_pose[:, 1, :3]  # (T, 3)
        right_quat_xyzw = end_pose[:, 1, 3:7]  # (T, 4) - already in xyzw format
        
        # Convert quaternions (xyzw) to rotation matrices
        left_rot = R.from_quat(left_quat_xyzw).as_matrix()   # (T, 3, 3)
        right_rot = R.from_quat(right_quat_xyzw).as_matrix() # (T, 3, 3)
        
        # Get gripper values from action/actuator_space/value
        # Format: [N, 2] where 2 = [left_gripper, right_gripper]
        gripper_values = f['action/actuator_space/value'][:]  # (T, 2)
        left_gripper = gripper_values[:, 0]   # (T,)
        right_gripper = gripper_values[:, 1]  # (T,)

        # extrinsic (T, 4, 3, 4) stores T_cam_world (world->cam, top 3 rows).
        cam_intrinsic = f['state/camera_space/intrinsic'][:]  # (T, 4, 3, 3)
        cam_extrinsic_34 = f['state/camera_space/extrinsic'][:]  # (T, 4, 3, 4)
        cam_extrinsic = np.tile(
            np.eye(4, dtype=cam_extrinsic_34.dtype),
            (cam_extrinsic_34.shape[0], cam_extrinsic_34.shape[1], 1, 1),
        )
        cam_extrinsic[..., :3, :4] = cam_extrinsic_34

        proprio_info = {
            'left_xyz': left_xyz,
            'left_rot': left_rot,
            'right_xyz': right_xyz,
            'right_rot': right_rot,
            'left_gripper': left_gripper,
            'right_gripper': right_gripper,
            'cam_intrinsic': cam_intrinsic,     # (T, 4, 3, 3)
            'cam_world2cam': cam_extrinsic,     # (T, 4, 4, 4)
        }
        
        instruction = self.instruction[episode_id]
        
        return images, proprio_info, instruction

    # =====================================================================
    # Unified get_frame
    # =====================================================================
    def _build_camera_stacks(self, cam_intrinsic_f, cam_world2cam_f, image_hw):
        """Build per-view camera stacks from raw HDF5 arrays.

        Extrinsic semantics: extrinsic[i] maps the action frame into camera i.
        When ``action_space=="camera"``, actions live in the head-camera frame, so
        the base frame is head — extrinsic[head]=I and extrinsic[i]=T_camI_camHead.
        When ``action_space=="robot"``, the base frame is world.
        """
        N = int(self.view_number)
        H, W = image_hw
        K_stack = np.zeros((N, 3, 3), dtype=np.float32)
        Kn_stack = np.zeros((N, 3, 3), dtype=np.float32)
        ext_stack = np.tile(np.eye(4, dtype=np.float32), (N, 1, 1))
        c2w_stack = np.tile(np.eye(4, dtype=np.float32), (N, 1, 1))

        if self.action_space == "camera":
            head_idx = self.h5_cam_index_map["head"]
            assert head_idx is not None, "action_space='camera' requires head cam index"
            T_ref_world = np.linalg.inv(
                np.asarray(cam_world2cam_f[head_idx], dtype=np.float32)
            ).astype(np.float32)
        else:
            T_ref_world = np.eye(4, dtype=np.float32)

        for i, view_name in enumerate(self.view_order[:N]):
            cam_idx = self.h5_cam_index_map[view_name]
            assert cam_idx is not None, (
                f"view '{view_name}' has no verified h5 camera index; "
                f"update h5_cam_index_map before enabling this view."
            )
            K = np.asarray(cam_intrinsic_f[cam_idx], dtype=np.float32)
            world2cam = np.asarray(cam_world2cam_f[cam_idx], dtype=np.float32)
            # Rebase from world to the action reference frame T_ref:
            # T_cam_ref = T_cam_world @ T_world_ref.
            ext = (world2cam @ T_ref_world).astype(np.float32)
            c2w = np.linalg.inv(ext).astype(np.float32)
            K_stack[i] = K
            Kn_stack[i] = normalize_intrinsic(K, H, W)
            ext_stack[i] = ext
            c2w_stack[i] = c2w
        return dict(
            intrinsic=K_stack,
            intrinsic_normalized=Kn_stack,
            extrinsic=ext_stack,
            cam2world=c2w_stack,
        )

    def get_frame(self, episode_id, frame_id, action_chunk_size=0, skip_video=False):
        """
        Load and return data for a specific frame.

        Returns:
            dict with keys:
                - task_name: str
                - instruction: str
                - action_list: np.ndarray [action_chunk_size, action_dim]
                - action_list_mask: np.ndarray [action_chunk_size]
                - state_list: np.ndarray [state_dim]
                - state_list_mask: np.ndarray [state_dim]
                - image_list: list of np.ndarray
                - image_mask: list of bool
                - intrinsic: np.ndarray [3, 3]
                - fov: float
        """
        # Tail-frame sampling: tail-slots (frame_id >= body_size) resample a
        # real frame from [tail_lo, tail_hi); body slots pass through.
        # tail_hi guards the edge case where episode_length is barely above
        # tail_window_size by falling back to a single-frame pool.
        if self.tail_sample_enabled:
            episode_length = self.lengths[episode_id]
            body_size = episode_length - self.tail_window_size
            if frame_id >= body_size:
                tail_lo = body_size
                tail_hi = max(tail_lo + 1,
                              episode_length - self.tail_skip_last)
                frame_id = int(np.random.randint(tail_lo, tail_hi))

        # Polymorphic call: load data using format-specific method
        images, proprio_info, instruction = self._get_data_fn(episode_id, frame_id, skip_video=skip_video)

        if self.use_episode_json_instruction:
            instruction = self._sample_episode_json_instruction(episode_id)

        # ── Mirror augmentation ──────────────────────────────────────────────
        # Deterministic: this episode_id was appended as a mirrored duplicate
        # by _build_mirror_entries(), so we always apply the transform here.
        # When skip_video=True the image flip step is skipped for efficiency;
        # proprio and instruction are still mirrored correctly.
        if self.mirror_aug and self.is_mirror[episode_id]:
            images, proprio_info, instruction = self._apply_mirror_augmentation(
                images, proprio_info, instruction, skip_images=skip_video
            )

        if skip_video:
            image_list = []
            image_mask = []
            image_types = []
        else:
            # Common post-processing: build image list using the first
            # view_number entries from the configured view order.
            required_views = self.view_order[: self.view_number]
            missing_views = [v for v in required_views if v not in images]
            if missing_views:
                raise KeyError(f"Missing views {missing_views} in loaded images for RobotwinEpisodicDataset")

            image_list = [images[v] for v in required_views]
            image_types = [self.image_type_map[v] for v in required_views]

            # Apply image post processing (augmentation, resizing, etc.)
            if self.image_aug or self.resize:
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

            # Single-view dropout: with probability `random_drop_one_view_rate`,
            # uniformly pick ONE of the currently-loaded views and remove it.
            # Distribution over per-image keep status (N = len(image_list)):
            #   - all kept                  : 1 - p
            #   - any specific view dropped : p / N
            # image_list/image_mask/image_types must be popped at the same index
            # because LightPostProcessor (cogact/datasets/post_process.py)
            # passes image_types through to the model and any length mismatch
            # would misalign view ↔ FeatureType.
            if self.random_drop_one_view_rate > 0.0 and np.random.rand() < self.random_drop_one_view_rate:
                drop_idx = int(np.random.randint(len(image_list)))
                image_list.pop(drop_idx)
                image_mask.pop(drop_idx)
                image_types.pop(drop_idx)

        # Extract robot state (position, rotation, gripper)
        right_trans = proprio_info["right_xyz"][frame_id:]  # XYZ position
        right_rot = proprio_info["right_rot"][frame_id:] # Rotation
        right_gripper = proprio_info["right_gripper"][frame_id:, np.newaxis]  # Gripper state, reshape to (T, 1)
        left_trans = proprio_info["left_xyz"][frame_id:]  # XYZ position
        left_rot = proprio_info["left_rot"][frame_id:] # Rotation
        left_gripper = proprio_info["left_gripper"][frame_id:, np.newaxis]  # Gripper state, reshape to (T, 1)

        cam_intrinsic_f = proprio_info["cam_intrinsic"][frame_id]      # (4, 3, 3)
        cam_world2cam_f = proprio_info["cam_world2cam"][frame_id]      # (4, 4, 4)
        head_cam2world = np.linalg.inv(
            cam_world2cam_f[self.h5_cam_index_map["head"]]
        ).astype(np.float32)

        if self.action_space == "camera":
            right_trans, right_rot = world_3d_to_camera_3d(
                right_trans, right_rot, head_cam2world)
            left_trans, left_rot = world_3d_to_camera_3d(
                left_trans, left_rot, head_cam2world)

        if self.unified_end_frame:
            right_rot = right_rot @ ROBOTWIN_R_TOOL_RELABEL
            left_rot  = left_rot  @ ROBOTWIN_R_TOOL_RELABEL
            # Flip gripper convention from raw open=1/close=0 to open=0/close=1.
            right_gripper = 1.0 - right_gripper
            left_gripper  = 1.0 - left_gripper

        rotation_key_name = action_state_transform.get_rotation_feature_key_name(self.rotation_type)

        # Pad / interpolate both arms via shared util; dual-arm => call twice.
        # padding_extra_length=0: robotwin does not use the hard-mask path, so
        # the loss_valid_length tolerance is irrelevant here.
        target_length = action_chunk_size + 1
        right_trans, right_rot, right_gripper, _ = pad_or_interpolate_action_chunk(
            right_trans, right_rot, right_gripper,
            target_length, self.action_chunk_fill_mode,
            padding_extra_length=0,
        )
        left_trans, left_rot, left_gripper, _ = pad_or_interpolate_action_chunk(
            left_trans, left_rot, left_gripper,
            target_length, self.action_chunk_fill_mode,
            padding_extra_length=0,
        )

        # Convert state to action representation
        action_right_trans, rotation_key_name, action_right_rot = action_state_transform.state_to_action_1d_feature(
            right_trans, right_rot,
            self.translation_action_from_state_type,
            self.rotation_action_from_state_type,
            self.rotation_type
        )
        action_left_trans, rotation_key_name, action_left_rot = action_state_transform.state_to_action_1d_feature(
            left_trans, left_rot,
            self.translation_action_from_state_type,
            self.rotation_action_from_state_type,
            self.rotation_type
        )


        # Build feature dictionaries

        # feature dictionary: state part, robotwin is bi-arm task include left/arm both:
        state_feature_dic = {
            "ROBOT_RIGHT_TRANS": right_trans[0],
            f"ROBOT_RIGHT_ROT_{rotation_key_name}": action_state_transform.roation_matrix_to_1d_feature(right_rot[0], self.rotation_type),
            "ROBOT_LEFT_TRANS": left_trans[0],
            f"ROBOT_LEFT_ROT_{rotation_key_name}": action_state_transform.roation_matrix_to_1d_feature(left_rot[0], self.rotation_type),
        }

        # feature dictionary: action part, robotwin is bi-arm task include left/arm both:
        action_feature_dic = {
            "ROBOT_RIGHT_TRANS": action_right_trans,
            f"ROBOT_RIGHT_ROT_{rotation_key_name}": action_right_rot,
            "ROBOT_RIGHT_GRIPPER": right_gripper[:-1],
            "ROBOT_LEFT_TRANS": action_left_trans,
            f"ROBOT_LEFT_ROT_{rotation_key_name}": action_left_rot,
            "ROBOT_LEFT_GRIPPER": left_gripper[:-1],
        }

        action_feature, action_feature_mask = ActionFeature.feature_dict_to_numpy(action_feature_dic)
        state_feature, state_feature_mask = StateFeature.feature_dict_to_numpy(state_feature_dic)

        if self.random_drop_state_rate > 0.0:
            if random.random() < self.random_drop_state_rate:
                state_feature_mask[:] = False
                state_feature[:] = 0.0

        if self.use_action_norm:
            action_feature = self.action_norm.normalize(action_feature)
            action_feature *= action_feature_mask
        if self.use_state_norm:
            state_feature = self.state_norm.normalize(state_feature)
            state_feature *= state_feature_mask

        if len(image_list) > 0:
            img0 = image_list[0]
            image_hw = (img0.shape[0], img0.shape[1])
        else:
            image_hw = (480, 640)
        cam_stacks = self._build_camera_stacks(
            cam_intrinsic_f, cam_world2cam_f, image_hw=image_hw,
        )
        return_dict = {
            "task_name": "robotwin",
            "instruction": self.instruction_prefix + instruction,
            "action_list": action_feature,
            "action_list_mask": action_feature_mask,
            "state_list": state_feature,
            "state_list_mask": state_feature_mask,
            "image_list": image_list,
            "image_mask": image_mask,
            "image_types": image_types,
            "intrinsic": cam_stacks["intrinsic"],
            "extrinsic": cam_stacks["extrinsic"],
            "intrinsic_normalized": cam_stacks["intrinsic_normalized"],
            "cam2world": cam_stacks["cam2world"],
        }
        return return_dict
    
    # ===========================================================
    # Mirror augmentation helpers
    # ===========================================================

    def _build_mirror_entries(self):
        """Append mirrored duplicate index entries for eligible episodes.

        For every original episode whose task name is in ``mirror_aug_tasks``,
        a mirrored duplicate is appended to the dataset index (same HDF5/video
        path, ``is_mirror=True``).  ``get_frame`` applies the transform
        deterministically whenever it sees a mirrored entry.

        Eligibility is checked against ``self.task_names`` (underscore names,
        e.g. ``"stack_blocks_two"``), which is consistent with the folder-level
        task name convention used throughout the codebase.

        Result: 50 eligible episodes → 50 original + 50 mirrored = 100 total.
        """
        n_original = len(self.lengths)  # snapshot before we start appending
        for i in range(n_original):
            if self.task_names[i] not in self.mirror_aug_tasks:
                continue
            # Duplicate all per-episode index fields.
            self.lengths.append(self.lengths[i])
            self.h5_files.append(self.h5_files[i])
            self.instruction.append(self.instruction[i])
            self.task_names.append(self.task_names[i])
            if self.video_paths:
                self.video_paths.append(self.video_paths[i])
            self.is_mirror.append(True)

    def _filter_to_mirrored_only(self):
        """Filter to keep mirrored entries for eligible tasks and originals for others.

        When ``mirror_only_aug=True``:
        • For tasks in mirror_aug_tasks: keep ONLY mirrored entries (drop originals)
        • For tasks NOT in mirror_aug_tasks: keep ONLY original entries (no changes)

        Result: dataset contains only mirror-augmented samples for eligible tasks,
        plus the full original dataset for non-eligible tasks.
        """
        eligible_indices = []
        for idx in range(len(self.lengths)):
            task_name = self.task_names[idx]
            is_mirrored = self.is_mirror[idx]

            # If task is eligible for mirror aug: keep only if mirrored
            if task_name in self.mirror_aug_tasks:
                if is_mirrored:
                    eligible_indices.append(idx)
            # If task is NOT eligible: keep only if original (not mirrored)
            else:
                if not is_mirrored:
                    eligible_indices.append(idx)

        if not eligible_indices:
            return

        self.lengths = [self.lengths[i] for i in eligible_indices]
        self.h5_files = [self.h5_files[i] for i in eligible_indices]
        self.instruction = [self.instruction[i] for i in eligible_indices]
        self.task_names = [self.task_names[i] for i in eligible_indices]
        if self.video_paths:
            self.video_paths = [self.video_paths[i] for i in eligible_indices]
        self.is_mirror = [self.is_mirror[i] for i in eligible_indices]

    @staticmethod
    def _swap_left_right_in_text(text: str) -> str:
        """Swap the words 'left' and 'right' in an instruction string.

        Uses a two-pass approach with a temporary token to avoid
        double-substitution (e.g. 'left' → 'right' → 'left' again).
        """
        text = re.sub(r'\bleft\b',  '__LEFT_TMP__',  text, flags=re.IGNORECASE)
        text = re.sub(r'\bright\b', 'left',           text, flags=re.IGNORECASE)
        text = re.sub(r'__LEFT_TMP__', 'right',        text, flags=re.IGNORECASE)
        return text

    def _apply_mirror_augmentation(
        self,
        images_dict: dict,
        proprio_info: dict,
        instruction: str,
        skip_images: bool = False,
    ) -> tuple[dict, dict, str]:
        """Reflect the sample across the robot's sagittal plane (x = 0 in world frame).

        Transformation summary
        ----------------------
        Images
            • Every camera image is flipped horizontally (numpy axis-1 reverse).
            • The 'left' and 'right' wrist camera images are additionally
              swapped because after a sagittal reflection the left wrist
              camera faces the scene that the right wrist camera did, and
              vice-versa.
            • 'head' and 'front' cameras only need the horizontal flip because
              they are positioned on the robot's symmetry axis.

        End-effector positions  (world frame)
            p_mirrored = M @ p   where  M = diag(-1, 1, 1)  (see WORLD_FRAME_MIRROR_MATRIX)
            =>  x' = -x,  y' = y,  z' = z

        End-effector rotations  (world frame)
            R_mirrored = M @ R @ M
            (M is a reflection so M^{-1} = M)

        Arm assignment
            After reflection the physical left arm occupies the position that
            the right arm had before, so the two arms are swapped.

        Instruction text
            Occurrences of 'left' and 'right' are swapped.

        Coordinate-frame reference
        --------------------------
        From  third_party/robotwin/assets/embodiments/aloha-agilex/config.yml:
            global_trans_matrix : [[1,0,0],[0,-1,0],[0,0,-1]]
            robot_pose          : [[0, -0.65, 0.0, 0.707, 0, 0, 0.707]]
        The robot is centred on x = 0 and the YZ plane is its plane of
        symmetry, therefore reflecting x is the correct transform.

        Parameters
        ----------
        images_dict  : dict[str, np.ndarray]  – camera images (H, W, 3)
        proprio_info : dict                   – end-effector poses / grippers
        instruction  : str                    – natural-language task description
        skip_images  : bool                   – if True, skip the image flip/swap
                                               (e.g. during statistics passes)

        Returns
        -------
        Mirrored versions of all three inputs.
        """
        M = self.WORLD_FRAME_MIRROR_MATRIX  # shape (3, 3), diag(-1, 1, 1)

        # ── 1. Mirror images (skipped when skip_images=True) ─────────────────
        if skip_images:
            mirrored_images = images_dict  # empty dict when skip_video; pass through
        else:
            mirrored_images: dict[str, np.ndarray] = {}
            for cam_name, img in images_dict.items():
                # Horizontal flip for all cameras
                mirrored_images[cam_name] = img[:, ::-1, :].copy()
            # Swap wrist cameras: after sagittal reflection the left wrist camera
            # now sees what the right wrist camera saw before, and vice-versa.
            if 'left' in mirrored_images and 'right' in mirrored_images:
                mirrored_images['left'], mirrored_images['right'] = (
                    mirrored_images['right'],
                    mirrored_images['left'],
                )

        # ── 2. Mirror proprioceptive data ────────────────────────────────────
        left_xyz     = proprio_info['left_xyz']     # (T, 3)
        left_rot     = proprio_info['left_rot']     # (T, 3, 3)
        left_gripper = proprio_info['left_gripper'] # (T,)
        right_xyz     = proprio_info['right_xyz']    # (T, 3)
        right_rot     = proprio_info['right_rot']    # (T, 3, 3)
        right_gripper = proprio_info['right_gripper'] # (T,)

        # Reflect positions: p' = M @ p  =>  only the x component is negated
        left_xyz_mirrored  = (M @ left_xyz.T).T   # (T, 3)
        right_xyz_mirrored = (M @ right_xyz.T).T  # (T, 3)

        # Rz(180°)
        R_fix_z = np.array([
            [-1, 0, 0],
            [ 0,-1, 0],
            [ 0, 0, 1],
        ], dtype=float)
        
        # Reflect rotation matrices: R' = M @ R @ M, then rotate 180° around Z to correct for the end-effector orientation flip caused by the reflection.
        # np.matmul broadcasts over the leading T dimension.
        left_rot_mirrored  =  M @ left_rot @ M @ R_fix_z  # (T, 3, 3)
        right_rot_mirrored =  M @ right_rot @ M @ R_fix_z  # (T, 3, 3)

        # Swap left ↔ right: after a sagittal reflection the physical left arm
        # now plays the role that the right arm played in the original episode.
        mirrored_proprio: dict = {
            'left_xyz':      right_xyz_mirrored,
            'left_rot':      right_rot_mirrored,
            'left_gripper':  right_gripper,
            'right_xyz':     left_xyz_mirrored,
            'right_rot':     left_rot_mirrored,
            'right_gripper': left_gripper,
        }

        # ── 3. Swap 'left' / 'right' in the instruction ──────────────────────
        mirrored_instruction = self._swap_left_right_in_text(instruction)

        return mirrored_images, mirrored_proprio, mirrored_instruction

    def _get_episode_length(self, h5_path: str) -> int:
        """Get episode length from an HDF5 file.
        
        Args:
            h5_path: Path to the HDF5 file.
            
        Returns:
            Number of timesteps in the episode.
        """
        with h5py.File(h5_path, 'r') as f:
            return f['endpose/right_endpose'].shape[0]
    
    def _get_episode_lengths(self, h5_folder: str) -> tuple[list[int], list[str]]:
        """Get episode lengths for all HDF5 files in a folder, sorted by episode number.
        
        Args:
            h5_folder: Path to the folder containing HDF5 episode files.
            
        Returns:
            Tuple of (lengths, h5_file_paths) where:
                - lengths: List of episode lengths (number of timesteps)
                - h5_file_paths: List of full paths to HDF5 files
        """
        import re
        
        # Get all .hdf5 files
        h5_files = [f for f in os.listdir(h5_folder) if f.endswith('.hdf5')]
        
        # Sort by episode number (extract number from filename)
        h5_files.sort(key=lambda x: int(re.search(r'\d+', x).group()))
        
        lengths = []
        h5_file_paths = []
        for fname in h5_files:
            full_path = os.path.join(h5_folder, fname)
            lengths.append(self._get_episode_length(full_path))
            h5_file_paths.append(full_path)
        
        return lengths, h5_file_paths

    def _load_raw_metadata(self, folder: str):
        """Load metadata for RAW format.
        
        Expected metadata format:
        {
            "h5_files": List[str],    # Relative paths to h5 files
            "length": List[int],      # Number of frames per episode
            "instruction": List[str]  # Task instructions
        }
        """
        # RoboTwin2.0 has 50 tasks
        ALL_TASKS = [
            "adjust_bottle", 
            "beat_block_hammer", 
            "blocks_ranking_rgb", "blocks_ranking_size",
            "click_alarmclock", "click_bell", 
            "dump_bin_bigbin", "grab_roller", 
            "handover_block","handover_mic", "hanging_mug", 
            "lift_pot", 
            "move_can_pot", 
            "move_pillbottle_pad",
            "move_playingcard_away", "move_stapler_pad", "open_laptop", "open_microwave",
            "pick_diverse_bottles", 
            "pick_dual_bottles", 
            "place_a2b_left", "place_a2b_right",
            "place_bread_basket", "place_bread_skillet", "place_burger_fries", "place_can_basket",
            "place_cans_plasticbox", "place_container_plate", 
            "place_dual_shoes", 
            "place_empty_cup",
            "place_fan", "place_mouse_pad", 
            "place_object_basket", 
            "place_object_scale", "place_object_stand", "place_phone_stand", "place_shoe", "press_stapler",
            "put_bottles_dustbin", 
            "put_object_cabinet", "rotate_qrcode", "scan_object",
            "shake_bottle_horizontally", "shake_bottle", 
            "stack_blocks_three", "stack_blocks_two", 
            "stack_bowls_three", 
            "stack_bowls_two", "stamp_seal", "turn_switch"
        ]
        # RoboTwin2.0 has 5 robots and 2 scene settings(clean/randomized)
        ALL_EMBODIMENTS = [
            "aloha-agilex_clean_50", # easy
            # "aloha-agilex_randomized_500", # hard
            # "arx-x5_clean_50", "arx-x5_randomized_500",
            # "franka_clean_50", "franka_randomized_500",
            # "piper_clean_50", "piper_randomized_500",
            # "ur5_clean_50", "ur5_randomized_500" 
        ]
        
        
        """
        {robot}_{variant}_{count}/
        ├── scene_info.json        # Scene metadata for all episodes
        ├── seed.txt               # Random seeds used for generation
        ├── data/                  # Episode trajectory data
        │   ├── episode0.hdf5
        │   ├── episode1.hdf5
        │   └── ...
        ├── _traj_data/            # Raw trajectory pickle files
        │   ├── episode0.pkl
        │   ├── episode1.pkl
        │   └── ...
        ├── instructions/          # Natural language task instructions
        │   ├── episode0.json
        │   ├── episode1.json
        │   └── ...
        └── video/                 # Rendered episode videos
            ├── episode0.mp4
            ├── episode1.mp4
            └── ...
            """
        episode_dataset_paths = []
        for task in ALL_TASKS:
            for embodiment in ALL_EMBODIMENTS:
                episode_dataset_paths.append(os.path.join(folder, f"{task}/{embodiment}"))
                
        
        self.lengths = []
        self.instruction = []
        self.task_names = []
        for episode_dataset_path in episode_dataset_paths:
            task_name = os.path.split(os.path.split(episode_dataset_path)[-2])[-1]
            embodiment_name = os.path.basename(episode_dataset_path)
            h5_folder = os.path.join(episode_dataset_path, "data")
            
            # put h5 folder episode lengths into all
            episode_dataset_lengths, h5_files = self._get_episode_lengths(h5_folder)
            self.lengths.extend(episode_dataset_lengths)
            self.h5_files.extend(h5_files)
            
            # Video paths for LMDB keying: {task}/{embodiment}/episodeN
            for h5_file in h5_files:
                episode_name = os.path.splitext(os.path.basename(h5_file))[0]  # e.g., episode0
                self.video_paths.append(f"{task_name}/{embodiment_name}/{episode_name}")
            
            # Instruction Option 1: Use task name as instruction
            instruction = task_name.replace("_", " ") # e.g., beat_block_hammer -> beat block hammer
            self.instruction.extend([instruction] * len(episode_dataset_lengths))
            self.task_names.extend([task_name] * len(episode_dataset_lengths))

    def load(self, dataset_folder: str):
        """Load metadata using format-specific method.
        
        Args:
            dataset_folder: Path to the dataset folder
        """
        self._load_metadata_fn(dataset_folder)
