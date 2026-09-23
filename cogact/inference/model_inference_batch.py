import copy
import numpy as np
from PIL import Image
from typing import Optional, List, Dict
import os
import json
from omegaconf import OmegaConf
import torch
import time

from cogact.models.vla_builder import build_vla, load_vla_checkpoint
from cogact.datasets.utils.action_norm import NormManager
from cogact.datasets.utils.action_feature import ActionFeature, StateFeature
from cogact.datasets.utils.action_state_transform import roation_matrix_to_1d_feature, action_1d_feature_to_state, rotation_1d_feature_to_matrix, get_rotation_feature_key_name, joint_action_to_state


def find_view_index(image_types, target_name):
    """Return the unique index of a named camera view."""
    assert image_types is not None, f"image_types is required to locate {target_name}"
    matches = [
        i for i, image_type in enumerate(image_types)
        if (image_type.name if hasattr(image_type, "name") else str(image_type)).upper()
        == target_name.upper()
    ]
    assert len(matches) == 1, (
        f"image_types must contain exactly one {target_name}, found {len(matches)}"
    )
    return matches[0]

def _transform_pose(trans, rot, T):
    """Apply rigid transform ``T`` (4x4, world→new) to a pose.

    ``trans`` is (3,) or (N,3); ``rot`` is (3,3) or (N,3,3); returns same shapes.
    """
    T = np.asarray(T, dtype=np.float32)
    R_T = T[:3, :3]
    t_T = T[:3, 3]
    trans = np.asarray(trans, dtype=np.float32)
    rot = np.asarray(rot, dtype=np.float32)
    single_t = trans.ndim == 1
    single_r = rot.ndim == 2
    trans_b = trans[None] if single_t else trans
    rot_b = rot[None] if single_r else rot
    new_trans = trans_b @ R_T.T + t_T
    new_rot = R_T @ rot_b
    if single_t:
        new_trans = new_trans[0]
    if single_r:
        new_rot = new_rot[0]
    return new_trans, new_rot


def transform_pose_dict(pose_dict, T, sides=("LEFT", "RIGHT")):
    """Return a copy of ``pose_dict`` with ``ROBOT_{side}_TRANS`` /
    ``ROBOT_{side}_ROT_MAT`` transformed by rigid ``T`` (world→new).
    Missing sides are silently skipped; other keys pass through unchanged.
    """
    out = copy.deepcopy(pose_dict)
    for side in sides:
        tk, rk = f"ROBOT_{side}_TRANS", f"ROBOT_{side}_ROT_MAT"
        if tk in out and rk in out:
            t, r = _transform_pose(out[tk], out[rk], T)
            out[tk] = t
            out[rk] = r
    return out


def convert_rotation_to_matrix(action: dict, rotation_rep: str) -> dict:
    """
    Convert rotation features to 3x3 rotation matrices in the action dictionary.
    This is the reverse of convert_matrix_to_rotation.

    Args:
        action: Dictionary containing action data with rotation features (ROBOT_*_ROT_6D, etc.)
        rotation_rep: Source rotation representation ("quat", "euler", or "6d")

    Returns:
        Modified action dictionary with rotation matrices added (ROBOT_*_ROT_MAT)
    """
    keyname = get_rotation_feature_key_name(rotation_rep)
    prefixes = ["ROBOT_LEFT", "ROBOT_RIGHT"]
    for prefix in prefixes:
        feature_key = f"{prefix}_ROT_{keyname}"
        if feature_key in action:
            rot_feature = np.array(action[feature_key])
            rot_mats = rotation_1d_feature_to_matrix(rot_feature=rot_feature, rotation_type=rotation_rep)
            action[f"{prefix}_ROT_MAT"] = rot_mats

    return action

def convert_matrix_to_rotation(state: dict, rotation_rep: str) -> dict:
    """
    Convert 3x3 rotation matrices to the specified rotation representation (e.g., Euler angles, quaternions, or 6D representation) in the state dictionary.
    Args:
        state: Dictionary containing state data with rotation matrices (ROBOT_*_ROT_MAT)
        rotation_rep: Target rotation representation ("quat", "euler", or "6d")
        
    Returns:
        Modified state dictionary with specified rotation representation and rotation matrices removed
    """
    keyname = get_rotation_feature_key_name(rotation_rep)
    prefixes = ["ROBOT_LEFT", "ROBOT_RIGHT"]
    for prefix in prefixes:
        rot_mat_key = f"{prefix}_ROT_MAT"
        if rot_mat_key in state:
            rot_mats = np.array(state[rot_mat_key])  # shape (l, 3, 3) or (3, 3)
            rot_feature = roation_matrix_to_1d_feature(rot_matrix=rot_mats, rotation_type=rotation_rep)
            state[f"{prefix}_ROT_{keyname}"] = rot_feature
            del state[rot_mat_key]

    return state

def compute_action_from_state(action:dict, state: dict, translation_action_from_state_type: str,
                              rotation_action_from_state_type: str, rotation_rep: str) -> dict:
    """
    Convert delta rotations and translations to absolute rotations and translations.
    The current state matrix is absolute, and the following matrices are deltas relative to the current state.
    This function converts all delta matrices to absolute matrices.
    
    Args:
        action: Dictionary containing action data with rotation matrices (ROBOT_*_ROT_MAT) and translations (ROBOT_*_TRANS)

        state: Dictionary containing the current state with absolute rotation matrices (ROBOT_*_ROT_MAT) and translations (ROBOT_*_TRANS)

        rotation_state_rep: String representing the rotation state representation ("euler", "quat", "6d", etc.)

    Returns:
        Modified action dictionary with all absolute rotation and translation matrices
    """
    key_name = get_rotation_feature_key_name(rotation_rep)
    prefixes = ["ROBOT_LEFT", "ROBOT_RIGHT"]
    for prefix in prefixes:
        rot_mat_key = f"{prefix}_ROT_MAT"
        if rot_mat_key not in state:
            if any(k.startswith(prefix) for k in state.keys()):
                raise ValueError(f"State does not contain '{rot_mat_key}' key.")
            continue

        action_rot_feature = action[f"{prefix}_ROT_{key_name}"]
        state_rot_mat = state[rot_mat_key].copy()  # shape (3, 3)
        state_translation = state[f"{prefix}_TRANS"].copy()  # shape (3,)
        action_delta_translations = np.array(action[f"{prefix}_TRANS"]).copy()  # shape (l, 3)

        trans_actions, rot_actions = action_1d_feature_to_state(
            trans_state=state_translation, rot_state=state_rot_mat,
            trans_action=action_delta_translations, rot_action=action_rot_feature,
            translation_action_from_state_type=translation_action_from_state_type,
            rotation_action_from_state_type=rotation_action_from_state_type,
            rotation_type=rotation_rep,
        )
        action[rot_mat_key] = rot_actions
        action[f"{prefix}_TRANS"] = trans_actions


def load(model_load_path, use_ema: bool = False):
    # First try to find config.yaml in the model path
    if os.path.exists(os.path.join(model_load_path, "config.yaml")):
        config_pth = os.path.join(model_load_path, "config.yaml")
    # Then try to find config.yaml in the parent directory
    elif os.path.exists(os.path.join(os.path.dirname(model_load_path), "config.yaml")):
        config_pth = os.path.join(os.path.dirname(model_load_path), "config.yaml")
    # Finally, try to find config.yaml in the parent's parent directory (for nested checkpoint structures)
    elif os.path.exists(os.path.join(os.path.dirname(os.path.dirname(model_load_path)), "config.yaml")):
        config_pth = os.path.join(os.path.dirname(os.path.dirname(model_load_path)), "config.yaml")
    # Also try config.json as fallback
    elif os.path.exists(os.path.join(model_load_path, "config.json")):
        config_pth = os.path.join(model_load_path, "config.json")
    elif os.path.exists(os.path.join(os.path.dirname(model_load_path), "config.json")):
        config_pth = os.path.join(os.path.dirname(model_load_path), "config.json")
    else:
        raise FileNotFoundError(f"Cannot find config file in {model_load_path} or its parent directories.")
    
    # Load config and convert OmegaConf to dict if needed
    if config_pth.endswith('.yaml') or config_pth.endswith('.yml'):
        configs = OmegaConf.load(config_pth)
        configs = OmegaConf.to_container(configs, resolve=True)
    else:
        with open(config_pth, 'r') as f:
            configs = json.load(f)

    model = build_vla(
        configs=configs,
        precision=configs["trainer"]["precision"],
    )
    weights_name = "weights_ema.pt" if use_ema else "weights.pt"
    weights_path = os.path.join(model_load_path, weights_name)
    if use_ema and not os.path.exists(weights_path):
        raise FileNotFoundError(f"EMA weights not found at {weights_path}")
    print(f"*** Loading weights from {weights_path} ***")
    model = load_vla_checkpoint(model, weights_path)
    return model, configs


class CogACTService:
    def __init__(
        self,
        saved_model_path: str = "",
        unnorm_key: str = None,
        image_size=None,
        cfg_scale: float = 1.0,
        num_ddim_steps: int = 10,
        use_ddim: bool = True,
        use_bf16: bool = True,
        auto_cast_bf16: bool = False,
        action_chunking: bool = True,
        use_state: bool = True,
        has_left: bool = True,
        has_right: bool = True,
        convert_delta_to_absolute: bool = True,
        convert_rotation_to_matrix: bool = True,
        dataset_class: str = "LiberoEpisodicDataset",
        sampler_type: str = "uniform",
        rescale_t: float = 1.0,
        polynomial_power: Optional[float] = None,
        use_ema: bool = False,
        args=None
    ) -> None:
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        self.saved_model_path = saved_model_path
        self.unnorm_key = unnorm_key

        print(f"*** unnorm_key: {unnorm_key} ***")

        # Load ActionFeature/StateFeature layout BEFORE building the model
        self.load_action_feature_config(saved_model_path)

        self.vla, self.configs = load(saved_model_path, use_ema=use_ema)
        
        if use_bf16:
            print(f"*** Using bf16 ***")
            self.vla = self.vla.to(torch.bfloat16)
        self.use_bf16 = use_bf16
        self.auto_cast_bf16 = auto_cast_bf16
        self.vla = self.vla.to("cuda").eval()
        self.cfg_scale = cfg_scale

        self.image_size = self._normalize_image_size(image_size)
        self.use_ddim = use_ddim
        self.num_ddim_steps = num_ddim_steps
        self.action_chunking = action_chunking
        self.use_state = use_state
        self.has_left = has_left
        self.has_right = has_right
        self.convert_delta_to_absolute = convert_delta_to_absolute
        self.convert_rotation_to_matrix = convert_rotation_to_matrix
        self.dataset_class = dataset_class
        # Default flow-matching sampler used by step() when caller doesn't override.
        self.sampler_type = sampler_type
        self.rescale_t = float(rescale_t)
        self.polynomial_power = polynomial_power

        self.args = args
        self.reset()
        self.load_norm_config(saved_model_path, unnorm_key=unnorm_key)

        datasets_params = self.configs.get("train_dataset", {}).get("datasets_params", {})
        self.has_progress = self._resolve_has_progress(datasets_params, self.dataset_class)

        print(f"*** convert_delta_to_absolute: {self.convert_delta_to_absolute} ***")
        print(f"*** convert_rotation_to_matrix: {self.convert_rotation_to_matrix} ***")
        print(f"*** use_state: {self.use_state} ***")
        print(f"*** has_left: {self.has_left} ***")
        print(f"*** has_right: {self.has_right} ***")
        print(f"*** has_progress (from config): {self.has_progress} ***")

    @staticmethod
    def _normalize_image_size(image_size):
        """Normalize resize configuration to None or a list of PIL (W, H) tuples."""
        if image_size is None:
            return None
        if len(image_size) == 0:
            raise ValueError("image_size cannot be empty")
        if isinstance(image_size, tuple) and len(image_size) == 2:
            image_size = [image_size]
        elif isinstance(image_size, list) and len(image_size) == 2 and all(
                isinstance(v, (int, np.integer)) for v in image_size):
            image_size = [tuple(image_size)]
        elif isinstance(image_size, list) and len(image_size) == 1 and isinstance(
                image_size[0], (int, np.integer)):
            image_size = [(int(image_size[0]), int(image_size[0]))]
        sizes = [tuple(int(v) for v in size) for size in image_size]
        if any(len(size) != 2 for size in sizes):
            raise ValueError(f"image_size entries must be (W, H), got {image_size}")
        if any((w <= 0 or h <= 0) for w, h in sizes):
            return None
        return sizes

    @staticmethod
    def _resolve_has_progress(datasets_params, dataset_class):
        """Resolve progress supervision with dataset-specific precedence."""
        return bool(datasets_params.get(dataset_class, {}).get(
            "use_progress", datasets_params.get("common", {}).get("use_progress", False)
        ))

    
    def load_norm_config(self, saved_model_path: str, unnorm_key: str = None) -> None:
        self.action_norm = None
        self.state_norm = None
        self.norm_manager = NormManager()
        dataset_statistics_path = os.path.join(saved_model_path, "norm_config.json")
        if not os.path.exists(dataset_statistics_path):
            print(f"Norm config file not found at {dataset_statistics_path}. Skipping loading norm config.")
            return None
        with open(dataset_statistics_path, "r") as f:
            norm_config = json.load(f)
        if len(norm_config) == 0:
            print("Nothing in norm_config.json")
            return None
        if len(norm_config) == 1:
            cfg = norm_config[0]
        else:
            assert unnorm_key is not None, (
                f"norm_config has {len(norm_config)} blocks "
                f"({[c['unnorm_key'] for c in norm_config]}); "
                "caller must pass --unnorm_key to pick one."
            )
            picks = [c for c in norm_config if unnorm_key in c["unnorm_key"]]
            assert len(picks) == 1, (
                f"unnorm_key={unnorm_key!r} matched {len(picks)} blocks in norm_config; "
                f"available: {[c['unnorm_key'] for c in norm_config]}"
            )
            cfg = picks[0]
        print(f"*** Using norm block: {cfg['unnorm_key']} ***")
        self.norm_manager.load_from_norm_config(
            cfg,
        )
        if cfg["use_action_norm"]:
            assert self.norm_manager.has_key("action"), \
                "NormManager: 'action' key not found after loading norm_config"
            self.action_norm = self.norm_manager.norms["action"]
        if cfg["use_state_norm"]:
            assert self.norm_manager.has_key("state"), \
                "NormManager: 'state' key not found after loading norm_config"
            self.state_norm = self.norm_manager.norms["state"]


    def load_action_feature_config(self, saved_model_path: str) -> None:
        """Load ActionFeature/StateFeature dimension mappings from checkpoint if available."""
        action_feature_path = os.path.join(saved_model_path, "action_feature.json")
        if not os.path.exists(action_feature_path):
            print(f"Action feature config not found at {action_feature_path}. Using codebase defaults.")
            return
        with open(action_feature_path, "r") as f:
            action_feature_config = json.load(f)
        ActionFeature.from_dict(action_feature_config["ActionFeature"])
        StateFeature.from_dict(action_feature_config["StateFeature"])
        print(f"Loaded ActionFeature/StateFeature config from {action_feature_path}")

    def reset(self) -> None:
        pass
    
    def preprocess_text(self, task_description, verbose=False):
        instruction_prefix = self.configs["train_dataset"]["datasets_params"][self.dataset_class].get("instruction_prefix", "")
        if verbose: print(f"Instruction prefix from config: '{instruction_prefix}', dataset class: {self.dataset_class}")
        if instruction_prefix != "" and not instruction_prefix.endswith(" "):
            instruction_prefix += " "
        assert isinstance(task_description, list)
        task_description = [instruction_prefix + td for td in task_description]
        if verbose: print(f"Full instruction after adding prefix: '{task_description}'")
        return task_description
    
    def preprocess_image(self, batch_images, verbose=False):
        new_images = []
        
        assert isinstance(batch_images, list) and isinstance(batch_images[0], list), "batch_images should be a list of list of images (to support batch inference), but got different format. batch_images: {}".format(batch_images)
        if verbose: print(f"Number of input images: {len(batch_images[0])}")
        
        for image_list in batch_images:
            if self.image_size is None:
                resize_sizes = [None] * len(image_list)
            elif len(self.image_size) == 1:
                resize_sizes = self.image_size * len(image_list)
            elif len(self.image_size) == len(image_list):
                resize_sizes = self.image_size
            else:
                raise ValueError(
                    f"image_size has {len(self.image_size)} entries but input has "
                    f"{len(image_list)} views; provide one size or one per view"
                )
            new_image_list = []
            for view_index, image in enumerate(image_list):
                if isinstance(image, Image.Image):
                    size = resize_sizes[view_index]
                    resized_image = image.resize(size, resample=Image.LANCZOS) if size else image
                    # Mask head/first images if use_head_image is False (assuming first 1 are head images)
                    if verbose:
                        print(f"Resized image: {resized_image.size}")
                    new_image_list.append(resized_image)
                else:
                    raise ValueError("Currently only support image input as PIL Image, but got numpy array. Please modify the image processing code in model_inference.py to support numpy array input if you want to use numpy array as input.")
            new_images.append(new_image_list)
        return new_images
    
    def preprocess_state(self, use_state, states, model_rotation_rep, verbose=False):
        B = len(states)
        # Check if the model was trained with state_include_gripper
        state_include_gripper = self.configs["train_dataset"]["datasets_params"]["common"].get("state_include_gripper", False)
        if use_state:
            assert states is not None, "State is enabled (use_state=True) but state is None"
            states_np, states_mask_np = [], []
            for state in states:
                assert isinstance(state, dict)
                # Remove gripper-related keys from state if the model was not trained with gripper state
                if not state_include_gripper:
                    for key in [k for k in state if "GRIPPER" in k.upper()]:
                        del state[key]
                convert_matrix_to_rotation(state, model_rotation_rep)
                if verbose: print(f"State keys: {list(state.keys())}")
                for key in list(state.keys()):
                    if isinstance(state[key], list):
                        state[key] = np.array(state[key], dtype=np.float32)
                    if verbose: print(f"State key: {key}, value: {state[key]}")
                current_state, current_state_mask = StateFeature.feature_dict_to_numpy(
                    state, 
                )
                states_np.append(current_state.reshape((1, -1)))
                states_mask_np.append(current_state_mask.reshape((1, -1)))
            states_np = np.concatenate(states_np, axis=0)  # shape (B, state_dim)
            states_mask_np = np.concatenate(states_mask_np, axis=0)  # shape (B, state_dim)
            if self.state_norm is not None:
                states_np = self.state_norm.normalize(states_np, clip=False)
                states_np = states_np * states_mask_np.astype(np.float32)
        else:
            if verbose: print("State is disabled (use_state=False), masking state to zeros")
            state_dim = StateFeature.ALL_FEATURES[1]
            states_np = np.zeros((B, state_dim), dtype=np.float32)
            states_mask_np = np.zeros((B, state_dim), dtype=bool)
        return states_np, states_mask_np

    def step(
        self, image_list,
        task_description: List[str] = None,
        cfg_scale: Optional[float] = None,
        num_ddim_steps: Optional[int] = None,
        state: List[Dict] = None,
        rescale_t: Optional[float] = None,
        sampler_type: Optional[str] = None,
        polynomial_power: Optional[float] = None,
        verbose = True,
        return_dict: bool = False,
        image_types: Optional[List[List["FeatureType"]]] = None,
        **kwargs,
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        """
        Input:
            image_list: List of list of PIL Images, shape (B, num_images)
            task_description: List of strings, shape (B,)
            state: List of dict, each dict contains the state information for one sample in the batch
            rescale_t: The rescaling factor for the predicted noise at each step. The final predicted action will be the sum of the predicted noise multiplied by rescale_t at each step.
            sampler_type: Flow-matching time-schedule sampler. One of 'uniform', 'rescale', 'polynomial' (mutually exclusive with the other schedule knobs).
            polynomial_power: Only used when sampler_type='polynomial'. Schedule is t_i = (1 - i/N)**polynomial_power.
            verbose: Whether to print verbose information during inference, such as the time taken for each step and the predicted action values.
            return_dict: Whether to return the results in a dictionary format. If False, the function will return a list of action dictionaries. If True, the function will return a dictionary with key "action" and value as the list of action dictionaries.
        Output:
            If return_dict is False, the output will be a list of action dictionaries, each dictionary contains the predicted action for one sample in the batch. The keys of the dictionary are the action dimension names, and the values are the predicted action values in numpy array format.
            If return_dict is True, the output will be a dictionary with key "action" and value as the list of action dictionaries.

        """
        if cfg_scale is None:
            cfg_scale = self.cfg_scale
        if num_ddim_steps is None:
            num_ddim_steps = self.num_ddim_steps
        if sampler_type is None:
            sampler_type = self.sampler_type
        if rescale_t is None:
            rescale_t = self.rescale_t
        if polynomial_power is None:
            polynomial_power = self.polynomial_power
        
        start_time = time.time()

        # Per-view camera stacks. Each is a list (len=B) of list-of-views.
        # ``intrinsics_per_view[b][i]`` is the normalized intrinsic for view i;
        # ``extrinsics_per_view[b][i]`` is world2cam for view i. Head/gripper
        # views are located by matching image_types against IMAGE_HEAD /
        # IMAGE_RIGHT — see ``construct_extra_params``.
        intrinsics_per_view = kwargs.pop("intrinsics_per_view", None)
        extrinsics_per_view = kwargs.pop("extrinsics_per_view", None)

        task_description = self.preprocess_text(task_description, verbose=verbose)
        image_list = self.preprocess_image(image_list, verbose=verbose)
        B = len(task_description)
        self._validate_camera_inputs(
            B, image_types, intrinsics_per_view, extrinsics_per_view
        )
        if extrinsics_per_view is not None:
            extrinsics_per_view = [
                [self._as_4x4(extrinsic) for extrinsic in sample]
                for sample in extrinsics_per_view
            ]
        model_rotation_rep = self.configs["train_dataset"]["datasets_params"]["common"]["rotation_type"]

        # Parse "+" delimited multi-type config parameters
        rotation_types = model_rotation_rep.split("+")
        primary_rotation_type = rotation_types[0]
        state_rotation_type = self.configs["train_dataset"]["datasets_params"]["common"].get("state_rotation_type", None) or primary_rotation_type

        action_space = self.configs["train_dataset"]["datasets_params"]["common"]["action_space"]
        action_spaces = action_space.split("+")
        primary_action_space = action_spaces[0]
        state_space = self.configs["train_dataset"]["datasets_params"]["common"].get("state_space", "robot")
        action_mask, action_dim_names = self.vla.get_mask_from_action_space(action_space, B, rotation_rep=model_rotation_rep, has_left=self.has_left, has_right=self.has_right, include_progress=self.has_progress, action_feature_cls=ActionFeature)
        action_mask_np = action_mask.cpu().numpy()
        # Cotrain checkpoints reserve the leading rows for auxiliary vision
        # tasks. Match training by masking them during robot action sampling;
        # keep the 2-D feature mask for decoding the robot rows below.
        vla_prepend_rows = int(self.configs.get("vla_prepend_rows", 0))
        if vla_prepend_rows > 0:
            T = self.vla.future_action_window_size + 1
            action_mask = action_mask[:, None, :].expand(-1, T, -1).clone()
            action_mask[:, :vla_prepend_rows, :] = False
        if verbose: print("action dim names:", action_dim_names)

        raw_state = copy.deepcopy(state)

        # T_ref: rigid transform world -> reference frame in which the model
        # was trained to reason about state / action / extrinsics.
        # None means "no transform" (i.e. reference frame == world, robot space).
        # For state_space=="camera" it is the head-camera world2cam (per batch).
        T_ref_list = None
        if state_space == "camera":
            assert image_types is not None, "state_space is 'camera' but image_types not provided"
            assert extrinsics_per_view is not None, \
                "state_space is 'camera' but extrinsics_per_view not provided"
            T_ref_list = []
            for b in range(B):
                idx = find_view_index(image_types[b], "IMAGE_HEAD")
                T_ref_list.append(np.asarray(extrinsics_per_view[b][idx], dtype=np.float32))

        # State in reference frame (falls back to world when T_ref is None).
        if T_ref_list is None:
            state_in_ref = state
        else:
            state_in_ref = [transform_pose_dict(state[i], T_ref_list[i]) for i in range(B)]
        current_state, current_state_mask = self.preprocess_state(self.use_state, state_in_ref, state_rotation_type, verbose=verbose)

        extra_kwargs = {}

        # PRoPE inputs: per-view normalized intrinsic + cam0->cami transform.
        # Read from the model's config, which is already normalized to the
        # current schema (see cogact/models/vla/cogactv2/config_migration.py).
        pe_type = self.vla.configs.get("act_head", {}).get("position_embedding", {}).get("pe_type", None)
        if pe_type == "prope" or (pe_type is not None and "raype" in pe_type):
            extra_kwargs.update(self._build_prope_extra_kwargs(
                B, intrinsics_per_view, extrinsics_per_view))

        model_parameter = next(self.vla.parameters())
        for key, value in extra_kwargs.items():
            if value.is_floating_point():
                value = value.to(
                    device=model_parameter.device,
                    dtype=model_parameter.dtype,
                )
            else:
                value = value.to(device=model_parameter.device)
            extra_kwargs[key] = value

        with torch.inference_mode():
            with torch.autocast("cuda", enabled=self.auto_cast_bf16, dtype=torch.bfloat16):
                prediction_dic = self.vla.predict_action_batch(
                    image=image_list,
                    instruction=task_description,
                    current_state=current_state,
                    current_state_mask=current_state_mask,
                    cfg_scale=cfg_scale,
                    use_ddim=self.use_ddim,
                    num_ddim_steps=num_ddim_steps,
                    is_hand=False,
                    action_mask_torch=action_mask,
                    rescale_t=rescale_t,
                    sampler_type=sampler_type,
                    polynomial_power=polynomial_power,
                    return_dict=True,
                    image_types=image_types,
                    **extra_kwargs
                    )
                if self.action_norm is not None:
                    prediction_dic["action"] = self.norm_manager.unnormalize(
                        "action", prediction_dic["action"]
                    )
                if self.has_progress:
                    progress_start, progress_end = ActionFeature.PROGRESS
                    prediction_dic["action"][..., progress_start:progress_end] = np.clip(
                        prediction_dic["action"][..., progress_start:progress_end], 0.0, 1.0
                    )

        action_feature = prediction_dic["action"]

        # The model predicts auxiliary rows followed by the robot chunk.
        # Only the latter belongs in the public action response.
        if vla_prepend_rows > 0:
            action_feature = action_feature[:, vla_prepend_rows:, :]

        action_dic = ActionFeature.feature_numpy_to_dict(
            action_feature,
            feature_mask=action_mask_np,
            keys=action_dim_names,
        )
        translation_action_from_state_type = self.configs["train_dataset"]["datasets_params"]["common"]["translation_action_from_state_type"]
        rotation_action_from_state_type = self.configs["train_dataset"]["datasets_params"]["common"]["rotation_action_from_state_type"]

        # Parse "+" delimited action types — use primary (index 0) for T0 output
        trans_action_types = translation_action_from_state_type.split("+")
        rot_action_types = rotation_action_from_state_type.split("+")

        needs_step_by_step = (not self.convert_delta_to_absolute) and (
            trans_action_types[0] in ("local_prev", "global_prev")
            or rot_action_types[0] in ("local_prev", "global_prev")
        )

        action_dic_list = []
        for i in range(B):
            single_action_dic = {k: v[i] for k, v in action_dic.items()}

            if self.convert_delta_to_absolute:
                if primary_action_space == "joint":
                    joint_action_type = self.configs["train_dataset"]["datasets_params"]["common"].get(
                        "joint_action_from_state_type", "abs")
                    if joint_action_type != "abs" and "ROBOT_RIGHT_JOINTS" in single_action_dic:
                        current_joints = np.array(raw_state[i]["ROBOT_RIGHT_JOINTS"], dtype=np.float32)
                        delta_joints = np.array(single_action_dic["ROBOT_RIGHT_JOINTS"])
                        single_action_dic["ROBOT_RIGHT_JOINTS"] = joint_action_to_state(
                            current_joints, delta_joints, joint_action_type
                        )
                else:
                    state_ref = raw_state[i] if T_ref_list is None else transform_pose_dict(
                        raw_state[i], T_ref_list[i]
                    )
                    compute_action_from_state(
                        single_action_dic, state_ref,
                        rotation_rep=primary_rotation_type,
                        translation_action_from_state_type=trans_action_types[0],
                        rotation_action_from_state_type=rot_action_types[0],
                    )
                    if T_ref_list is not None:
                        T_ref_inv = np.linalg.inv(T_ref_list[i]).astype(np.float32)
                        single_action_dic = transform_pose_dict(single_action_dic, T_ref_inv)
            else:
                convert_rotation_to_matrix(single_action_dic, primary_rotation_type)

            for key in single_action_dic:
                single_action_dic[key] = single_action_dic[key].tolist()
            action_dic_list.append(single_action_dic)

        if verbose:
            for action_dic in action_dic_list:
                self.print_action_dic(action_dic)

        end_time = time.time()
        if verbose: print(f"Time taken for inference: {(end_time - start_time) * 1000:.2f} ms")
        if verbose: print(f"Instruction: {task_description}")
        if verbose and self.args is not None: print(f"Model path: {self.args.saved_model_path} at port {self.args.port}")
        if return_dict:
            # Return list of dict, each dict has action and action_type_info
            action_type_info = {
                "translation_type": trans_action_types[0],
                "rotation_type": rot_action_types[0],
                "action_space": primary_action_space,
                "camera_to_robot_converted": T_ref_list is not None,
                "needs_step_by_step": needs_step_by_step,
            }
            return [
                {"action": action_dic, "action_type_info": action_type_info}
                for action_dic in action_dic_list
            ]
        else:
            return action_dic_list

    @staticmethod
    def _validate_camera_inputs(B, image_types, intrinsics_per_view, extrinsics_per_view):
        """Validate batch and view dimensions for the per-view camera protocol."""
        camera_values = (intrinsics_per_view, extrinsics_per_view)
        if any(value is not None for value in camera_values):
            assert image_types is not None, \
                "image_types is required when per-view camera matrices are provided"
        for name, value in (
            ("image_types", image_types),
            ("intrinsics_per_view", intrinsics_per_view),
            ("extrinsics_per_view", extrinsics_per_view),
        ):
            if value is not None:
                assert len(value) == B, f"{name} batch size {len(value)} != {B}"
        if image_types is None:
            return
        for b in range(B):
            n_views = len(image_types[b])
            assert n_views > 0, f"batch {b}: image_types cannot be empty"
            if intrinsics_per_view is not None:
                assert len(intrinsics_per_view[b]) == n_views, (
                    f"batch {b}: {len(intrinsics_per_view[b])} intrinsics for {n_views} image types"
                )
                for intrinsic in intrinsics_per_view[b]:
                    assert np.asarray(intrinsic).shape == (3, 3), \
                        f"batch {b}: intrinsic must have shape (3, 3)"
            if extrinsics_per_view is not None:
                assert len(extrinsics_per_view[b]) == n_views, (
                    f"batch {b}: {len(extrinsics_per_view[b])} extrinsics for {n_views} image types"
                )
                for extrinsic in extrinsics_per_view[b]:
                    assert np.asarray(extrinsic).shape in ((3, 4), (4, 4)), \
                        f"batch {b}: extrinsic must have shape (3, 4) or (4, 4)"

    @staticmethod
    def _as_4x4(transform):
        transform = np.asarray(transform, dtype=np.float32)
        if transform.shape == (4, 4):
            return transform
        output = np.eye(4, dtype=np.float32)
        output[:3, :4] = transform
        return output

    def _build_prope_extra_kwargs(self, B, intrinsics_per_view, extrinsics_per_view):
        """Build ``intrinsic_normalized`` + ``cam2world`` for PRoPE act_head.

        Matches the training-side layout in ``RobotwinEpisodicDataset``
        (``_build_camera_stacks``): ``intrinsic_normalized`` is per-view
        normalized K (scale-invariant), and ``cam2world`` is the per-view
        ``T_world_camI = inv(world2cam_I)`` — an absolute pose in the world
        frame, not a cam0-relative transform.
        """
        assert intrinsics_per_view is not None and extrinsics_per_view is not None, (
            "act_head.pe_type='prope' requires per-view intrinsics_per_view (normalized) "
            "and extrinsics_per_view (world2cam) in the request"
        )
        n_views = max(len(v) for v in intrinsics_per_view)

        kn_batch = np.tile(np.eye(3, dtype=np.float32), (B, n_views, 1, 1))
        c2w_batch = np.tile(np.eye(4, dtype=np.float32), (B, n_views, 1, 1))
        for b in range(B):
            Kns_b = intrinsics_per_view[b]
            Ts_b = extrinsics_per_view[b]
            assert len(Kns_b) == n_views and len(Ts_b) == n_views, (
                f"batch {b}: view count mismatch ({len(Kns_b)} K, {len(Ts_b)} E, expected {n_views})"
            )
            for i in range(n_views):
                kn_batch[b, i] = np.asarray(Kns_b[i], dtype=np.float32).reshape(3, 3)
                world2cam_i = self._as_4x4(Ts_b[i])
                c2w_batch[b, i] = np.linalg.inv(world2cam_i).astype(np.float32)
        dtype = torch.bfloat16 if self.use_bf16 else torch.float32
        return {
            "intrinsic_normalized": torch.tensor(kn_batch, dtype=dtype).to("cuda"),
            "cam2world": torch.tensor(c2w_batch, dtype=dtype).to("cuda"),
        }

    def print_action_dic(self, action_dic):
        for key in action_dic:
            print(f"Action key: {key}")
            if "GRIPPER" in key:
                print(f"Gripper action values:")
                v = np.array(action_dic[key])[:, 0].tolist()
                for i in range(0, len(v), 10):
                    sub_v = v[i:i+10]
                    print_s = " ".join([f"{x:.2f}" for x in sub_v])
                    print(f"  {print_s}")
            elif "PROGRESS" in key:
                print(f"Progress action values: {action_dic[key]}")
            else:
                for i in range(len(action_dic[key])):
                    print(f"Action {i} values: {action_dic[key][i]}")
