# Source: cogact/inference/model_inference_batch.py

from .state_utils import filter_joint_state, robotwin_world_to_reference
import copy
from functools import wraps
import numpy as np
from PIL import Image
from typing import Optional, List, Dict
import os
import json
from omegaconf import OmegaConf
import torch
import time

from ... import resolve_inference_preset
from ..models.vla_builder import build_vla, load_vla_checkpoint
from .extra_params import construct_extra_params, find_view_index
from ..datasets.utils.action_norm import NormManager
from ..datasets.utils.action_feature import ActionFeature, StateFeature
from ..datasets.utils.action_state_transform import roation_matrix_to_1d_feature, action_1d_feature_to_state, rotation_1d_feature_to_matrix, get_rotation_feature_key_name, joint_action_to_state

def _empty_cache_after_step(inference):
    """Release unused CUDA cache after a successful service inference returns.

    Args:
        inference: Callable service method accepting batched observations and
            returning decoded CPU actions; its local tensors expire before cleanup.
    Returns:
        Callable preserving the method signature and outputs, with optional cleanup.
    """
    @wraps(inference)
    def wrapped(self, *args, **kwargs):
        """Run inference and optionally release its unused CUDA allocations.

        Args:
            self: CogACTService instance with empty_cache_after_inference configured.
            *args: Positional image batches and optional inference parameters.
            **kwargs: Keyword instructions, state, camera calibration, history,
                sampling settings and output-format options forwarded to inference.
        Returns:
            The original batch of decoded CPU action dictionaries and metadata.
        """
        result = inference(self, *args, **kwargs)
        if self.empty_cache_after_inference:
            torch.cuda.empty_cache()
        return result

    return wrapped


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
    prefixes = ["ROBOT_LEFT", "ROBOT_RIGHT", "HUMAN_LEFT", "HUMAN_RIGHT"]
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
    prefixes = ["ROBOT_LEFT", "ROBOT_RIGHT", "HUMAN_LEFT", "HUMAN_RIGHT"]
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
    prefixes = ["ROBOT_LEFT", "ROBOT_RIGHT", "HUMAN_LEFT", "HUMAN_RIGHT"]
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


def load(model_load_path, use_ema: bool = False, strict: bool = False,
         attn_backend: Optional[str] = None):
    """Load model weights with VLM token packing disabled in memory for inference.

    Args:
        model_load_path: str checkpoint directory containing weights and resolved config.yaml.
        use_ema: bool, default False; True selects weights_ema.pt.
        strict: bool, default False; forwarded to the shared checkpoint
            loader to require exact parameter keys and shapes when True.
        attn_backend: Optional str (auto, sdpa, fa2, fa4, eager); None keeps
            checkpoint settings. Otherwise overrides encoder and policy-head
            backends in memory.

    Returns:
        tuple: Loaded VLA model and inference-adjusted configuration dict.
    """
    configs = OmegaConf.load(os.path.join(model_load_path, "config.yaml"))
    configs = OmegaConf.to_container(configs, resolve=True)

    model_config = configs.get("model", configs)
    if model_config.get("pack_vlm_tokens", False):
        model_config["pack_vlm_tokens"] = False
        print("*** Disabling VLM token packing for inference ***")

    if attn_backend is not None:
        model_config["attn_backend"] = attn_backend
        pending = [model_config]
        while pending:
            node = pending.pop()
            if isinstance(node, dict):
                if "attn_backend" in node:
                    node["attn_backend"] = attn_backend
                pending.extend(node.values())
            elif isinstance(node, list):
                pending.extend(node)
        print(f"*** Overriding model attention backend: {attn_backend} ***")

    model = build_vla(configs=configs)
    weights_name = "weights_ema.pt" if use_ema else "weights.pt"
    weights_path = os.path.join(model_load_path, weights_name)
    if use_ema and not os.path.exists(weights_path):
        raise FileNotFoundError(f"EMA weights not found at {weights_path}")
    print(f"*** Loading weights from {weights_path} ***")
    model = load_vla_checkpoint(model, weights_path, strict=strict)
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
        use_bf16: bool = False,
        auto_cast_bf16: bool = True,
        action_chunking: bool = True,
        use_state: bool = True,
        has_left: bool = True,
        has_right: bool = True,
        convert_delta_to_absolute: bool = True,
        convert_rotation_to_matrix: bool = True,
        dataset_class: str = "BridgeEpisodicDataset",
        sampler_type: str = "uniform",
        rescale_t: float = 1.0,
        polynomial_power: Optional[float] = None,
        use_ema: bool = False,
        args=None,
        cfg_baseline: str = "all_masked",
        strict: bool = False,
        attn_backend: Optional[str] = None,
        empty_cache_after_inference: bool = False,
        inference_preset: str = "none",
        *,
        fp32: bool = False,
        trim_condition_padding: bool = False,
    ) -> None:
        """Load a checkpoint and configure batched robot-action inference.

        Args:
            self: CogACTService instance.
            saved_model_path: str checkpoint directory, default empty.
            unnorm_key: str normalization block name; None selects the available block.
            image_size: None uses the selected training dataset's resize settings;
                (W, H) or a list of per-view pairs overrides them, (0, 0) disables resize.
            cfg_scale: float guidance strength, default 1 disables CFG.
            num_ddim_steps: int sampling steps, default 10.
            use_ddim: bool compatibility sampling flag, default True.
            use_bf16: bool convert weights to bfloat16; default False keeps FP32 weights.
            auto_cast_bf16: bool enable BF16 inference autocast, default True.
            fp32: Use full FP32 inference with autocast and TF32 disabled.
                By default the service uses FP32 weights with BF16 autocast.
            trim_condition_padding: Trim the common masked suffix before action sampling.
            inference_preset: "none" uses the protocol settings. "bf16_trim" and
                "fp32_trim" trim the common masked condition suffix with FP32
                weights and SDPA. "bf16_trim" enables BF16 autocast.
                "fp32" and "fp32_trim" disable autocast and TF32 at server startup.
                "fp32" preserves the full condition length.
            empty_cache_after_inference: bool, default False; release unused CUDA
                allocator cache after each successful batched step, trading speed
                for more free memory for other GPU processes.
            action_chunking: bool return action chunks, default True.
            use_state: bool include robot state, default True.
            has_left: bool enable left-arm outputs, default True.
            has_right: bool enable right-arm outputs, default True.
            convert_delta_to_absolute: bool, default True; decode absolute poses and
                apply reference-to-world transforms. False keeps the model's action
                types and reference frame.
            convert_rotation_to_matrix: bool decode rotation matrices, default True.
            dataset_class: str dataset decoder class, default BridgeEpisodicDataset.
            sampler_type: str integration schedule, default uniform.
            rescale_t: float schedule rescaling, default 1.
            polynomial_power: Positive float polynomial exponent; None for other schedules.
            use_ema: bool load EMA weights, default False.
            args: argparse namespace of serving options; None when not supplied.
            cfg_baseline: str all_masked (default), visual_only or unmasked none.
            strict: bool, default False; True requires exact checkpoint
                parameter keys and shapes.
            attn_backend: Optional str (auto, sdpa, fa2, fa4, eager); None keeps
                checkpoint settings, otherwise overrides encoder and policy-head backends.

        Returns:
            None.
        """
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        inference_preset = resolve_inference_preset(
            inference_preset, fp32=fp32, trim_condition_padding=trim_condition_padding,
            auto_cast_bf16=auto_cast_bf16,
        )
        if inference_preset != "none":
            if use_bf16 or attn_backend not in (None, "sdpa"):
                raise ValueError("Optimized inference presets require FP32 weights and SDPA")
            attn_backend = "sdpa"
            auto_cast_bf16 = inference_preset == "bf16_trim"
        self.inference_preset = inference_preset
        self.saved_model_path = saved_model_path
        self.unnorm_key = unnorm_key

        print(f"*** unnorm_key: {unnorm_key} ***")

        # Load ActionFeature/StateFeature layout BEFORE building the model
        self.load_action_feature_config(saved_model_path)

        self.vla, self.configs = load(
            saved_model_path, use_ema=use_ema, strict=strict, attn_backend=attn_backend,
        )

        from ..utils.first_frame import validate_first_frame_model
        from .first_frame_memory import FirstFrameMemory
        self.first_frame = validate_first_frame_model(self.configs)
        self.first_frame_memory = FirstFrameMemory(self.first_frame)

        if use_bf16:
            print(f"*** Using bf16 ***")
            self.vla = self.vla.to(torch.bfloat16)
        else:
            self.vla = self.vla.float()
        self.use_bf16 = use_bf16
        self.auto_cast_bf16 = auto_cast_bf16
        self.empty_cache_after_inference = empty_cache_after_inference
        self.vla = self.vla.to("cuda").eval()
        if inference_preset in ("bf16_trim", "fp32_trim"):
            from ..models.policy_head.flow_policy import FlowModel
            if not isinstance(getattr(self.vla, "act_head", None), FlowModel) or not getattr(self.vla, "use_attn_mask", False):
                raise ValueError("Optimized inference presets require a masked FlowModel action head")
            self.vla.act_head.enable_condition_trimming()
        if inference_preset in ("fp32", "fp32_trim"):
            torch.set_float32_matmul_precision("highest")
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        if cfg_baseline not in ("all_masked", "visual_only", "none"):
            raise ValueError(f"Unknown cfg_baseline={cfg_baseline!r}")
        self.cfg_baseline = cfg_baseline
        self.cfg_scale = cfg_scale

        self.use_ddim = use_ddim
        self.num_ddim_steps = num_ddim_steps
        self.action_chunking = action_chunking
        self.use_state = use_state
        self.has_left = has_left
        self.has_right = has_right
        self.convert_delta_to_absolute = convert_delta_to_absolute
        self.convert_rotation_to_matrix = convert_rotation_to_matrix
        self.dataset_class = dataset_class
        self._configure_dataset_params()
        self.image_size = self._resolve_image_size(image_size)
        print(f"*** image resize (W, H): {self.image_size} ***")
        # Default flow-matching sampler used by step() when caller doesn't override.
        self.sampler_type = sampler_type
        self.rescale_t = float(rescale_t)
        self.polynomial_power = polynomial_power

        self.args = args
        self.reset()
        self.load_extra_encoder_config()
        self.load_norm_config(saved_model_path, unnorm_key=unnorm_key)

        datasets_params = self.configs.get("train_dataset", {}).get("datasets_params", {})
        state_include_gripper = datasets_params.get("common", {}).get("state_include_gripper", False)
        if self.dataset_class == "AGIBotEpisodicDataset" and not state_include_gripper:
            raise ValueError(
                "AGIBotEpisodicDataset has always included gripper in state, but "
                "state_include_gripper is false. The checkpoint config is likely incorrect."
            )
        self.has_progress = self._resolve_has_progress(datasets_params, self.dataset_class)

        print(f"*** convert_delta_to_absolute: {self.convert_delta_to_absolute} ***")
        print(f"*** convert_rotation_to_matrix: {self.convert_rotation_to_matrix} ***")
        print(f"*** use_state: {self.use_state} ***")
        print(f"*** has_left: {self.has_left} ***")
        print(f"*** has_right: {self.has_right} ***")
        print(f"*** has_progress (from config): {self.has_progress} ***")

    def _configure_dataset_params(self):
        """Resolve dataset overrides into the parameters consumed by inference."""
        params = self.configs["train_dataset"]["datasets_params"]
        effective = OmegaConf.to_container(OmegaConf.merge(
            params["common"], params.get(self.dataset_class, {})), resolve=True)
        if self.dataset_class == "UnifiedV2EpisodicDataset":
            if effective["action_space"] == "private":
                raise ValueError(
                    "Unified V2 action_space='private' is a per-dataset training policy. "
                    "Select an explicit 'robot' or 'camera' space with matching normalization "
                    "statistics for inference; a mixed checkpoint has no single target space.")
            effective["state_space"] = effective["action_space"]
            effective["state_include_gripper"] = effective.get("add_state_gripper", False)
        assert effective.get("state_space", "robot") == effective["action_space"], \
            "Inference requires state_space == action_space"
        params["common"] = effective

    def _resolve_image_size(self, image_size):
        """Resolve explicit sizes or the effective training dataset's resize settings.

        Args:
            self: Service with merged dataset parameters in configs.
            image_size: None selects training settings; a (W, H) pair or list of
                pairs overrides them, including (0, 0) to disable resizing.

        Returns:
            list[tuple[int, int]] of PIL sizes, or None when resizing is disabled.
        """
        self._native_resize_short_edge = None
        if (image_size is None and self.dataset_class == "UnifiedV2EpisodicDataset"
                and getattr(self, "first_frame", {}).get("enable")):
            self._native_resize_short_edge = self.configs["train_dataset"]["datasets_params"]["common"].get("resize_short_edge")
            if self._native_resize_short_edge:
                return None
        if image_size is None:
            params = self.configs["train_dataset"]["datasets_params"]["common"]
            if not params.get("resize", False):
                return None
            image_size = tuple(params["image_size"])
            if any(size <= 0 for size in image_size):
                raise ValueError("Training resize requires positive image_size dimensions")
        return self._normalize_image_size(image_size)

    @staticmethod
    def _normalize_image_size(image_size):
        """Normalize resize sizes for PIL preprocessing.

        Args:
            image_size: None, a (W, H) pair, a one-element square-size list,
                or a list of per-view pairs; nonpositive dimensions disable resize.

        Returns:
            list[tuple[int, int]] of PIL sizes, or None when resizing is disabled.
        """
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
            extra_encoders=self.extra_encoder_configs if hasattr(self, 'extra_encoder_configs') else {},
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

    def load_extra_encoder_config(self) -> None:
        """Load extra encoder configurations from model config."""
        self.extra_encoder_configs = {}
        if "model" in self.configs and "extra_encoders" in self.configs["model"]:
            for name, cfg in self.configs["model"]["extra_encoders"].items():
                if cfg.get("enabled", False):
                    self.extra_encoder_configs[name] = cfg
            print(f"*** Loaded extra encoder configs: {list(self.extra_encoder_configs.keys())} ***")
        else:
            print("*** No extra encoder configs found or enabled ***")

    def reset(self, session_ids=None) -> None:
        self.first_frame_memory.reset(session_ids)

    def prepare_first_frame_batch(self, image_list, image_types, session_ids,
                                  intrinsics_per_view=None, extrinsics_per_view=None,
                                  view_calib_valid=None, observation_frame_ids=None):
        """Snapshot episode anchors before inference/queueing, preserving camera alignment."""
        names = ("image_list", "image_types", "intrinsics_per_view", "extrinsics_per_view", "view_calib_valid")
        values = (image_list, image_types, intrinsics_per_view, extrinsics_per_view, view_calib_valid)
        if not self.first_frame["enable"]:
            return dict(zip(names, values))
        B = len(image_list)
        if session_ids is None or len(session_ids) != B or image_types is None or len(image_types) != B:
            raise ValueError("first_frame requires one session_id and image_types list per observation")
        if observation_frame_ids is not None and len(observation_frame_ids) != B:
            raise ValueError("observation_frame_ids batch size differs from image batch")
        for name, value in zip(names[2:], values[2:]):
            if value is not None and len(value) != B:
                raise ValueError(f"{name} batch size differs from image batch")
        rows = [self.first_frame_memory.assemble(
            session_ids[i], image_list[i], image_types[i],
            intrinsics_per_view[i] if intrinsics_per_view is not None else None,
            extrinsics_per_view[i] if extrinsics_per_view is not None else None,
            view_calib_valid[i] if view_calib_valid is not None else None,
            observation_frame_id=observation_frame_ids[i] if observation_frame_ids is not None else None,
            return_offset=True,
        ) for i in range(B)]
        prepared = {name: [row[k] for row in rows] if values[k] is not None else None
                    for k, name in enumerate(names)}
        if self.first_frame["t"] == "relative":
            prepared["first_frame_offsets"] = [row[-1] for row in rows]
        return prepared

    def preprocess_text(self, task_description, verbose=False):
        """Apply the checkpoint dataset prefix and training text normalization.

        Args:
            self: Service with checkpoint configuration and selected dataset.
            task_description: list[str] of B raw task instructions.
            verbose: bool, default False; log the dataset prefix on the default path.

        Returns:
            list[str] of B instructions with a separating space after a nonempty
            prefix when needed; lowercase follows train_dataset.post_processor.
        """
        instruction_prefix = self.configs["train_dataset"]["datasets_params"][self.dataset_class].get("instruction_prefix", "")
        if verbose: print(f"Instruction prefix from config: '{instruction_prefix}', dataset class: {self.dataset_class}")
        if instruction_prefix != "" and not instruction_prefix.endswith(" "):
            instruction_prefix += " "
        assert isinstance(task_description, list)
        task_description = [instruction_prefix + td for td in task_description]
        if self.configs["train_dataset"].get("post_processor", {}).get("instruction_lower", False):
            task_description = [td.lower() for td in task_description]
        if verbose: print(f"Full instruction after adding prefix: '{task_description}'")
        return task_description

    def preprocess_image(self, batch_images, verbose=False, image_types=None):
        new_images = []

        assert isinstance(batch_images, list) and isinstance(batch_images[0], list), "batch_images should be a list of list of images (to support batch inference), but got different format. batch_images: {}".format(batch_images)
        if verbose: print(f"Number of input images: {len(batch_images[0])}")

        for batch_index, image_list in enumerate(batch_images):
            sizes = self.image_size
            if getattr(self, "first_frame", {}).get("enable") and image_types is not None:
                from ..utils.first_frame import first_frame_resize_sizes
                sizes = first_frame_resize_sizes(sizes, image_types[batch_index])
            if sizes is None:
                resize_sizes = [None] * len(image_list)
            elif len(sizes) == 1:
                resize_sizes = sizes * len(image_list)
            elif len(sizes) == len(image_list):
                resize_sizes = sizes
            else:
                raise ValueError(
                    f"image_size has {len(self.image_size)} entries but input has "
                    f"{len(image_list)} views; provide one size or one per view"
                )
            new_image_list = []
            for view_index, image in enumerate(image_list):
                if isinstance(image, Image.Image):
                    size = resize_sizes[view_index]
                    if size is None and getattr(self, "_native_resize_short_edge", None):
                        from ..utils.first_frame import resize_short_edge
                        resized_image = Image.fromarray(resize_short_edge(np.asarray(image), self._native_resize_short_edge))
                    else:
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
        """Build checkpoint-compatible state vectors and masks.

        Args:
            use_state: bool; False produces entirely masked zero states.
            states: list of B feature dictionaries; joint values have shape (D,),
                translations (3,), and rotation matrices (3, 3). Required joint
                keys follow state_space and the active arms; extra joints are dropped.
            model_rotation_rep: str target state rotation representation.
            verbose: bool, default False; print preprocessing details when True.

        Returns:
            tuple: float32 states (B, state_dim) and bool masks (B, state_dim),
                where B is the number of samples and state_dim the feature width.
        """
        B = len(states)
        # Check if the model was trained with state_include_gripper
        state_include_gripper = self.configs["train_dataset"]["datasets_params"]["common"].get("state_include_gripper", False)
        if use_state:
            assert states is not None, "State is enabled (use_state=True) but state is None"
            states_np, states_mask_np = [], []
            for state in states:
                state = filter_joint_state(
                    state, self.configs['train_dataset']['datasets_params'],
                    self.dataset_class, self.has_left, self.has_right,
                )
                assert isinstance(state, dict)
                if state_include_gripper:
                    if self.dataset_class == "LiberoEpisodicDataset":
                        state["FRANKA_GRIPPER"] = np.asarray(state["FRANKA_GRIPPER"], dtype=np.float32)
                    elif self.has_left:
                        assert "ROBOT_LEFT_GRIPPER" in state, "state_include_gripper=True but ROBOT_LEFT_GRIPPER is missing"
                    if self.has_right and self.dataset_class != "LiberoEpisodicDataset":
                        assert "ROBOT_RIGHT_GRIPPER" in state, "state_include_gripper=True but ROBOT_RIGHT_GRIPPER is missing"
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

    def preprocess_history_state(self, states, model_rotation_rep, disabled=False, verbose=False):
        """Normalize historical states while preserving batch and offset order.

        Args:
            states: B lists of N feature dictionaries; legacy singleton dictionaries
                are accepted for checkpoints with one offset.
            model_rotation_rep: Rotation representation shared with current state.
            disabled: Return fully masked zeros when history is disabled for inference.
            verbose: Log state preprocessing when True.
        Returns:
            Float states and boolean masks, both shaped (B, N, state_dim).
        """
        from ..utils.image_history import history_offsets
        params = self.configs["train_dataset"]["datasets_params"]["common"]
        count = len(history_offsets(params.get("image_history", {})))
        shape = (len(states), count, StateFeature.ALL_FEATURES[1])
        if disabled or count == 0:
            return np.zeros(shape, dtype=np.float32), np.zeros(shape, dtype=bool)
        samples = [[sample] if isinstance(sample, dict) else sample for sample in states]
        if any(len(sample) != count for sample in samples):
            raise ValueError("history_state length must match configured image_history offsets")
        values, masks = self.preprocess_state(
            True, [state for sample in samples for state in sample], model_rotation_rep,
            verbose=verbose,
        )
        return values.reshape(shape), masks.reshape(shape)

    @_empty_cache_after_step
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
        cfg_baseline: Optional[str] = None,
        inference_seeds: Optional[List[int]] = None,
        session_ids: Optional[List[str]] = None,
        observation_frame_ids: Optional[List[int]] = None,
        first_frame_offsets: Optional[List[int]] = None,
        _first_frame_prepared: bool = False,
        **kwargs,
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        """Preprocess a batch, predict actions, and decode them into the requested robot representation.

        RoboTwin robot_space_rotate_z_90 transforms input poses and camera geometry
        into the training frame. Absolute decoding returns simulator-world poses;
        disabling absolute decoding retains predictions in the training frame.

        Args:
            self: CogACTService instance.
            image_list: list of B per-sample PIL image lists, with views ordered consistently with image_types and
                camera metadata.
            task_description: list[str] | None of B task instructions, default None; callers supply descriptions
                required by text preprocessing.
            cfg_scale: float | None per-call CFG strength, default None to use the service default.
            cfg_baseline: Optional CFG baseline name; None uses the service default.
            inference_seeds: list[int] of B seeds in [0, 2**63); None uses the
                global RNG. Explicit seeds make initial noise independent of batching.
            num_ddim_steps: int | None per-call integration steps, default None to use the service default.
            state: list[dict] | None of B robot-state mappings, default None. Required when configured state
                features or delta-to-absolute decoding need current poses/joints.
            rescale_t: float | None schedule rescaling, default None to use the service default; non-unit values
                require "rescale".
            sampler_type: str | None schedule name, default None to use the service default. Supports uniform,
                rescale, polynomial and two_stage.
            polynomial_power: positive float | None polynomial exponent, default None to use the service default.
            verbose: bool, default True, enabling preprocessing, action and timing logs.
            return_dict: bool, default False. True wraps each decoded action with action_type_info; the outer
                container remains a B-item list.
            image_types: list[list[FeatureType]] | None per-view tags, default None; required when camera-reference
                transforms or model settings depend on view identity.
            observation_frame_ids: Native frame indices for each request; required for relative first-frame memory.
            first_frame_offsets: Internal offsets snapshotted before queueing when _first_frame_prepared is True.
            kwargs: Camera lists intrinsics_per_view (B,V,3,3), extrinsics_per_view (B,V,3,4 or 4,4 world-to-
                camera), view_calib_valid (B,V); plus inputs such as history_action used by configured extra
                encoders. Views must align with image_types.

        Returns:
            B-item list of decoded action dicts (values are Python lists); with return_dict=True, each item is
            {"action": decoded_action, "action_type_info": metadata}.
            camera+joint predicts both outputs; absolute decoding converts pose
            and joint components independently using the observed state.
        """
        if cfg_baseline is None:
            cfg_baseline = self.cfg_baseline
        if cfg_baseline not in ("all_masked", "visual_only", "none"):
            raise ValueError(f"Unknown cfg_baseline={cfg_baseline!r}")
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

        if getattr(self, "first_frame", {}).get("enable") and not _first_frame_prepared:
            prepared = self.prepare_first_frame_batch(
                image_list, image_types, session_ids,
                kwargs.get("intrinsics_per_view"), kwargs.get("extrinsics_per_view"), kwargs.get("view_calib_valid"),
                observation_frame_ids=observation_frame_ids)
            image_list, image_types = prepared.pop("image_list"), prepared.pop("image_types")
            first_frame_offsets = prepared.pop("first_frame_offsets", None)
            kwargs.update(prepared)
        start_time = time.time()

        # Per-view camera stacks. Each is a list (len=B) of list-of-views.
        # ``intrinsics_per_view[b][i]`` is the normalized intrinsic for view i;
        # ``extrinsics_per_view[b][i]`` is world2cam for view i. Head/gripper
        # views are located by matching image_types against IMAGE_HEAD /
        # IMAGE_RIGHT — see ``construct_extra_params``.
        intrinsics_per_view = kwargs.pop("intrinsics_per_view", None)
        extrinsics_per_view = kwargs.pop("extrinsics_per_view", None)
        view_calib_valid = kwargs.pop("view_calib_valid", None)

        task_description = self.preprocess_text(task_description, verbose=verbose)
        image_list = self.preprocess_image(image_list, verbose=verbose, image_types=image_types)
        B = len(task_description)
        self._validate_camera_inputs(
            B, image_types, intrinsics_per_view, extrinsics_per_view,
            view_calib_valid,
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
        joint_dof = 7
        if any("joint" in space for space in action_spaces):
            joint_dof = int(self.configs["train_dataset"]["datasets_params"][self.dataset_class]["joint_dof"])
        action_mask, action_dim_names = self.vla.get_mask_from_action_space(action_space, B, rotation_rep=model_rotation_rep, has_left=self.has_left, has_right=self.has_right, include_progress=self.has_progress, action_feature_cls=ActionFeature, joint_dof=joint_dof)
        action_mask_np = action_mask.cpu().numpy()
        # Cotrain checkpoints train the leading `vla_prepend_rows` rows as zeros
        # under an all-False mask. action_mask_np stays 2-D — it is the feature
        # mask for the already-sliced robot rows.
        vla_prepend_rows = int(self.configs.get("vla_prepend_rows", 0))
        if vla_prepend_rows > 0:
            T = self.vla.future_action_window_size + 1
            action_mask = action_mask[:, None, :].expand(-1, T, -1).clone()
            action_mask[:, :vla_prepend_rows, :] = False
        if verbose: print("action dim names:", action_dim_names)

        raw_state = copy.deepcopy(state)

        # T_ref: rigid transform world -> reference frame in which the model
        # was trained to reason about state / action / extrinsics.
        # Rotated RoboTwin robot space uses world -> robot Rz(-90 degrees).
        # None means the reference frame is the simulator world frame.
        # For state_space=="camera" it is the head-camera world2cam (per batch).
        robot_reference = robotwin_world_to_reference(
            self.configs["train_dataset"]["datasets_params"], self.dataset_class)
        T_ref_list = [robot_reference] * B if robot_reference is not None else None
        if T_ref_list is None and state_space.split("+")[0] == "camera":
            assert image_types is not None, "state_space is 'camera' but image_types not provided"
            assert extrinsics_per_view is not None, \
                "state_space is 'camera' but extrinsics_per_view not provided"
            T_ref_list = []
            for b in range(B):
                idx = find_view_index(
                    image_types[b] if image_types is not None else None,
                    "IMAGE_HEAD", default=None)
                T_ref_list.append(np.asarray(extrinsics_per_view[b][idx], dtype=np.float32))

        # Libero get_frame builds ordinary state directly from world-space poses.
        # Its separate ee_in_head_camera feature carries camera-space state.
        if T_ref_list is None or self.dataset_class == "LiberoEpisodicDataset":
            state_in_ref = state
        else:
            state_in_ref = [transform_pose_dict(state[i], T_ref_list[i]) for i in range(B)]
        current_state, current_state_mask = self.preprocess_state(self.use_state, state_in_ref, state_rotation_type, verbose=verbose)

        # Historical state shares the current-state representation and normalizer.
        if "history_state" in self.extra_encoder_configs:
            historical_state, historical_mask = self.preprocess_history_state(
                kwargs["history_state"], state_rotation_type, disabled=kwargs.get("disable_history", False), verbose=verbose,
            )
            kwargs["history_state"] = historical_state
            kwargs["history_state_mask"] = historical_mask

        # Construct extra params based on enabled extra encoders
        extra_kwargs = {}
        if len(self.extra_encoder_configs) > 0:
            extra_kwargs = construct_extra_params(
                self.configs, self.dataset_class, self.extra_encoder_configs,
                self.norm_manager,
                intrinsics_per_view, extrinsics_per_view, image_types,
                raw_state, image_list, T_ref_list=T_ref_list, verbose=verbose,
                **kwargs
            )

        # PRoPE/RayPE inputs: normalized intrinsics and camera-to-reference poses.
        # Read positional-encoding options from the model configuration.
        pe_type = self.vla.configs.get("act_head", {}).get("position_embedding", {}).get("pe_type", None)
        if pe_type == "prope" or (pe_type is not None and "raype" in pe_type):
            extra_kwargs.update(self._build_prope_extra_kwargs(
                B, intrinsics_per_view, extrinsics_per_view, T_ref_list=T_ref_list))
        if pe_type is not None and "raype" in pe_type and view_calib_valid is not None:
            extra_kwargs["view_calib_valid"] = torch.as_tensor(
                view_calib_valid, dtype=torch.bool,
            )

        if getattr(self, "first_frame", {}).get("enable") and self.first_frame["t"] == "relative":
            if (first_frame_offsets is None or len(first_frame_offsets) != B
                    or any(type(v) is not int or v > 0 for v in first_frame_offsets)):
                raise ValueError("relative first-frame inference requires nonpositive integer offsets")
            extra_kwargs["first_frame_offset"] = torch.tensor(first_frame_offsets, dtype=torch.long)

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
            with torch.autocast(
                "cuda", enabled=self.auto_cast_bf16, dtype=torch.bfloat16,
                cache_enabled=False,
            ):
                prediction_dic = self.vla.predict_action_batch(
                    image=image_list,
                    instruction=task_description,
                    current_state=current_state,
                    current_state_mask=current_state_mask,
                    cfg_scale=cfg_scale,
                    cfg_baseline=cfg_baseline,
                    use_ddim=self.use_ddim,
                    num_ddim_steps=num_ddim_steps,
                    is_hand=False,
                    action_mask_torch=action_mask,
                    rescale_t=rescale_t,
                    sampler_type=sampler_type,
                    polynomial_power=polynomial_power,
                    return_dict=True,
                    image_types=image_types,
                    **({"inference_seeds": inference_seeds} if inference_seeds is not None else {}),
                    **extra_kwargs  # Pass extra params (fov, head_camera_in_world, ee_in_head_camera, etc.)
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

        # vla_prepend_rows: cotrain checkpoints prepend K auxiliary supervision
        # rows (bbox_2d/3d) before the robot action chunk. Slice them off so
        # feature_numpy_to_dict sees only the robot rows.
        vla_prepend_rows = int(self.configs.get("vla_prepend_rows", 0))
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
        camera_to_robot_converted = False
        for i in range(B):
            single_action_dic = {k: v[i] for k, v in action_dic.items()}

            if self.convert_delta_to_absolute:
                if "joint" in action_spaces:
                    joint_action_type = self.configs["train_dataset"]["datasets_params"]["common"].get(
                        "joint_action_from_state_type", "abs")
                    for side in ("LEFT", "RIGHT"):
                        joint_key = f"ROBOT_{side}_JOINTS_6DOF" if joint_dof == 6 else f"ROBOT_{side}_JOINTS"
                        if joint_action_type != "abs" and joint_key in single_action_dic:
                            current_joints = np.array(raw_state[i][joint_key], dtype=np.float32)
                            delta_joints = np.array(single_action_dic[joint_key])
                            single_action_dic[joint_key] = joint_action_to_state(
                                current_joints, delta_joints, joint_action_type
                            )
                if primary_action_space != "joint":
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
                        camera_to_robot_converted = robot_reference is None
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
                "camera_to_robot_converted": camera_to_robot_converted,
                "needs_step_by_step": needs_step_by_step,
            }
            return [
                {"action": action_dic, "action_type_info": action_type_info}
                for action_dic in action_dic_list
            ]
        else:
            return action_dic_list

    @staticmethod
    def _validate_camera_inputs(
        B, image_types, intrinsics_per_view, extrinsics_per_view,
        view_calib_valid=None,
    ):
        """Validate batch and view dimensions for the per-view camera protocol."""
        camera_values = (intrinsics_per_view, extrinsics_per_view, view_calib_valid)
        if any(value is not None for value in camera_values):
            assert image_types is not None, \
                "image_types is required when per-view camera inputs are provided"
        if view_calib_valid is not None:
            assert intrinsics_per_view is not None and extrinsics_per_view is not None, (
                "view_calib_valid requires intrinsics_per_view and extrinsics_per_view"
            )
        for name, value in (
            ("image_types", image_types),
            ("intrinsics_per_view", intrinsics_per_view),
            ("extrinsics_per_view", extrinsics_per_view),
            ("view_calib_valid", view_calib_valid),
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
            if view_calib_valid is not None:
                assert len(view_calib_valid[b]) == n_views, (
                    f"batch {b}: {len(view_calib_valid[b])} view_calib_valid values "
                    f"for {n_views} image types"
                )
                assert all(isinstance(valid, (bool, np.bool_)) for valid in view_calib_valid[b]), (
                    f"batch {b}: view_calib_valid values must be bool"
                )

    @staticmethod
    def _as_4x4(transform):
        transform = np.asarray(transform, dtype=np.float32)
        if transform.shape == (4, 4):
            return transform
        output = np.eye(4, dtype=np.float32)
        output[:3, :4] = transform
        return output

    def _build_prope_extra_kwargs(self, B, intrinsics_per_view, extrinsics_per_view,
                                  T_ref_list=None):
        """Build camera-to-reference poses for PRoPE/RayPE.

        Camera geometry uses the same reference as model state and actions.

        Args:
            self: Service providing model device and inference dtype.
            B: int batch size.
            intrinsics_per_view: Normalized intrinsics (B, V, 3, 3).
            extrinsics_per_view: World-to-camera transforms (B, V, 3, 4 or 4, 4).
            T_ref_list: World-to-state/action-reference transforms (B, 3, 4 or
                4, 4); None means state, actions and camera geometry use world.

        Returns:
            dict of tensors on the model device: intrinsic_normalized
            (B, V, 3, 3) and cam2world (B, V, 4, 4), where cam2world maps
            each camera into the shared state/action reference frame.
        """
        if T_ref_list is not None:
            assert len(T_ref_list) == B, "Reference transform batch size mismatch"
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
                cam2world_i = np.linalg.inv(world2cam_i).astype(np.float32)
                c2w_batch[b, i] = (cam2world_i if T_ref_list is None else
                                   self._as_4x4(T_ref_list[b]) @ cam2world_i)
        dtype = torch.float32
        device = next(self.vla.parameters()).device
        return {
            "intrinsic_normalized": torch.tensor(kn_batch, dtype=dtype, device=device),
            "cam2world": torch.tensor(c2w_batch, dtype=dtype, device=device),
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
