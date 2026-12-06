"""CogACT inference with inference presets and RoboDojo episode-start observations."""

import os
from typing import Optional

import numpy as np
from omegaconf import OmegaConf
from PIL import Image
import torch

from cogact.inference.model_inference_batch import CogACTService as BaseCogACTService
from cogact.models.vla.inference import CogACT2
from cogact.models.vla_builder import load_vla_checkpoint

from . import resolve_inference_preset


def _resize_short_edge(image, short_edge):
    """Scale the short edge to the requested size and round the long edge to a multiple of 32."""
    import cv2

    width, height = image.size
    scale = short_edge / min(width, height)
    if width >= height:
        size = (max(32, round(width * scale / 32) * 32), short_edge)
    else:
        size = (short_edge, max(32, round(height * scale / 32) * 32))
    pixels = np.asarray(image)
    if size != image.size:
        interpolation = cv2.INTER_AREA if size[1] < height else cv2.INTER_LINEAR
        pixels = cv2.resize(pixels, size, interpolation=interpolation)
    return Image.fromarray(pixels)


def load(model_load_path, use_ema: bool = False, strict: bool = False,
         attn_backend: Optional[str] = None):
    """Load the inference VLA with CogACT's checkpoint loader and return its resolved config."""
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

    if configs["vla_name"] != "CogACT2":
        raise ValueError(f"Unsupported VLA model {configs['vla_name']!r}. Expected CogACT2")
    model = CogACT2(model_config).train()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Trainable Model Parameters: {trainable / 1e6:.2f}M/{total / 1e6:.2f}M")
    weights_name = "weights_ema.pt" if use_ema else "weights.pt"
    weights_path = os.path.join(model_load_path, weights_name)
    if use_ema and not os.path.exists(weights_path):
        raise FileNotFoundError(f"EMA weights not found at {weights_path}")
    print(f"*** Loading weights from {weights_path} ***")
    model = load_vla_checkpoint(model, weights_path, strict=strict)
    return model, configs


class CogACTService(BaseCogACTService):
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
        backend: str = "default",
        duort_mode: str = "sync",
        duort_max_seq_len: Optional[int] = None,
    ) -> None:
        """Configure the shared CogACTService options and the inference preset.

        See cogact.inference.model_inference_batch.CogACTService for the shared
        options. This constructor defaults dataset_class to BridgeEpisodicDataset.
        The "none" preset uses the supplied precision and backend. "bf16_trim",
        "fp32" and "fp32_trim" use FP32 weights and SDPA. The "fp32" presets
        disable autocast and TF32, and the "_trim" presets remove the common
        masked suffix before sampling. The fp32 and trim_condition_padding
        switches can also select those settings independently.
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
        if backend not in ("default", "duort"):
            raise ValueError(f"Unknown backend={backend!r}; expected 'default' or 'duort'")
        if duort_mode not in ("sync", "async"):
            raise ValueError(f"Unknown duort_mode={duort_mode!r}; expected 'sync' or 'async'")
        if duort_max_seq_len is not None and (type(duort_max_seq_len) is not int or duort_max_seq_len <= 0):
            raise ValueError("duort_max_seq_len must be a positive integer or None")
        if backend == "duort":
            if not auto_cast_bf16 and not use_bf16:
                raise ValueError(
                    "DuoRT backend uses bfloat16 TemporalChannel buffers and cannot be combined with --fp32 or fp32 presets"
                )
            if attn_backend not in (None, "sdpa"):
                raise ValueError(
                    f"DuoRT CUDA-Graph backend requires SDPA attention, got attn_backend={attn_backend!r}"
                )
            attn_backend = "sdpa"
        self.backend = backend
        self.duort_mode = duort_mode
        self.duort_max_seq_len = duort_max_seq_len
        self._duort_runner = None
        self._orig_predict_action_batch = None
        self.inference_preset = inference_preset
        self.saved_model_path = saved_model_path
        self.unnorm_key = unnorm_key

        print(f"*** unnorm_key: {unnorm_key} ***")

        # Load ActionFeature/StateFeature layout BEFORE building the model
        self.load_action_feature_config(saved_model_path)

        self.vla, self.configs = load(
            saved_model_path, use_ema=use_ema, strict=strict, attn_backend=attn_backend,
        )

        self.first_frame = self.vla.first_frame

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
            from cogact.models.policy_head.inference import FlowModel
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
        if self.backend == "duort":
            from .duort_backend import DuoRTCogACTRunner

            self._duort_runner = DuoRTCogACTRunner(
                self.vla,
                auto_cast_bf16=self.auto_cast_bf16,
                use_bf16=self.use_bf16,
                mode=self.duort_mode,
                max_seq_len=self.duort_max_seq_len,
            )
            self._orig_predict_action_batch = self.vla.predict_action_batch
            self.vla.predict_action_batch = self._duort_runner.predict_action_batch

    def reset(self) -> None:
        super().reset()
        if self._duort_runner is not None:
            self._duort_runner.reset()

    def close(self) -> None:
        if self._duort_runner is not None:
            if self._orig_predict_action_batch is not None:
                self.vla.predict_action_batch = self._orig_predict_action_batch
                self._orig_predict_action_batch = None
            self._duort_runner.close()
            self._duort_runner = None

    def _configure_dataset_params(self):
        """Resolve dataset overrides into the parameters consumed by inference."""
        if self.dataset_class != "UnifiedV2EpisodicDataset":
            return super()._configure_dataset_params()
        params = self.configs["train_dataset"]["datasets_params"]
        effective = OmegaConf.to_container(OmegaConf.merge(
            params["common"], params.get(self.dataset_class, {})), resolve=True)
        if effective["action_space"] == "private":
            raise ValueError("Unified V2 inference needs an explicit robot or camera action space")
        effective["state_space"] = effective["action_space"]
        effective["state_include_gripper"] = effective.get("add_state_gripper", False)
        params["common"] = effective

    def _resolve_image_size(self, image_size):
        self._native_resize_short_edge = None
        if image_size is None and self.dataset_class == "UnifiedV2EpisodicDataset" and self.first_frame["enable"]:
            common = self.configs["train_dataset"]["datasets_params"]["common"]
            self._native_resize_short_edge = common.get("resize_short_edge")
            if self._native_resize_short_edge:
                return None
        return super()._resolve_image_size(image_size)

    def preprocess_image(self, batch_images, verbose=False, image_types=None):
        images = super().preprocess_image(batch_images, verbose=verbose, image_types=image_types)
        if self._native_resize_short_edge:
            return [[_resize_short_edge(image, self._native_resize_short_edge)
                     for image in row] for row in images]
        return images
