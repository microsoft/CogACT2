# Source: cogact/models/vl_encoder/qwen35vl.py

"""VL encoder for the Qwen3.5 family (and, by the same code path, Qwen3-VL).

One ``Qwen35VLEncoder`` class serves both ``qwen3_5`` and ``qwen3_vl`` models.
It selects the vision projector attribute and LoRA target modules from
``config.model_type`` at construction time.

The text-side processor is reused from ``qwen3vl.py`` (``Qwen3VLProcessor``):
HF's ``AutoProcessor`` returns that processor class for Qwen3.5 too, and the
visual placeholder tokens (``<|image_pad|>`` etc.) are identical.

Requires transformers >= 5.12: the forward path uses the ``get_rope_index``
signature with ``mm_token_type_ids`` and the post-/pre-norm hidden-state
handling introduced there. The constructor asserts this so an older
transformers fails fast with a clear message instead of an obscure
``get_rope_index`` shape error.
"""

import torch
from packaging.version import parse as _parse_version
import transformers

from .base_vl_encoder import BaseVLEncoder, VLMOutput
from .feature_types import FeatureType
# Reuse the Qwen3-VL processor verbatim: same chat template call + visual
# placeholder token strings.
from .qwen3vl import Qwen3VLProcessor
from .qwen_system_prompt import strip_qwen_system_tokens
from ...utils.tensor_utils import concat_features
from typing import Optional, List
from PIL import Image
from peft import LoraConfig, get_peft_model

_MIN_TRANSFORMERS = "5.12"


def expand_image_temporal_patches(pixels, temporal_size, patch_size, channels=3):
    """Restore the original [channel, time, patch_y, patch_x] flattened layout.

    CPU image preprocessing may omit identical temporal copies. Expansion runs
    on the tensor's current device, normally after transferring compact patches
    to CUDA. Full-width inputs remain valid, including external inference inputs.
    """
    compact_width = channels * patch_size * patch_size
    full_width = compact_width * temporal_size
    if pixels.shape[-1] == full_width:
        return pixels
    if pixels.ndim != 2 or pixels.shape[-1] != compact_width:
        raise ValueError(f'Unexpected image patch shape {tuple(pixels.shape)}; '
                         f'expected width {compact_width} or {full_width}')
    return (pixels.reshape(-1, channels, 1, patch_size, patch_size)
            .expand(-1, -1, temporal_size, -1, -1).reshape(-1, full_width))


def _resolve_model_spec(model_type: str) -> dict:
    """Map a HF ``config.model_type`` to the model-specific knobs this encoder
    needs. One class serves both Qwen3-VL and Qwen3.5; only these differ.

    The load class is resolved by HF's ``AutoModelForImageTextToText`` from the
    same ``model_type``, so it is not listed here.
    """
    if model_type == "qwen3_vl":
        return {
            "projector_attr": "patch_merger",
            "vision_lora_targets": ['qkv', 'proj', 'linear_fc1', 'linear_fc2'],
            "language_lora_targets": [
                'q_proj', 'k_proj', 'v_proj', 'o_proj',
                'gate_proj', 'up_proj', 'down_proj',
            ],
        }
    if model_type == "qwen3_5":
        return {
            "projector_attr": "merger",
            "vision_lora_targets": ['qkv', 'proj', 'linear_fc1', 'linear_fc2'],
            "language_lora_targets": [
                'q_proj', 'k_proj', 'v_proj', 'o_proj',
                'in_proj_qkv', 'in_proj_z', 'in_proj_b', 'in_proj_a', 'out_proj',
                'gate_proj', 'up_proj', 'down_proj',
            ],
        }
    raise ValueError(
        f"Qwen35VLEncoder: unsupported model_type '{model_type}'. "
        "Expected 'qwen3_vl' or 'qwen3_5'."
    )


class Qwen35VLEncoder(BaseVLEncoder):
    """VL encoder for the Qwen3.5 and Qwen3-VL families."""

    def __init__(
        self,
        model_name_or_path: str,
        configs,
        **kwargs,
    ):
        """Build the encoder and optionally compile its vision/text block forwards.

        Args:
            model_name_or_path: HF model identifier or local pretrained directory.
            configs: Model configuration mapping; rope_on_cpu defaults to True.
            **kwargs: Encoder options forwarded to BaseVLEncoder, including
                use_system_prompt (bool, defaults to False).

        Returns:
            None.
        """
        assert _parse_version(transformers.__version__) >= _parse_version(_MIN_TRANSFORMERS), (
            f"Qwen35VLEncoder requires transformers >= {_MIN_TRANSFORMERS}, "
            f"but found {transformers.__version__}. The forward path relies on the "
            f"get_rope_index(mm_token_type_ids=...) signature and the final-norm "
            f"hidden-state handling introduced in transformers 5.12."
        )
        self.use_lora = False
        if "lora" in configs and configs["lora"].get("enabled", False):
            self.use_lora = True
        # When True, hidden_states[-1] carries the last layer output BEFORE the
        # final RMSNorm (matches the action-head feature trained on older
        # transformers). When False, use the post-norm output that current
        # transformers returns directly.
        self.use_prenorm_feature = configs.get("use_prenorm_feature", True)
        self.rope_on_cpu = configs.get("rope_on_cpu", True)
        self.pack_vlm_tokens = configs.get("pack_vlm_tokens", False)
        from transformers import AutoConfig
        model_type = AutoConfig.from_pretrained(model_name_or_path).model_type
        self.model_type = model_type
        self._spec = _resolve_model_spec(model_type)
        super().__init__(
            model_name_or_path=model_name_or_path,
            configs=configs,
            **kwargs,
        )
        feature_layers = configs.get("vlm_feature_layer", -1)
        feature_layers = [feature_layers] if isinstance(feature_layers, int) else feature_layers
        depth = max(feature_layers)
        self.feature_exit_depth = (
            depth if min(feature_layers) >= 0 and 0 < depth < len(self.language_model.layers) else None
        )
        if self.feature_exit_depth is not None:
            self.language_model.layers = self.language_model.layers[:depth]
            self.language_model.config.num_hidden_layers = depth
            if self.model_type == "qwen3_5":
                self.language_model.config.layer_types = self.language_model.config.layer_types[:depth]
        self.print_flag = True
        if configs.get("compile_vlm", False):
            self._compile_blocks()
        if self.pack_vlm_tokens:
            from transformers.models.qwen3_5.modeling_qwen3_5 import is_fast_path_available
            backend = self.language_model.config._attn_implementation
            if (self.model_type != "qwen3_5" or not is_fast_path_available
                    or not isinstance(backend, str) or not backend.startswith("flash_attention_")
                    or configs.get("compile_vlm", False) or configs.get("log_layer_std", False)):
                raise ValueError("pack_vlm_tokens requires Qwen3.5 fast kernels, FlashAttention, "
                                 "compile_vlm=False and log_layer_std=False")

    def _compile_blocks(self):
        """Lazily compile block forwards while preserving module/state-dict structure.

        Args:
            None.

        Returns:
            None. Replaces each retained text/vision block's bound forward with
            a dynamic-shape compiled callable; graph breaks remain permitted.
        """
        for block in (*self.language_model.layers, *self.vision_tower.blocks):
            block.forward = torch.compile(block.forward, dynamic=True, mode="default")

    @property
    def model(self):
        return self.backbone

    @property
    def language_model(self):
        return self.model.model.language_model

    @property
    def vision_tower(self):
        return self.model.model.visual

    @property
    def word_embedding(self):
        return self.language_model.embed_tokens

    @property
    def hidden_size(self):
        return self.model.config.text_config.hidden_size

    @property
    def pad_id(self):
        pad = getattr(self.model.config, "pad_token_id", None)
        return pad if pad is not None else 151643

    def batch_tokenize_text_image(self, langs: List[str], imgs: List[List[Image.Image]],
                                  img_types_list=None):
        return self.processor.batch_tokenize_text_and_images(
            langs, imgs, image_types_list=img_types_list
        )

    def _init_backbone(self):
        """Load the backbone and processor using the configured attention backend.

        Args:
            self: Encoder instance; configs.attn_backend defaults to "auto".

        Returns:
            tuple: Hugging Face model and the encoder's wrapped processor.
        """
        model_path = self.model_name_or_path

        device = "cpu"
        print(f"Loading VLM model: {model_path} with device {device}")

        from transformers import AutoProcessor, AutoModelForImageTextToText

        from ..utils.attn_backend import (
            hf_attn_implementation,
            resolve_attn_backend,
        )

        backend = self.configs.get("attn_backend", "auto")
        attn_implementation = hf_attn_implementation(backend)
        resolved = resolve_attn_backend(backend)
        print(f"[Qwen35VLEncoder/{self.model_type}] attn_backend={backend} -> {resolved} -> HF {attn_implementation}")

        processor = AutoProcessor.from_pretrained(model_path)
        # AutoModelForImageTextToText dispatches to the right load class
        # (Qwen3VLForConditionalGeneration / Qwen3_5ForConditionalGeneration)
        # from config.model_type.
        # Keep source weights intact; autocast/FSDP controls compute precision.
        model = AutoModelForImageTextToText.from_pretrained(
            model_path,
            device_map=device,
            torch_dtype=torch.float32,
            attn_implementation=attn_implementation,
        )

        if self.use_lora:
            model = self._apply_lora(model)

        wrapped_processor = Qwen3VLProcessor(
            processor, use_system_prompt=self.kwargs.get("use_system_prompt", False), first_frame=self.configs.get("first_frame"),
            compact_image_patches=self.kwargs.get("compact_image_patches", False))
        return model, wrapped_processor

    def _apply_lora(self, model):
        lora_config = self.configs["lora"]

        lora_r = lora_config["r"]
        lora_alpha = lora_config["alpha"]
        lora_dropout = lora_config["dropout"]

        module_strategy = lora_config["module_strategy"]
        vision_strategy = module_strategy["vision"]
        language_strategy = module_strategy["language"]
        vl_projector_strategy = module_strategy.get("vl_projector", "freeze")
        word_embedding_strategy = module_strategy.get("word_embedding", "freeze")

        vision_target_modules = self._spec["vision_lora_targets"]
        language_target_modules = self._spec["language_lora_targets"]

        modules_to_save = []
        if word_embedding_strategy == "train":
            modules_to_save.append("embed_tokens")

        vision_peft_config = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=vision_target_modules,
            modules_to_save=modules_to_save if modules_to_save else None,
            bias="none",
        )
        language_peft_config = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=language_target_modules,
            modules_to_save=modules_to_save if modules_to_save else None,
            bias="none",
        )

        if vision_strategy == "lora":
            print(f"[LORA] Applying LoRA to {self.model_type} vision tower...")
            model.model.visual = get_peft_model(model.model.visual, vision_peft_config)

        if language_strategy == "lora":
            print(f"[LORA] Applying LoRA to {self.model_type} language model...")
            model.model.language_model = get_peft_model(model.model.language_model, language_peft_config)

        # The VL projector lives on the vision tower; its attribute name differs
        # by model (Qwen3-VL: patch_merger, Qwen3.5: merger).
        projector_attr = self._spec["projector_attr"]
        projector = getattr(model.model.visual, projector_attr, None)
        if projector is not None:
            vl_connector_require_grad = True if vl_projector_strategy == "train" else False
            print(f"[LORA] Setting VL projector ({projector_attr}) requires_grad = {vl_connector_require_grad}")
            for param in projector.parameters():
                param.requires_grad = vl_connector_require_grad

        return model

    def _forward_model_features(self, model_kwargs):
        if self.pack_vlm_tokens and model_kwargs["inputs_embeds"].is_cuda:
            from .packed_features import forward_packed_features, image_language_inputs
            return forward_packed_features(
                lambda kw: self._forward_model_features_dense(kw, self.language_model),
                image_language_inputs(self.model.model, model_kwargs),
            )
        return self._forward_model_features_dense(model_kwargs)

    def _forward_model_features_dense(self, model_kwargs, model=None):
        """Run the VL backbone without computing LM-head logits.

        Args:
            model_kwargs: Dict of HF backbone forward keywords, with
                output_hidden_states=True and use_cache=False.
            model: Native language model for prepared embeddings; defaults to
                the multimodal backbone.

        Returns:
            HF backbone ModelOutput containing hidden_states, a tuple of tensors
            shaped (batch, sequence, hidden_size), without logits. Intermediate
            features stay pre-norm; full-depth output follows use_prenorm_feature.
        """
        model = self.model.model if model is None else model
        depth = self.feature_exit_depth
        if depth is None and not self.use_prenorm_feature:
            return model(**model_kwargs)
        layers = self.language_model.layers
        captured = {}

        def capture_feature(module, inputs, output):
            """Capture the raw feature before HF replaces its last hidden-state entry.

            Args:
                module: Decoder layer or final normalization module running the hook.
                inputs: Tuple of module inputs; inputs[0] has shape (B, S, H).
                output: Module output tensor of shape (B, S, H).

            Returns:
                None; stores the selected tensor in captured.
            """
            captured["value"] = output if depth is not None else inputs[0]

        target = layers[depth - 1] if depth is not None else self.language_model.norm
        handle = target.register_forward_hook(capture_feature)
        try:
            outputs = model(**model_kwargs)
        finally:
            handle.remove()
        outputs.hidden_states = outputs.hidden_states[:-1] + (captured["value"],)
        return outputs

    def _get_rope_index(
        self, input_ids, mm_token_type_ids, image_grid_thw=None,
        video_grid_thw=None, attention_mask=None,
    ):
        args = (input_ids, mm_token_type_ids, image_grid_thw, video_grid_thw, attention_mask)
        if self.rope_on_cpu:
            # Integer positions need no GPU compute; avoid per-token/grid synchronization.
            args = tuple(x.cpu() if x is not None else None for x in args)
        positions, deltas = self.model.model.get_rope_index(*args)
        return positions.to(input_ids.device), deltas.to(input_ids.device)

    def _forward_vlm(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        cognition_embeds: Optional[torch.Tensor] = None,
        image_grid_thw: torch.Tensor = None,
        type_ids: Optional[torch.LongTensor] = None,
        state_embeds: Optional[torch.Tensor] = None,
        patch_ij: Optional[torch.LongTensor] = None,
        patch_hw: Optional[torch.LongTensor] = None,
        n_system_tokens: Optional[torch.LongTensor] = None,
        **kwargs,
    ) -> VLMOutput:
        if self.kwargs.get("compact_image_patches", False):
            vision = self.model.config.vision_config
            pixel_values = expand_image_temporal_patches(
                pixel_values, vision.temporal_patch_size, vision.patch_size,
                getattr(vision, "in_channels", 3))
        attention_mask = attention_mask.to(torch.bool)
        B = input_ids.shape[0]
        if image_grid_thw is None:
            image_grid_thw = torch.tensor([[1, 16, 16]]).repeat(B, 1).to(pixel_values.device)

        inputs_embeds = self.model.get_input_embeddings()(input_ids)

        if type_ids is None:
            type_ids = torch.full_like(input_ids, FeatureType.OTHER)
        else:
            assert type_ids.shape == input_ids.shape
            type_ids = type_ids.to(input_ids.device)

        if patch_ij is not None:
            patch_ij = patch_ij.to(input_ids.device)
            patch_hw = patch_hw.to(input_ids.device)

        if state_embeds is not None:
            st = state_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
            if st.ndim == 2:
                st = st.unsqueeze(1)
            N_st = st.shape[1]
            st_ids = input_ids.new_full((B, N_st), self.pad_id)
            st_types = type_ids.new_full((B, N_st), int(FeatureType.OTHER))
            inputs_embeds, new_mask = concat_features(
                [(inputs_embeds, attention_mask), (st, 1)], move_to_left=True, dim=3,
            )
            input_ids, _ = concat_features(
                [(input_ids, attention_mask), (st_ids, 1)], move_to_left=True, dim=2,
            )
            type_ids, _ = concat_features(
                [(type_ids, attention_mask), (st_types, 1)], move_to_left=True, dim=2,
            )
            if patch_ij is not None:
                st_pij = patch_ij.new_full((B, N_st, 2), -1)
                st_phw = patch_hw.new_full((B, N_st, 2), 1)
                patch_ij, _ = concat_features(
                    [(patch_ij, attention_mask), (st_pij, 1)], move_to_left=True, dim=3,
                    pad_value=-1,
                )
                patch_hw, _ = concat_features(
                    [(patch_hw, attention_mask), (st_phw, 1)], move_to_left=True, dim=3,
                    pad_value=1,
                )
            attention_mask = new_mask

        if cognition_embeds is not None:
            cog = cognition_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
            B, N_cog = cog.shape[:2]
            cog_ids = input_ids.new_full((B, N_cog), self.pad_id)
            cog_types = type_ids.new_full((B, N_cog), int(FeatureType.OTHER))
            inputs_embeds, new_mask = concat_features(
                [(inputs_embeds, attention_mask), (cog, 1)], move_to_left=True, dim=3,
            )
            input_ids, _ = concat_features(
                [(input_ids, attention_mask), (cog_ids, 1)], move_to_left=True, dim=2,
            )
            type_ids, _ = concat_features(
                [(type_ids, attention_mask), (cog_types, 1)], move_to_left=True, dim=2,
            )
            if patch_ij is not None:
                cog_pij = patch_ij.new_full((B, N_cog, 2), -1)
                cog_phw = patch_hw.new_full((B, N_cog, 2), 1)
                patch_ij, _ = concat_features(
                    [(patch_ij, attention_mask), (cog_pij, 1)], move_to_left=True, dim=3,
                    pad_value=-1,
                )
                patch_hw, _ = concat_features(
                    [(patch_hw, attention_mask), (cog_phw, 1)], move_to_left=True, dim=3,
                    pad_value=1,
                )
            attention_mask = new_mask

        # mm_token_type_ids marks each token's modality for M-RoPE: text/other=0,
        # image=1 (video=2, unused here). Built from the image_pad token positions
        # in the assembled input_ids; cognition placeholders stay 0 (text).
        mm_token_type_ids = (input_ids == self.processor.image_token_id).int()
        position_ids, _ = self._get_rope_index(
            input_ids,
            mm_token_type_ids,
            image_grid_thw,
            None,
            attention_mask=attention_mask.long(),
        )

        model_kwargs = dict(
            input_ids=None,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            output_hidden_states=True,
            use_cache=False,
        )
        outputs = self._forward_model_features(model_kwargs)

        if self.print_flag:
            print(f"Qwen35VL hidden_states: {outputs.hidden_states[-1].shape}, grid_thw: {image_grid_thw[0]}"
                  + (f", cognition: {cognition_embeds.shape}" if cognition_embeds is not None else ""))
            self.print_flag = False

        result = {
            "inputs_embeds": inputs_embeds,
            "attention_mask": attention_mask,
            "type_ids": type_ids,
            "patch_ij": patch_ij,
            "patch_hw": patch_hw,
            "outputs": outputs,
        }
        if self.processor.use_system_prompt:
            result = strip_qwen_system_tokens(result, n_system_tokens)
        return result
