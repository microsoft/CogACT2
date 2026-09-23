"""VL encoder for the Qwen3.5 family (and, by the same code path, Qwen3-VL).

One ``Qwen35VLEncoder`` class serves both ``qwen3_5`` and ``qwen3_vl`` models:
their module trees and forward path are identical, and the small per-model
differences (FSDP / grad-checkpoint block classes, the vision projector
attribute name, and LoRA target lists) are resolved at construction time from
``config.model_type`` via ``_resolve_model_spec``.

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

from cogact.models.vl_encoder.base_vl_encoder import BaseVLEncoder, VLMOutput
from cogact.models.vl_encoder.feature_types import FeatureType
# Reuse the Qwen3-VL processor verbatim: same chat template call + visual
# placeholder token strings.
from cogact.models.vl_encoder.qwen3vl import Qwen3VLProcessor
from cogact.utils.tensor_utils import concat_features
from typing import Optional, List
from PIL import Image
from peft import LoraConfig, get_peft_model

_MIN_TRANSFORMERS = "5.12"


def _resolve_model_spec(model_type: str) -> dict:
    """Map a HF ``config.model_type`` to the model-specific knobs this encoder
    needs. One class serves both Qwen3-VL and Qwen3.5; only these differ.

    The load class is resolved by HF's ``AutoModelForImageTextToText`` from the
    same ``model_type``, so it is not listed here.
    """
    if model_type == "qwen3_vl":
        from transformers.models.qwen3_vl.modeling_qwen3_vl import (
            Qwen3VLVisionBlock,
            Qwen3VLTextDecoderLayer,
            Qwen3VLVisionPatchMerger,
        )
        return {
            "vision_block": Qwen3VLVisionBlock,
            "text_decoder": Qwen3VLTextDecoderLayer,
            "patch_merger": Qwen3VLVisionPatchMerger,
            "projector_attr": "patch_merger",
            "vision_lora_targets": ['qkv', 'proj', 'linear_fc1', 'linear_fc2'],
            "language_lora_targets": [
                'q_proj', 'k_proj', 'v_proj', 'o_proj',
                'gate_proj', 'up_proj', 'down_proj',
            ],
        }
    if model_type == "qwen3_5":
        # Dense Qwen3.5 (e.g. Qwen3.5-4B). Hybrid text stack: linear-attention
        # (Qwen3_5GatedDeltaNet) and full-attention layers share a single
        # Qwen3_5DecoderLayer class, so one entry covers the whole stack.
        from transformers.models.qwen3_5.modeling_qwen3_5 import (
            Qwen3_5VisionBlock,
            Qwen3_5DecoderLayer,
            Qwen3_5VisionPatchMerger,
        )
        return {
            "vision_block": Qwen3_5VisionBlock,
            "text_decoder": Qwen3_5DecoderLayer,
            "patch_merger": Qwen3_5VisionPatchMerger,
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
    """VL encoder for the Qwen3.5 and Qwen3-VL families.

    Both share an identical module tree and forward path; the small per-model
    differences (block classes for FSDP / grad-checkpoint, the vision projector
    attribute name, and LoRA target lists) are resolved at construction time
    from ``config.model_type`` via ``_resolve_model_spec``.
    """

    def __init__(
        self,
        model_name_or_path: str,
        configs,
        **kwargs,
    ):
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
        # Resolve model-specific knobs (block classes, projector attr, LoRA
        # targets) from config.model_type. Cheap: reads config only, no weights.
        from transformers import AutoConfig
        model_type = AutoConfig.from_pretrained(model_name_or_path).model_type
        self.model_type = model_type
        self._spec = _resolve_model_spec(model_type)
        super().__init__(
            model_name_or_path=model_name_or_path,
            configs=configs,
            **kwargs,
        )
        self.print_flag = True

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

    def get_fsdp_wrap_policy(self):
        return {self._spec["text_decoder"], self._spec["vision_block"], self._spec["patch_merger"]}

    def get_grad_checkpointing_policy(self, targets=None):
        targets = targets or {}
        results = set()
        if targets.get("vision", True):
            results.add(self._spec["vision_block"])
        if targets.get("language", True):
            results.add(self._spec["text_decoder"])
        # The patch merger is intentionally not included: it was never in the
        # grad-checkpoint policy historically. Keep parity.
        return results

    def batch_tokenize_text_image(self, langs: List[str], imgs: List[List[Image.Image]],
                                  img_types_list=None):
        return self.processor.batch_tokenize_text_and_images(
            langs, imgs, image_types_list=img_types_list
        )

    def _init_backbone(self):
        model_path = self.model_name_or_path

        device = "cpu"
        print(f"Loading VLM model: {model_path} with device {device}")

        from transformers import AutoProcessor, AutoModelForImageTextToText

        from cogact.models.utils.attn_backend import (
            hf_attn_implementation,
            resolve_attn_backend,
        )

        # `attn_implementation` (explicit string) takes precedence; otherwise
        # resolve via the unified `attn_backend` knob (auto / sdpa / fa2 / fa4).
        attn_implementation = self.configs.get("attn_implementation", None)
        if attn_implementation is None:
            backend = self.configs.get("attn_backend", "auto")
            attn_implementation = hf_attn_implementation(backend)
            resolved = resolve_attn_backend(backend)
            print(f"[Qwen35VLEncoder/{self.model_type}] attn_backend={backend} -> {resolved} -> HF {attn_implementation}")
        else:
            print(f"[Qwen35VLEncoder/{self.model_type}] attn_implementation={attn_implementation} (explicit)")

        processor = AutoProcessor.from_pretrained(model_path)
        # AutoModelForImageTextToText dispatches to the right load class
        # (Qwen3VLForConditionalGeneration / Qwen3_5ForConditionalGeneration)
        # from config.model_type.
        # FSDP keeps a fp32 master copy; bf16 compute is driven by
        # MixedPrecision + autocast. transformers gates flash_attention_4 on
        # the load-time param dtype, so load in bf16 then cast back.
        load_dtype = torch.bfloat16 if attn_implementation in (
            "flash_attention_4", "flash_attention_3"
        ) else torch.float32
        model = AutoModelForImageTextToText.from_pretrained(
            model_path,
            device_map=device,
            torch_dtype=load_dtype,
            attn_implementation=attn_implementation,
        )
        if load_dtype != torch.float32:
            model = model.to(torch.float32)

        if self.use_lora:
            model = self._apply_lora(model)

        wrapped_processor = Qwen3VLProcessor(processor)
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

    def _forward_model_prenorm(self, model_kwargs):
        """Run the backbone and replace hidden_states[-1] with the PRE-norm output.

        transformers changed what ``output_hidden_states`` puts in
        ``hidden_states[-1]``: it now applies the language model's final RMSNorm,
        whereas the feature consumed by the action head is the pre-norm last-layer
        output. A forward hook on ``language_model.norm`` records its input (the
        pre-norm output) during the forward pass; we then swap it into the
        returned ``hidden_states``. The hook is always removed via ``finally`` so
        it never accumulates across calls.

        This path exists only to reproduce the older feature semantics. Removing
        it leaves the plain post-norm body in ``_forward_vlm``.
        """
        prenorm_holder = {}

        def _capture_prenorm(module, inputs, output):
            prenorm_holder["value"] = inputs[0]

        norm_module = self.model.model.language_model.norm
        hook_handle = norm_module.register_forward_hook(_capture_prenorm)
        try:
            outputs = self.model(**model_kwargs)
        finally:
            hook_handle.remove()

        if "value" in prenorm_holder:
            outputs.hidden_states = outputs.hidden_states[:-1] + (prenorm_holder["value"],)
        return outputs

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
        **kwargs,
    ) -> VLMOutput:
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
        position_ids, _ = self.model.model.get_rope_index(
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
        if self.use_prenorm_feature:
            outputs = self._forward_model_prenorm(model_kwargs)
        else:
            outputs = self.model(**model_kwargs)

        if self.print_flag:
            print(f"Qwen35VL hidden_states: {outputs.hidden_states[-1].shape}, grid_thw: {image_grid_thw[0]}"
                  + (f", cognition: {cognition_embeds.shape}" if cognition_embeds is not None else ""))
            self.print_flag = False

        return {
            "inputs_embeds": inputs_embeds,
            "attention_mask": attention_mask,
            "type_ids": type_ids,
            "patch_ij": patch_ij,
            "patch_hw": patch_hw,
            "outputs": outputs,
        }
