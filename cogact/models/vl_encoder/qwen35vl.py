"""Qwen3.5 / Qwen3-VL encoder with a shared image/text processor.

Wrapping classes, projector attributes and LoRA targets follow config.model_type.
Requires transformers >= 5.12 for get_rope_index with mm_token_type_ids and
final post-norm hidden states.
"""

import torch
from packaging.version import parse as _parse_version
import transformers

from cogact.models.vl_encoder.base_vl_encoder import BaseVLEncoder, VLMOutput
from cogact.models.vl_encoder.feature_types import FeatureType
from cogact.models.vl_encoder.qwen3vl import Qwen3VLProcessor
from cogact.models.vl_encoder.qwen_system_prompt import strip_qwen_system_tokens
from typing import Optional, List
from PIL import Image
from peft import LoraConfig, get_peft_model

_MIN_TRANSFORMERS = "5.12"


def _resolve_model_spec(model_type: str) -> dict:
    """Return wrapping classes, projector attributes and LoRA targets for model_type."""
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

    Wrapping classes, projector attributes and LoRA targets are selected by
    ``config.model_type`` via ``_resolve_model_spec``.
    """

    def __init__(
        self,
        model_name_or_path: str,
        configs,
        **kwargs,
    ):
        """Build the full-depth encoder with final post-norm features and optional LoRA.

        Args:
            model_name_or_path: HF model identifier or local pretrained directory.
            configs: Model configuration mapping; rope_on_cpu defaults to True,
                and lora.enabled defaults to False.
            **kwargs: Encoder options forwarded to BaseVLEncoder, including
                use_system_prompt (bool, defaults to False).

        Returns:
            None.
        """
        assert _parse_version(transformers.__version__) >= _parse_version(_MIN_TRANSFORMERS), (
            f"Qwen35VLEncoder requires transformers >= {_MIN_TRANSFORMERS}, "
            f"but found {transformers.__version__}. The forward path relies on the "
            f"get_rope_index(mm_token_type_ids=...) signature and the final-norm "
            f"hidden-state handling."
        )
        self.use_lora = False
        if "lora" in configs and configs["lora"].get("enabled", False):
            self.use_lora = True
        self.rope_on_cpu = configs.get("rope_on_cpu", True)
        self.pack_vlm_tokens = configs.get("pack_vlm_tokens", False)
        # Resolve wrapping classes and LoRA targets without loading weights.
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
        if self.pack_vlm_tokens:
            from transformers.models.qwen3_5.modeling_qwen3_5 import is_fast_path_available
            backend = self.language_model.config._attn_implementation
            if (self.model_type != "qwen3_5" or not is_fast_path_available
                    or not isinstance(backend, str) or not backend.startswith("flash_attention_")):
                raise ValueError("pack_vlm_tokens requires Qwen3.5 fast kernels and FlashAttention")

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
        # Activation checkpointing covers vision/text blocks, excluding the patch merger.
        return results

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

        from cogact.models.utils.attn_backend import (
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
            processor, use_system_prompt=self.kwargs.get("use_system_prompt", False))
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

        vision_target_modules = self._spec["vision_lora_targets"]
        language_target_modules = self._spec["language_lora_targets"]

        vision_peft_config = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=vision_target_modules,
            bias="none",
        )
        language_peft_config = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=language_target_modules,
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
            from cogact.models.vl_encoder.packed_features import forward_packed_features, image_language_inputs
            return forward_packed_features(
                lambda kw: self._forward_model_features_dense(kw, self.language_model),
                image_language_inputs(self.model.model, model_kwargs),
            )
        return self._forward_model_features_dense(model_kwargs)

    def _forward_model_features_dense(self, model_kwargs, model=None):
        """Run the full VL backbone without computing LM-head logits.

        Args:
            model_kwargs: HF forward keywords with output_hidden_states=True
                and use_cache=False.
            model: Native language model for prepared embeddings; None uses
                the multimodal backbone.
        Returns:
            ModelOutput whose hidden_states is a tuple of layer tensors, each
            shaped (batch, sequence, hidden_size). The final tensor includes
            the backbone's final normalization.
        """
        model = self.model.model if model is None else model
        return model(**model_kwargs)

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
        image_grid_thw: torch.Tensor = None,
        type_ids: Optional[torch.LongTensor] = None,
        patch_ij: Optional[torch.LongTensor] = None,
        n_system_tokens: Optional[torch.LongTensor] = None,
        **kwargs,
    ) -> VLMOutput:
        """Encode image/text tokens and return aligned features and metadata.

        Args:
            pixel_values: Flattened image patches (total_patches, patch_width).
            input_ids: Token IDs (B, L).
            attention_mask: Token visibility (B, L).
            image_grid_thw: Image patch grids (num_images, 3); None uses 1x16x16.
            type_ids: Optional token types (B, L), defaulting to OTHER.
            patch_ij: Optional image patch coordinates (B, L, 2).
            n_system_tokens: Optional prefix lengths (B,), required with a system prompt.
            **kwargs: Additional collator metadata, unused by this encoder.
        Returns:
            VLMOutput with embeddings, attention mask, token types, patch coordinates
            and backbone outputs; system-prefix tokens are removed when configured.
        """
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


        # mm_token_type_ids marks each token's modality for M-RoPE: text/other=0,
        # image=1 (video=2, unused here). Built from the image_pad token positions
        # in input_ids.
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
            print(f"Qwen35VL hidden_states: {outputs.hidden_states[-1].shape}, grid_thw: {image_grid_thw[0]}")
            self.print_flag = False

        result = {
            "inputs_embeds": inputs_embeds,
            "attention_mask": attention_mask,
            "type_ids": type_ids,
            "patch_ij": patch_ij,
            "outputs": outputs,
        }
        if self.processor.use_system_prompt:
            result = strip_qwen_system_tokens(result, n_system_tokens)
        return result
