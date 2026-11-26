# Source: cogact/models/vl_encoder/qwen3vl.py

"""VL encoder for Qwen3-VL, pinned to transformers 5.0.0rc0.

This encoder targets the transformers 5.0.0rc0 API specifically. Its forward
path calls ``get_rope_index(input_ids, image_grid_thw, video_grid_thw,
attention_mask=...)`` — the signature shipped in 5.0.0rc0, which derives each
token's modality internally from ``input_ids`` instead of taking an explicit
``mm_token_type_ids`` argument. Later transformers (>= 5.12) changed this
signature, so this encoder fails there with a ``get_rope_index`` shape error;
use ``Qwen35VLEncoder`` for those versions.

The constructor asserts the exact version so a mismatch fails fast with a clear
message instead of an obscure shape error deeper in the forward pass.
"""
import torch
from packaging.version import parse as _parse_version
import transformers
from .base_vl_encoder import BaseProcessor
from .base_vl_encoder import BaseVLEncoder, VLMOutput
from .feature_types import FeatureType
from .qwen_system_prompt import build_qwen_system_prompt, strip_qwen_system_tokens
from typing import Optional, Tuple, List, Callable
from einops import rearrange, repeat
import copy
import json

from PIL import Image
import torch.nn as nn
from ...utils.tensor_utils import move_masked_to_left, get_mask_of_last_masked_index, move_masked_to_left_ids, concat_features
from torch.nn.utils.rnn import pad_sequence

from peft import LoraConfig, get_peft_model
from peft.tuners.lora.layer import LoraLayer

# This encoder is written against the transformers 5.0.0rc0 get_rope_index
# signature; any other version breaks the forward path.
_REQUIRED_TRANSFORMERS = "5.0.0rc0"


class Qwen3VLProcessor(BaseProcessor):
    def __init__(self, processor, use_system_prompt=False, compact_image_patches=False, first_frame=None):
        super().__init__(processor)
        assert type(use_system_prompt) is bool, "use_system_prompt must be a boolean"
        self.use_system_prompt = use_system_prompt
        self.compact_image_patches = compact_image_patches
        from ...utils.first_frame import first_frame_config
        self.first_frame = first_frame_config(first_frame)
        self.image_token_id = self.processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
        self.merge_size = self.processor.image_processor.merge_size

    def _build_type_ids(
        self,
        input_ids: torch.Tensor,
        image_grid_thw: torch.Tensor,
        img_types: List[FeatureType],
    ) -> torch.Tensor:
        # Default everything to TEXT; overwrite each image_pad run with the typed id.
        type_ids = torch.full_like(input_ids, FeatureType.TEXT)
        if not img_types:
            return type_ids
        # Number of tokens contributed by each image after spatial merging.
        per_image_lens = (image_grid_thw.prod(dim=-1) // (self.merge_size ** 2)).tolist()
        assert len(per_image_lens) == len(img_types), (
            f"image_grid_thw count {len(per_image_lens)} != img_types {len(img_types)}"
        )
        positions = (input_ids == self.image_token_id).nonzero(as_tuple=False).flatten()
        assert positions.numel() == sum(per_image_lens), (
            f"image_pad token count {positions.numel()} != sum(per_image_lens) {sum(per_image_lens)}"
        )
        offset = 0
        for img_type, length in zip(img_types, per_image_lens):
            type_ids[positions[offset:offset + length]] = int(img_type)
            offset += length
        return type_ids

    def _build_patch_ij_hw(
        self,
        input_ids: torch.Tensor,
        image_grid_thw: torch.Tensor,
    ) -> tuple:
        """Per-token (i, j) patch coord and (h_p, w_p) patch grid dims.

        Non-image tokens: patch_ij = (-1, -1), patch_hw = (1, 1).
        Image tokens: raster row-major within each image.
        """
        T = input_ids.shape[0]
        device = input_ids.device
        patch_ij = torch.full((T, 2), -1, dtype=torch.long, device=device)
        patch_hw = torch.ones((T, 2), dtype=torch.long, device=device)
        if image_grid_thw is None or image_grid_thw.numel() == 0:
            return patch_ij, patch_hw
        positions = (input_ids == self.image_token_id).nonzero(as_tuple=False).flatten()
        offset = 0
        m = self.merge_size
        for row in image_grid_thw.tolist():
            _, h, w = row
            h_p, w_p = h // m, w // m
            n_patch = h_p * w_p
            run = positions[offset:offset + n_patch]
            k = torch.arange(n_patch, device=device)
            patch_ij[run, 0] = k // w_p
            patch_ij[run, 1] = k % w_p
            patch_hw[run, 0] = h_p
            patch_hw[run, 1] = w_p
            offset += n_patch
        return patch_ij, patch_hw

    def tokenize_text_and_images(self, lang, imgs, image_types=None, return_dict=False, agent_type="robot"):
        if not isinstance(imgs, list):
            imgs = [imgs]
        from ...utils.first_frame import build_first_frame_content, first_frame_image_order
        order = first_frame_image_order(image_types, self.first_frame)
        prompt_types = [image_types[i] for i in order] if image_types is not None else None
        messages = [
            {
                "role": "user",
                "content": build_first_frame_content(lang, imgs, image_types, self.first_frame),
            }
        ]
        if self.use_system_prompt:
            if not return_dict:
                raise ValueError("Qwen system prompt requires return_dict=True to preserve prefix lengths")
            messages.insert(0, {
                "role": "system",
                "content": [{"type": "text", "text": build_qwen_system_prompt(prompt_types, agent_type=agent_type)}],
            })
        image_kwargs = ({"images_kwargs": {"temporal_patch_size": 1}}
                        if self.compact_image_patches else {})
        model_inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
            **image_kwargs,
        )
        input_ids = model_inputs["input_ids"]
        if self.use_system_prompt:
            im_start_id = self.tokenizer.convert_tokens_to_ids("<|im_start|>")
            turn_starts = (input_ids[0] == im_start_id).nonzero().flatten()
            model_inputs["n_system_tokens"] = turn_starts[1].unsqueeze(0)
        pixel_values = model_inputs["pixel_values"]
        image_grid_thw = model_inputs.get("image_grid_thw", None)
        if image_types is not None:
            assert image_grid_thw is not None, "image_grid_thw missing but image_types provided"
            assert len(image_types) == len(imgs), (
                f"image_types length {len(image_types)} != imgs length {len(imgs)}"
            )
            model_inputs["type_ids"] = self._build_type_ids(
                input_ids[0], image_grid_thw, prompt_types
            ).unsqueeze(0)
        patch_ij, patch_hw = self._build_patch_ij_hw(input_ids[0], image_grid_thw)
        model_inputs["patch_ij"] = patch_ij.unsqueeze(0)
        model_inputs["patch_hw"] = patch_hw.unsqueeze(0)
        if return_dict:
            return model_inputs
        else:
            return input_ids[0], pixel_values.unsqueeze(0)

    def batch_tokenize_text_and_images(self, lang_list, image_list, image_types_list=None, agent_types_list=None):
        if agent_types_list is None:
            agent_types_list = ["robot"] * len(lang_list)
        if len(agent_types_list) != len(lang_list) or len(image_list) != len(lang_list):
            raise ValueError("Text, image, and agent-type batch lengths must match")
        if image_types_list is None:
            image_types_list = [None] * len(lang_list)
        else:
            assert len(image_types_list) == len(image_list), (
                f"image_types_list length {len(image_types_list)} != "
                f"image_list length {len(image_list)}"
            )
        result_list = []
        for lang, imgs, img_types, agent_type in zip(lang_list, image_list, image_types_list, agent_types_list):
            result = self.tokenize_text_and_images(
                lang, imgs, image_types=img_types, return_dict=True, agent_type=agent_type
            )
            result_list.append(result)
        result_dic = {}
        pad_id = self.processor.tokenizer.pad_token_id if self.processor.tokenizer.pad_token_id is not None else 151643
        # OTHER (id 0) is the safe pad type for unfilled tail tokens.
        pad_values = {"input_ids": pad_id, "attention_mask": 0, "type_ids": FeatureType.OTHER}
        # patch_ij / patch_hw are [1, T, 2] per sample; pad with sentinel values
        # (-1, -1) / (1, 1) so downstream image_mask (patch_ij[..., 0] >= 0) is safe.
        per_token_pad = {"patch_ij": -1, "patch_hw": 1}
        for key in result_list[0].keys():
            if key in pad_values:
                result_dic[key] = pad_sequence(
                    [res[key][0] for res in result_list],
                    batch_first=True,
                    padding_value=pad_values[key],
                )
            elif key in per_token_pad:
                seqs = [res[key][0] for res in result_list]  # each [T_i, 2]
                max_T = max(s.shape[0] for s in seqs)
                pad_val = per_token_pad[key]
                padded = []
                for s in seqs:
                    if s.shape[0] < max_T:
                        pad = torch.full(
                            (max_T - s.shape[0], 2), pad_val,
                            dtype=s.dtype, device=s.device,
                        )
                        s = torch.cat([s, pad], dim=0)
                    padded.append(s)
                result_dic[key] = torch.stack(padded, dim=0)
            elif key == "n_system_tokens":
                result_dic[key] = torch.cat([res[key] for res in result_list])
            elif key == "pixel_values":
                result_dic[key] = torch.cat([res[key] for res in result_list], dim=0)
            elif key == "image_grid_thw":
                result_dic[key] = torch.cat([res[key] for res in result_list], dim=0) if "image_grid_thw" in result_list[0] else None
            else:
                result_dic[key] = [res[key] for res in result_list]
        return result_dic


class Qwen3VLEncoder(BaseVLEncoder):
    def __init__(
        self,
        model_name_or_path: str,
        configs,
        **kwargs,
    ):
        assert _parse_version(transformers.__version__) == _parse_version(_REQUIRED_TRANSFORMERS), (
            f"Qwen3VLEncoder requires transformers == {_REQUIRED_TRANSFORMERS}, "
            f"but found {transformers.__version__}. The forward path relies on the "
            f"get_rope_index(input_ids, image_grid_thw, ...) signature from "
            f"{_REQUIRED_TRANSFORMERS}; on transformers >= 5.12 use Qwen35VLEncoder instead."
        )
        self.use_lora = False
        if "lora" in configs and configs["lora"].get("enabled", False):
            self.use_lora = True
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
        return self.model.config.pad_token_id if self.model.config.pad_token_id is not None else 151643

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

        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        from ..utils.attn_backend import (
            hf_attn_implementation,
            resolve_attn_backend,
        )

        backend = self.configs.get("attn_backend", "auto")
        attn_implementation = hf_attn_implementation(backend)
        resolved = resolve_attn_backend(backend)
        print(f"[Qwen3VLEncoder] attn_backend={backend} -> {resolved} -> HF {attn_implementation}")

        processor = AutoProcessor.from_pretrained(model_path)
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_path,
            device_map=device,
            torch_dtype=torch.float32,
            attn_implementation=attn_implementation,
        )

        if self.use_lora:
            model = self._apply_lora(model)

        wrapped_processor = Qwen3VLProcessor(processor, use_system_prompt=self.kwargs.get("use_system_prompt", False),
                                             first_frame=self.configs.get("first_frame"))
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

        # Qwen3VL Vision: qkv (combined projection), proj, linear_fc1, linear_fc2
        vision_target_modules = ['qkv', 'proj', 'linear_fc1', 'linear_fc2']
        # Qwen3VL Language: similar to other LLMs
        language_target_modules = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']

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
            print(f"[LORA] Applying LoRA to Qwen3VL vision tower...")
            model.model.visual = get_peft_model(model.model.visual, vision_peft_config)

        if language_strategy == "lora":
            print(f"[LORA] Applying LoRA to Qwen3VL language model...")
            model.model.language_model = get_peft_model(model.model.language_model, language_peft_config)

        # Handle VL projector - Qwen3VL uses patch_merger as its projector
        if hasattr(model.model.visual, 'patch_merger'):
            vl_connector_require_grad = True if vl_projector_strategy == "train" else False
            print(f"[LORA] Setting VL projector (patch_merger) requires_grad = {vl_connector_require_grad}")
            for param in model.model.visual.patch_merger.parameters():
                param.requires_grad = vl_connector_require_grad

        return model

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
        attention_mask = attention_mask.to(torch.bool)
        B = input_ids.shape[0]
        if image_grid_thw is None:
            image_grid_thw = torch.tensor([[1, 16, 16]]).repeat(B, 1).to(pixel_values.device)

        # Build inputs_embeds and ids. Cognition tokens are appended after each
        # sample's valid text via concat_features(move_to_left=True), so the
        # final batch is in standard right-padding format. mRoPE is then
        # computed once on the assembled sequence by HF's get_rope_index.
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
                st = st.unsqueeze(1)  # [B, D] -> [B, 1, D]
            N_st = st.shape[1]
            st_ids = input_ids.new_full((B, N_st), self.pad_id)  # placeholder ids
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
            cog_ids = input_ids.new_full((B, N_cog), self.pad_id)  # placeholder ids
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

        position_ids, _ = self.model.model.get_rope_index(
            input_ids, image_grid_thw, None, attention_mask=attention_mask.long(),
        )

        outputs = self.model(
            input_ids=None,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            output_hidden_states=True,
            use_cache=False,
        )

        if self.print_flag:
            print(f"Qwen3VL hidden_states: {outputs.hidden_states[-1].shape}, grid_thw: {image_grid_thw[0]}"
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
