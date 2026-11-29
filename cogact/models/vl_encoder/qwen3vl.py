"""Shared Qwen image/text processor with CogACT token metadata."""

from typing import List

import torch
from torch.nn.utils.rnn import pad_sequence

from cogact.models.vl_encoder.base_vl_encoder import BaseProcessor
from cogact.models.vl_encoder.feature_types import FeatureType, HISTORY_CAMERAS
from cogact.models.vl_encoder.qwen_system_prompt import build_qwen_system_prompt, view_names


class Qwen3VLProcessor(BaseProcessor):
    def __init__(self, processor, use_system_prompt=False):
        """Wrap the HF processor with image metadata and optional system prompts.

        Args:
            processor: HF processor providing the tokenizer and image processor.
            use_system_prompt: Whether to prepend the CogACT system prompt.
        Returns:
            None.
        """
        super().__init__(processor)
        assert type(use_system_prompt) is bool, "use_system_prompt must be a boolean"
        self.use_system_prompt = use_system_prompt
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

    def _build_patch_ij(
        self,
        input_ids: torch.Tensor,
        image_grid_thw: torch.Tensor,
    ) -> torch.Tensor:
        """Per-token (i, j) patch coordinates.

        Non-image tokens use patch_ij = (-1, -1).
        Image tokens: raster row-major within each image.
        """
        T = input_ids.shape[0]
        device = input_ids.device
        patch_ij = torch.full((T, 2), -1, dtype=torch.long, device=device)
        if image_grid_thw is None or image_grid_thw.numel() == 0:
            return patch_ij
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
            offset += n_patch
        return patch_ij

    def tokenize_text_and_images(self, lang, imgs, image_types=None, return_dict=False, agent_type="robot"):
        if not isinstance(imgs, list):
            imgs = [imgs]
        if image_types is not None and FeatureType.IMAGE_INITIAL_HEAD in image_types:
            # The first-frame checkpoint was trained with labeled views in this order.
            if len(imgs) != len(image_types):
                raise ValueError("Provide one image type per image")
            initial = [i for i, role in enumerate(image_types) if role == FeatureType.IMAGE_INITIAL_HEAD]
            history = [i for i, role in enumerate(image_types) if role in HISTORY_CAMERAS and i not in initial]
            current = [i for i, role in enumerate(image_types) if role not in HISTORY_CAMERAS]
            order = initial + history + current
            names = view_names(image_types)
            content = []
            for i in order:
                label = names[image_types[i]].removeprefix("the ")
                content.append({"type": "text", "text": f"\n{label[0].upper()}{label[1:]}:\n"})
                content.append({"type": "image", "image": imgs[i]})
            image_types = [image_types[i] for i in order]
        else:
            content = [{"type": "image", "image": img} for img in imgs]
        content.append({"type": "text", "text": lang})
        messages = [{"role": "user", "content": content}]
        if self.use_system_prompt:
            if not return_dict:
                raise ValueError("Qwen system prompt requires return_dict=True to preserve prefix lengths")
            messages.insert(0, {
                "role": "system",
                "content": [{"type": "text", "text": build_qwen_system_prompt(image_types, agent_type=agent_type)}],
            })
        model_inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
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
                input_ids[0], image_grid_thw, image_types
            ).unsqueeze(0)
        patch_ij = self._build_patch_ij(input_ids[0], image_grid_thw)
        model_inputs["patch_ij"] = patch_ij.unsqueeze(0)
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
        # patch_ij is [1, T, 2] per sample; pad with (-1, -1) so downstream
        # image_mask (patch_ij[..., 0] >= 0) is safe.
        per_token_pad = {"patch_ij": -1}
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
