"""Qwen3-VL processor adapter reused by the Qwen3.5-VL encoder."""

import torch
from cogact.models.vl_encoder.base_vl_encoder import BaseProcessor
from cogact.models.vl_encoder.feature_types import FeatureType
from typing import List
from torch.nn.utils.rnn import pad_sequence


class Qwen3VLProcessor(BaseProcessor):
    def __init__(self, processor):
        super().__init__(processor)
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

    def tokenize_text_and_images(self, lang, imgs, image_types=None, return_dict=False):
        if not isinstance(imgs, list):
            imgs = [imgs]
        messages = [
            {
                "role": "user",
                "content": [{"type": "image", "image": img} for img in imgs]
                + [{"type": "text", "text": lang}],
            }
        ]
        model_inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        input_ids = model_inputs["input_ids"]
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
        patch_ij, patch_hw = self._build_patch_ij_hw(input_ids[0], image_grid_thw)
        model_inputs["patch_ij"] = patch_ij.unsqueeze(0)
        model_inputs["patch_hw"] = patch_hw.unsqueeze(0)
        if return_dict:
            return model_inputs
        else:
            return input_ids[0], pixel_values.unsqueeze(0)

    def batch_tokenize_text_and_images(self, lang_list, image_list, image_types_list=None):
        if image_types_list is None:
            image_types_list = [None] * len(lang_list)
        else:
            assert len(image_types_list) == len(image_list), (
                f"image_types_list length {len(image_types_list)} != "
                f"image_list length {len(image_list)}"
            )
        result_list = []
        for lang, imgs, img_types in zip(lang_list, image_list, image_types_list):
            result = self.tokenize_text_and_images(
                lang, imgs, image_types=img_types, return_dict=True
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
            elif key == "pixel_values":
                result_dic[key] = torch.cat([res[key] for res in result_list], dim=0)
            elif key == "image_grid_thw":
                result_dic[key] = torch.cat([res[key] for res in result_list], dim=0) if "image_grid_thw" in result_list[0] else None
            else:
                result_dic[key] = [res[key] for res in result_list]
        return result_dic


