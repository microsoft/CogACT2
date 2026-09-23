from typing import TypedDict
import torch
from torch import nn


class VLMOutput(TypedDict):
    inputs_embeds: torch.Tensor   # (B, T, D)
    attention_mask: torch.Tensor  # (B, T) bool
    type_ids: torch.LongTensor    # (B, T) long
    outputs: object               # HF ModelOutput


class BaseVLEncoder(nn.Module):
    def __init__(
        self,
        model_name_or_path: str,
        configs,
        **kwargs,
    ):
        super().__init__()
        self.model_name_or_path = model_name_or_path
        self.kwargs = kwargs
        self.configs = configs
        self.backbone, self.processor = self._init_backbone()

    def _init_backbone(self):
        raise NotImplementedError

    @property
    def model(self):
        raise NotImplementedError

    @property
    def language_model(self):
        raise NotImplementedError

    @property
    def vision_tower(self):
        raise NotImplementedError

    @property
    def word_embedding(self):
        raise NotImplementedError

    @property
    def hidden_size(self):
        raise NotImplementedError

    @property
    def pad_id(self):
        raise NotImplementedError

    def forward(self, *args, **kwargs):
        raise NotImplementedError

    def generate(self, *args, **kwargs):
        raise NotImplementedError

    @staticmethod
    def get_fsdp_wrap_policy():
        return None

    @staticmethod
    def get_grad_checkpointing_policy():
        return None


class BaseProcessor(object):
    def __init__(self, processor):
        self.processor = processor

    @property
    def tokenizer(self):
        return self.processor.tokenizer

    def tokenize_text_and_images(self, lang, imgs, return_dict=False):
        raise NotImplementedError

    def batch_tokenize_text_and_images(self, lang_list, image_list):
        raise NotImplementedError