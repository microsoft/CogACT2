# Source: cogact/models/vl_encoder/packed_features.py

"""Explicit packing and dense restoration around the native Qwen language model."""

from dataclasses import dataclass

import torch


@dataclass
class TokenLayout:
    batch_size: int
    width: int
    indices: torch.Tensor
    raw_length: int

    def restore(self, value):
        if value.ndim != 3 or value.shape[:2] != (1, self.raw_length):
            raise ValueError("Packed features must have shape (1, packed_tokens, channels)")
        result = value.new_zeros(self.batch_size * self.width, value.shape[-1])
        return result.index_copy(0, self.indices, value[0]).reshape(self.batch_size, self.width, -1)


def pack_language_inputs(kwargs):
    """Return packed kwargs and layout, or None for unsupported mask layouts."""
    values, mask = kwargs.get("inputs_embeds"), kwargs.get("attention_mask")
    positions = kwargs.get("position_ids")
    if values is None or mask is None or kwargs.get("past_key_values") is not None or kwargs.get("use_cache"):
        return None
    batch, width, _ = values.shape
    if mask.shape != (batch, width) or positions is None or positions.shape != (3, batch, width):
        return None
    mask = mask.bool()
    lengths = mask.sum(-1, dtype=torch.int32)
    if not bool((lengths > 0).all()):
        return None
    expected = torch.arange(width, device=mask.device)[None] < lengths[:, None]
    if not torch.equal(mask, expected):
        return None
    indices = mask.flatten().nonzero().flatten()
    cu = torch.cat((lengths.new_zeros(1), lengths.cumsum(0, dtype=torch.int32)))
    rope = positions.flatten(1).index_select(1, indices)[:, None]
    text = (indices % width)[None, None]
    packed = dict(kwargs)
    packed.update(
        inputs_embeds=values.flatten(0, 1).index_select(0, indices)[None],
        attention_mask=None,
        position_ids=torch.cat((text, rope), dim=0),
        seq_idx=(indices // width).to(torch.int32)[None].contiguous(),
        cu_seq_lens_q=cu, cu_seq_lens_k=cu,
        max_length_q=width, max_length_k=width,
    )
    return packed, TokenLayout(batch, width, indices, indices.numel())



def forward_packed_features(forward, model_kwargs):
    result = pack_language_inputs(model_kwargs)
    if result is None:
        return forward(model_kwargs)
    packed, layout = result
    output = forward(packed)
    output.hidden_states = tuple(layout.restore(value) for value in output.hidden_states)
    output.last_hidden_state = layout.restore(output.last_hidden_state)
    return output


def image_language_inputs(backbone, model_kwargs):
    """Use HF image extraction and placeholder validation before language packing."""
    kwargs = dict(model_kwargs)
    pixels = kwargs.pop("pixel_values", None)
    grid = kwargs.pop("image_grid_thw", None)
    if pixels is not None:
        values = kwargs["inputs_embeds"]
        images = backbone.get_image_features(pixels, grid, return_dict=True).pooler_output
        images = torch.cat(images, dim=0).to(values.device, values.dtype)
        mask, _ = backbone.get_placeholder_mask(
            kwargs.get("input_ids"), inputs_embeds=values, image_features=images,
        )
        kwargs["inputs_embeds"] = values.masked_scatter(mask, images)
    return kwargs
