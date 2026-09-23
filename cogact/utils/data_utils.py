"""Batch collation for CogACTv2 training."""

from dataclasses import dataclass
from typing import Dict, Sequence

import torch


@dataclass
class PaddedCollatorForVLADataV2:
    processor: object

    def __call__(self, instances: Sequence[Dict]) -> Dict:
        instructions = [instance["instruction"] for instance in instances]
        image_lists = [instance["image_list"] for instance in instances]
        image_types = (
            [instance["image_types"] for instance in instances]
            if "image_types" in instances[0]
            else None
        )
        output = self.processor.batch_tokenize_text_and_images(
            instructions, image_lists, image_types_list=image_types
        )
        if image_types is not None:
            output["image_types"] = image_types

        for key in instances[0]:
            if key in {"instruction", "image_list", "image_types", "is_vla"}:
                continue
            first = instances[0][key]
            if first is None:
                output[key] = None
            elif key in {"dataset_name", "task_name", "vis_data"}:
                output[key] = [instance[key] for instance in instances]
            else:
                output[key] = torch.stack([instance[key] for instance in instances])
        return output


class PaddedCollatorForCotrainV2(PaddedCollatorForVLADataV2):
    """Keep auxiliary slots in robot fine-tuning without supervising them.

    Robot samples contain only robot timesteps. Already laid-out non-VLA
    samples (``is_vla=False``) are not prepended a second time. Neither the
    dataset-owned dictionaries nor their tensors are modified in place.
    """

    def __init__(self, processor, vla_prepend_rows, robot_action_chunk_size):
        super().__init__(processor=processor)
        if type(vla_prepend_rows) is not int or vla_prepend_rows < 0:
            raise ValueError("vla_prepend_rows must be a non-negative integer")
        if type(robot_action_chunk_size) is not int or robot_action_chunk_size <= 0:
            raise ValueError("robot_action_chunk_size must be a positive integer")
        self.vla_prepend_rows = vla_prepend_rows
        self.robot_action_chunk_size = robot_action_chunk_size

    def __call__(self, instances: Sequence[Dict]) -> Dict:
        padded = []
        for instance in instances:
            instance = dict(instance)
            labels, masks = instance["action_labels"], instance["action_masks"]
            is_vla = bool(instance.pop("is_vla", True))
            expected_rows = self.robot_action_chunk_size + (
                0 if is_vla else self.vla_prepend_rows
            )
            if labels.ndim != 2 or labels.shape != masks.shape or labels.shape[0] != expected_rows:
                raise ValueError(
                    f"Expected action_labels/action_masks [{expected_rows}, D] "
                    f"for is_vla={is_vla}, got {tuple(labels.shape)} / {tuple(masks.shape)}"
                )
            if masks.dtype != torch.bool:
                raise ValueError("action_masks must be boolean")
            if is_vla and self.vla_prepend_rows:
                shape = (self.vla_prepend_rows, labels.shape[1])
                instance["action_labels"] = torch.cat([labels.new_zeros(shape), labels])
                instance["action_masks"] = torch.cat([masks.new_zeros(shape), masks])
            padded.append(instance)
        return super().__call__(padded)


def build_collator(processor, train_dataset_config):
    """Consume the YAML collator block used by the dataset factory."""
    config = train_dataset_config["collator"]
    name = config["class"]
    if name == "PaddedCollatorForCotrainV2":
        return PaddedCollatorForCotrainV2(
            processor=processor,
            vla_prepend_rows=config["vla_prepend_rows"],
            robot_action_chunk_size=train_dataset_config["frame_dataset"]["action_chunk_size"],
        )
    if name == "PaddedCollatorForVLADataV2":
        if config.get("vla_prepend_rows", 0) != 0:
            raise ValueError("vla_prepend_rows requires PaddedCollatorForCotrainV2")
        return PaddedCollatorForVLADataV2(processor=processor)
    raise ValueError(f"Unsupported collator class: {name}")
