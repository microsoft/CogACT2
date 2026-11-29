"""Batch collators for v4.5 VLA and cotraining data."""

from dataclasses import dataclass
from typing import Dict, Sequence

import torch

@dataclass
class PaddedCollatorForVLADataV2:
    def __init__(self, processor):
        self.processor = processor

    def __call__(self, instances: Sequence[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        instruction = [instance["instruction"] for instance in instances]
        image_list = [instance["image_list"] for instance in instances]
        image_types_list = (
            [instance["image_types"] for instance in instances]
            if "image_types" in instances[0] else None
        )
        prompt_kwargs = {}
        if getattr(self.processor, "use_system_prompt", False):
            prompt_kwargs["agent_types_list"] = [
                instance.get("agent_type", "robot") for instance in instances
            ]
        output = self.processor.batch_tokenize_text_and_images(
            instruction, image_list, image_types_list=image_types_list, **prompt_kwargs,
        )
        if image_types_list is not None:
            output["image_types"] = image_types_list

        # Keep unstackable visualization metadata as a list; empty dicts preserve
        # alignment with action and camera rows in mixed batches.
        if any("vis_data" in inst for inst in instances):
            output["vis_data"] = [inst.get("vis_data") or {} for inst in instances]

        if any("view_calib_valid" in inst for inst in instances):
            calib_valid = []
            for row, instance in enumerate(instances):
                intrinsic = instance.get("intrinsic_normalized")
                cam2world = instance.get("cam2world")
                assert intrinsic is not None and cam2world is not None, (
                    "view_calib_valid requires intrinsic_normalized and cam2world; "
                    f"batch row {row} is missing camera tensors"
                )
                valid = instance.get("view_calib_valid")
                if valid is None:
                    valid = torch.ones(
                        intrinsic.shape[0], dtype=torch.bool, device=intrinsic.device,
                    )
                else:
                    assert torch.is_tensor(valid) and valid.dtype == torch.bool, (
                        f"batch row {row} view_calib_valid must be a bool tensor"
                    )
                    assert valid.shape == (intrinsic.shape[0],), (
                        f"batch row {row} view_calib_valid shape {tuple(valid.shape)} "
                        f"!= ({intrinsic.shape[0]},)"
                    )
                calib_valid.append(valid)
            output["view_calib_valid"] = torch.stack(calib_valid)

        for key in instances[0].keys():
            if key in ("instruction", "image_list", "image_types", "vis_data", "is_vla", "agent_type",
                       "view_calib_valid"):
                continue
            if instances[0][key] is None:
                output[key] = None
            else:
                values = [instance[key] for instance in instances]
                # Metadata, not training inputs: arrives un-tensorised
                # (str / bool) and nothing consumes it, so don't stack.
                if key in ("dataset_name", "task_name", "is_vla"):
                    output[key] = values
                else:
                    output[key] = torch.stack(values)
        return output


class PaddedCollatorForCotrainV2(PaddedCollatorForVLADataV2):
    """Prepend ``vla_prepend_rows`` zero rows to VLA samples' action fields
    so they match the row count of non-VLA samples. Samples default to
    ``is_vla=True``; opt out with ``is_vla=False``.
    """

    def __init__(self, processor, vla_prepend_rows: int, num_views: int | None = None):
        """Configure action padding and optional fixed-width camera inputs.

        Args:
            processor: Text/image processor passed to the base collator.
            vla_prepend_rows: Number of masked action rows prepended to VLA samples.
            num_views: Camera slots per sample; None preserves input camera shapes.
        Returns:
            None.
        """
        super().__init__(processor)
        self.vla_prepend_rows = int(vla_prepend_rows)
        self.num_views = num_views

    def __call__(self, instances):
        """Align sample actions and camera metadata, then tokenize and stack.

        Args:
            instances: List of postprocessed sample dictionaries; source dictionaries
                are preserved. VLA actions have (T,A), vision actions (T+prefix,A).
        Returns:
            Dictionary of tokenized inputs and stacked tensors, with actions
            (B,T+prefix,A) and optional cameras (B,num_views,...).
        """
        instances = [dict(inst) for inst in instances]
        if self.num_views is not None:
            self._align_camera_fields(instances)
        if any('task_name' in inst for inst in instances):
            for inst in instances:
                inst.setdefault('task_name', inst.get('dataset_name', ''))
        if self.vla_prepend_rows > 0:
            for inst in instances:
                if not bool(inst.get("is_vla", True)):
                    continue
                inst["action_labels"] = self._prepend_zeros(
                    inst["action_labels"], self.vla_prepend_rows, fill=0.0,
                )
                inst["action_masks"] = self._prepend_zeros(
                    inst["action_masks"], self.vla_prepend_rows, fill=False,
                )
        for inst in instances:
            inst.pop("is_vla", None)
        return super().__call__(instances)

    def _align_camera_fields(self, instances):
        """Pad camera slots and mark absent calibration invalid across mixed sources.

        Args:
            instances: Mutable sample dictionaries with single-view or stacked
                camera tensors. FOV is (2,) or (V,2); matrices are (...,3,3)
                or (...,4,4). Missing optional fields receive masked placeholders.
        Returns:
            None; camera tensors become (num_views,...) in each dictionary.
        """
        shapes = {'fov': (2,), 'intrinsics': (3, 3), 'extrinsic': (4, 4),
                  'intrinsic_normalized': (3, 3), 'cam2world': (4, 4),
                  'view_camera': (14,), 'view_camera_mask': (14,)}
        keys = [key for key in shapes if any(key in inst for inst in instances)]
        has_calibration = any('intrinsic_normalized' in inst or 'cam2world' in inst
                              for inst in instances)
        for inst in instances:
            if has_calibration:
                valid = inst.get('view_calib_valid')
                if valid is None:
                    valid = torch.zeros(self.num_views, dtype=torch.bool)
                    if 'intrinsic_normalized' in inst and 'cam2world' in inst:
                        valid[:len(inst['image_list'])] = True
                inst['view_calib_valid'] = torch.cat([
                    valid, valid.new_zeros(self.num_views - len(valid))])
            for key in keys:
                shape = shapes[key]
                value = inst.get(key)
                if value is None:
                    value = torch.zeros((0, *shape))
                else:
                    value = value.reshape(-1, *shape)
                padding = value.new_zeros((self.num_views - len(value), *shape))
                if key in ('extrinsic', 'cam2world', 'intrinsic_normalized'):
                    padding[:] = torch.eye(shape[0], dtype=value.dtype, device=value.device)
                inst[key] = torch.cat([value, padding])

    @staticmethod
    def _prepend_zeros(tensor: torch.Tensor, n: int, fill) -> torch.Tensor:
        """Prepend constant rows without altering the input tensor.

        Args:
            tensor: Input tensor (T,...), preserving device and dtype.
            n: Number of rows to prepend.
            fill: Scalar value used for the new rows.
        Returns:
            Tensor with shape (T+n,...).
        """
        pad_shape = (n,) + tuple(tensor.shape[1:])
        pad = torch.full(pad_shape, fill, dtype=tensor.dtype, device=tensor.device)
        return torch.cat([pad, tensor], dim=0)
