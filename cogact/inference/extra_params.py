"""Build FOV and historical-state inputs for the action head."""

import numpy as np
import torch
from cogact.models.vl_encoder.feature_types import FeatureType, HISTORY_CAMERAS

from cogact.utils.camera_utils import (
    compute_fov_from_normalized_intrinsic,
    pad_fov_views,
)


def find_view_index(image_types, target_name, default=None):
    """Locate the unique view matching ``target_name``."""
    if image_types is None:
        if default is not None:
            return default
        raise AssertionError(f"image_types is required to locate {target_name}")
    matches = []
    for i, image_type in enumerate(image_types):
        name = image_type.name if hasattr(image_type, "name") else str(image_type)
        if name.upper() == target_name.upper():
            matches.append(i)
    if len(matches) == 1:
        return matches[0]
    if not matches and default is not None:
        return default
    raise AssertionError(
        f"image_types must contain exactly one {target_name}, found {len(matches)}"
    )


def _fov_view_number(configs, dataset_class):
    """Resolve the FOV view count from dataset settings, falling back to one."""
    dataset_params = configs.get("train_dataset", {}).get("datasets_params", {})
    for key in (dataset_class, "common"):
        view_number = dataset_params.get(key, {}).get("view_number")
        if view_number is not None:
            return int(view_number)
    return 1


def construct_extra_params(configs, dataset_class, extra_encoder_configs,
                           norm_manager, intrinsics_per_view,
                           image_types, state, image_list,
                           verbose=False, **kwargs):
    """Construct extra-encoder inputs, keeping the last three FOV views
    when a three-view encoder receives additional prepended history intrinsics.
    After normalization, zero-pad FOV to the encoder's configured num_tokens
    capacity when present, matching training collator padding.

    Args:
        configs: Mapping of model and training dataset configuration.
        dataset_class: Dataset name used to resolve view count and normalization.
        extra_encoder_configs: Mapping of enabled encoder names to settings.
        norm_manager: Normalization manager used by encoders requesting scaling.
        intrinsics_per_view: Normalized camera intrinsics (B,V,3,3), or None
            when no enabled encoder requires them.
        image_types: Per-sample view tags (B,V) identifying head and wrist views.
        state: Optional list of B robot states; determines B when nonempty.
        image_list: Batched images; determines B when state is empty.
        verbose: Whether to print constructed input names; defaults to False.
        **kwargs: Preprocessed history_state and history_state_mask arrays
            with shape (B,N,S), required when that encoder is enabled.

    Returns:
        Dict of CUDA tensors keyed by encoder input name, with leading batch
        dimension B and encoder-specific feature dimensions, plus optional masks.
    """
    extra_kwargs = {}
    B = len(state) if state else len(image_list)

    for name, cfg in extra_encoder_configs.items():
        if name == "fov":
            assert intrinsics_per_view is not None, \
                "Model requires 'fov' extra encoder, but 'intrinsics_per_view' not provided"
            n_views = _fov_view_number(configs, dataset_class)
            fov_batch = []
            for i in range(B):
                Ks = intrinsics_per_view[i]
                if image_types is not None and FeatureType.IMAGE_INITIAL_HEAD in image_types[i]:
                    Ks = [K for K, role in zip(Ks, image_types[i], strict=True) if role not in HISTORY_CAMERAS]
                elif dataset_class == "LiberoEpisodicDataset" and image_types is not None:
                    Ks = [Ks[find_view_index(image_types[i], name)]
                          for name in ("IMAGE_HEAD", "IMAGE_RIGHT")]
                elif n_views == 3 and len(Ks) > 3:
                    Ks = Ks[-3:]
                assert len(Ks) == n_views, (
                    f"Model requires fov for {n_views} views, but batch {i} has "
                    f"{len(intrinsics_per_view[i])} intrinsics"
                )
                fov_batch.append(np.stack([
                    compute_fov_from_normalized_intrinsic(np.asarray(K, dtype=np.float32))
                    for K in Ks
                ]))
            fov_tensor = np.stack(fov_batch, axis=0)
            # RobotwinEpisodicDataset returns raw FOV regardless of use_norm.
            if dataset_class != "RobotwinEpisodicDataset" and cfg.get("use_norm", True):
                fov_tensor = norm_manager.normalize("fov", fov_tensor)
            if "num_tokens" in cfg:
                fov_tensor = pad_fov_views(fov_tensor, cfg["num_tokens"])
            extra_kwargs["fov"] = torch.tensor(fov_tensor, dtype=torch.float32).to("cuda")

        elif name == "history_state":
            extra_kwargs["history_state"] = torch.as_tensor(kwargs["history_state"], dtype=torch.float32).to("cuda")
            extra_kwargs["history_state_mask"] = torch.as_tensor(kwargs["history_state_mask"], dtype=torch.bool).to("cuda")

    if verbose and extra_kwargs:
        print(f"Constructed extra params: {list(extra_kwargs.keys())}")

    return extra_kwargs
