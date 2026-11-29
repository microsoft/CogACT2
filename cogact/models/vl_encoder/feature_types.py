"""Stable token-type IDs for Qwen processing, HWT RoPE and visual-only CFG.

``OTHER=0`` identifies default and padded tokens. Reserved numeric IDs remain
stable for saved data/checkpoints. Dataset/model code uses FeatureType members;
the serve boundary accepts enum names as strings.
"""

from enum import IntEnum


class FeatureType(IntEnum):
    """Integer feature type ids carried alongside VL encoder outputs."""

    OTHER = 0          # default / fallback type; matches torch.zeros_like(...)
    IMAGE_HEAD = 1
    IMAGE_LEFT = 2
    IMAGE_RIGHT = 3
    TEXT = 4
    # Additional image-view slots used by vision-task samples.
    IMAGE_EXTRA_0 = 5
    IMAGE_EXTRA_1 = 6
    IMAGE_EXTRA_2 = 7
    # State/extra token IDs; unused IDs remain reserved.
    NUMERIC_STATE = 8
    NUMERIC_FOV = 9
    NUMERIC_EXTRINSIC = 10
    NUMERIC_HISTORY_ACTION = 11
    # RoboTwin head-history slots follow configured offset order in reverse ID order:
    # the final slot is IMAGE_HISTORY_0. Offsets may be relative or absolute.
    IMAGE_HISTORY_0 = 12
    IMAGE_HISTORY_1 = 13
    IMAGE_HISTORY_2 = 14
    # Reserved camera-metadata token ID.
    NUMERIC_VIEW_CAMERA = 15
    # Past frames typed by camera role; distinct from the temporal HEAD offsets
    # IMAGE_HISTORY_0/1/2. IDs are fixed by the saved data/checkpoint format.
    IMAGE_HISTORY_HEAD = 16
    IMAGE_HISTORY_LEFT = 17
    IMAGE_HISTORY_RIGHT = 18
    IMAGE_INITIAL_HEAD = 19  # Head camera at episode frame 0.


IMAGE_FEATURE_TYPES = (
    FeatureType.IMAGE_HEAD, FeatureType.IMAGE_LEFT, FeatureType.IMAGE_RIGHT,
    FeatureType.IMAGE_EXTRA_0, FeatureType.IMAGE_EXTRA_1, FeatureType.IMAGE_EXTRA_2,
    FeatureType.IMAGE_HISTORY_0, FeatureType.IMAGE_HISTORY_1, FeatureType.IMAGE_HISTORY_2,
    FeatureType.IMAGE_HISTORY_HEAD, FeatureType.IMAGE_HISTORY_LEFT, FeatureType.IMAGE_HISTORY_RIGHT,
    FeatureType.IMAGE_INITIAL_HEAD,
)

# Historical views use the resolution of their source camera.
HISTORY_CAMERAS = {
    FeatureType.IMAGE_HISTORY_0: FeatureType.IMAGE_HEAD,
    FeatureType.IMAGE_HISTORY_1: FeatureType.IMAGE_HEAD,
    FeatureType.IMAGE_HISTORY_2: FeatureType.IMAGE_HEAD,
    FeatureType.IMAGE_HISTORY_HEAD: FeatureType.IMAGE_HEAD,
    FeatureType.IMAGE_HISTORY_LEFT: FeatureType.IMAGE_LEFT,
    FeatureType.IMAGE_HISTORY_RIGHT: FeatureType.IMAGE_RIGHT,
    FeatureType.IMAGE_INITIAL_HEAD: FeatureType.IMAGE_HEAD,
}


def validate_first_frame_views(roles, enabled):
    """Check that the supplied episode-start and current head views match the checkpoint."""
    count = roles.count(FeatureType.IMAGE_INITIAL_HEAD)
    if enabled:
        if count != 1 or roles.count(FeatureType.IMAGE_HEAD) != 1:
            raise ValueError("First-frame inference requires exactly one IMAGE_INITIAL_HEAD and one IMAGE_HEAD")
        history = [role for role in roles if role in HISTORY_CAMERAS]
        if len(set(history)) != len(history):
            raise ValueError("Each historical view must occur at most once for first-frame inference")
    elif count:
        raise ValueError("This checkpoint does not use IMAGE_INITIAL_HEAD")
