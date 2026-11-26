# Source: cogact/models/vl_encoder/feature_types.py

"""Feature type constants for VL encoder typed features.

The Qwen processor emits ``type_ids`` for text and image tokens. The encoder
keeps them aligned when it appends tokens, and ``TypedPositionEmbedding``
uses them to select per-type position tables.

``OTHER`` is intentionally placed at id 0 so default initialization
(``torch.zeros_like(input_ids)`` / ``pad_sequence(..., padding_value=0)``)
falls through to the safest type. ``image_extra_0/1/2`` are reserved
placeholders for future viewpoints; keeping them in the enum lets us add new
viewpoint types without bumping every existing id.

Datasets and VL encoders hold ``FeatureType`` members directly — string
literals like ``"image_head"`` should never appear inside the Python codebase.
The string form is only used at the inference wire boundary
(see ``serve_batch.py``), where ``FeatureType.IMAGE_HEAD.name`` is sent and
``FeatureType[s.upper()]`` is parsed.
"""

from enum import IntEnum


class FeatureType(IntEnum):
    """Integer feature type ids carried alongside VL encoder outputs."""

    OTHER = 0          # default / fallback type; matches torch.zeros_like(...)
    IMAGE_HEAD = 1
    IMAGE_LEFT = 2
    IMAGE_RIGHT = 3
    TEXT = 4
    # Reserved placeholders for future viewpoints (e.g. fisheye cameras).
    IMAGE_EXTRA_0 = 5
    IMAGE_EXTRA_1 = 6
    IMAGE_EXTRA_2 = 7
    # Numeric extras encoded by ``extra_encoders`` and injected as tokens.
    # Currently they flow through as OTHER (no PE) — see DEFAULT_MAX_LENS in
    # cogact.models.layers.typed_position_embedding.
    NUMERIC_STATE = 8
    NUMERIC_FOV = 9
    NUMERIC_EXTRINSIC = 10
    NUMERIC_HISTORY_ACTION = 11
    # Past head-camera frames, typed by temporal offset from the current frame:
    # IMAGE_HISTORY_0 = i-step (nearest), IMAGE_HISTORY_2 = i-3*step (oldest).
    IMAGE_HISTORY_0 = 12
    IMAGE_HISTORY_1 = 13
    IMAGE_HISTORY_2 = 14
    # Multi-view camera-metadata tokens (vision_task_v2). One shared type for
    # every view; TypedPositionEmbedding's cumsum-1 gives per-view local_idx
    # 0..max_views-1 automatically, so extending max_views only requires
    # bumping DEFAULT_MAX_LENS[NUMERIC_VIEW_CAMERA].
    NUMERIC_VIEW_CAMERA = 15
    # Past frames typed by camera role; distinct from the temporal HEAD offsets
    # IMAGE_HISTORY_0/1/2. Existing IDs remain stable for saved data/checkpoints.
    IMAGE_HISTORY_HEAD = 16
    IMAGE_HISTORY_LEFT = 17
    IMAGE_HISTORY_RIGHT = 18
    IMAGE_INITIAL_HEAD = 19  # Episode/window start; never a recent-history slot.


IMAGE_FEATURE_TYPES = (
    FeatureType.IMAGE_HEAD, FeatureType.IMAGE_LEFT, FeatureType.IMAGE_RIGHT,
    FeatureType.IMAGE_EXTRA_0, FeatureType.IMAGE_EXTRA_1, FeatureType.IMAGE_EXTRA_2,
    FeatureType.IMAGE_HISTORY_0, FeatureType.IMAGE_HISTORY_1, FeatureType.IMAGE_HISTORY_2,
    FeatureType.IMAGE_HISTORY_HEAD, FeatureType.IMAGE_HISTORY_LEFT, FeatureType.IMAGE_HISTORY_RIGHT,
    FeatureType.IMAGE_INITIAL_HEAD,
)
