"""Feature type constants for VL encoder typed features.

These IDs flow through:

- ``PaligemmaProcessor.batch_tokenize_text_and_images`` → emits ``type_ids``
- ``PaligemmaEncoder._forward_vlm``                    → maintains ``type_ids`` after concat
- ``TypedPositionEmbedding``                            → looks up per-type position tables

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
    # State token injected into the action head.
    NUMERIC_STATE = 8
