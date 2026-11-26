# Source: cogact/utils/first_frame.py at 35837164
"""Shared first-observation contract. Configuration has no model dependencies."""

MODES = ("prepend",)
SUPPORTED_PE_TYPES = ("typed", "hwt_rope")


def first_frame_config(value=None):
    value = dict(value or {})
    unknown = set(value) - {"enable", "mode", "t", "cache_size", "max_sessions"}
    if unknown:
        raise ValueError(f"Unknown first_frame option(s): {sorted(unknown)}")
    result = {"enable": False, "mode": "prepend", "t": -2, "cache_size": 64, "max_sessions": 256}
    result.update(value)
    if not isinstance(result["enable"], bool):
        raise ValueError("first_frame.enable must be a boolean")
    if result["mode"] not in MODES:
        raise ValueError(f"first_frame.mode must be one of {MODES}")
    if not (type(result["t"]) is int or result["t"] == "relative"):
        raise ValueError("first_frame.t must be an integer or 'relative'")
    for key in ("cache_size", "max_sessions"):
        if isinstance(result[key], bool) or not isinstance(result[key], int) or result[key] < 1:
            raise ValueError(f"first_frame.{key} must be a positive integer")
    return result


def validate_first_frame_model(config):
    """Fail before loading weights on unsupported encoders or position encodings."""
    model = config.get("model", config)
    first = first_frame_config(model.get("first_frame"))
    if first["enable"]:
        encoders = model.get("vl_encoders", [])
        if any(e["name"] not in ("Qwen3VLEncoder", "Qwen35VLEncoder") for e in encoders):
            raise ValueError("first_frame currently requires a Qwen VL encoder")
        pe = str(model.get("act_head", {}).get("position_embedding", {}).get("pe_type", "typed")).lower()
        if pe not in SUPPORTED_PE_TYPES:
            raise ValueError(f"first_frame requires act_head.position_embedding.pe_type in {SUPPORTED_PE_TYPES}")
        if first["t"] == "relative" and pe != "hwt_rope":
            raise ValueError("first_frame.t=relative requires hwt_rope")
        if model.get("extra_encoders", {}).get("view_camera", {}).get("enabled", False):
            raise ValueError("v0 RGB-only first/history memory does not support view_camera tokens")
    return first


def insert_item(items, item, index):
    result = list(items)
    result.insert(index, item)
    return result


def head_index(image_types):
    # Import lazily: config validation must also work in CPU-only launchers.
    from ..models.vl_encoder.feature_types import FeatureType
    matches = [i for i, kind in enumerate(image_types) if kind == FeatureType.IMAGE_HEAD]
    if len(matches) != 1:
        raise ValueError("first_frame requires exactly one current IMAGE_HEAD view")
    return matches[0]


def first_frame_image_order(image_types, config):
    """Resolve prompt traversal by role without changing observation order."""
    from ..models.vl_encoder.feature_types import FeatureType as FT
    types = list(image_types or [])
    initial = [i for i, kind in enumerate(types) if kind == FT.IMAGE_INITIAL_HEAD]
    if not config["enable"]:
        if initial:
            raise ValueError("Received IMAGE_INITIAL_HEAD with first_frame disabled")
    elif len(initial) != 1:
        raise ValueError("first_frame requires image_types and exactly one IMAGE_INITIAL_HEAD")
    # A prompt may omit the current head after whole-view dropout. Reading
    # the episode anchor still requires a head (head_index remains strict in
    # the dataset / inference memory); ordering an existing anchor does not.
    if config["enable"] and types.count(FT.IMAGE_HEAD) > 1:
        raise ValueError("first_frame permits at most one current IMAGE_HEAD view")
    if not config["enable"]:
        return list(range(len(types)))
    history = [i for i, kind in enumerate(types) if kind in history_types()]
    if len({types[i] for i in history}) != len(history):
        raise ValueError("Each image history offset must occur at most once")
    current = [i for i in range(len(types)) if i not in initial + history]
    return initial + history + current


def build_first_frame_content(lang, images, image_types, config):
    """Arrange prompt images/text by role; input images and metadata stay canonical."""
    if config["enable"] and (image_types is None or len(image_types) != len(images)):
        raise ValueError("first_frame requires one image_type per image")

    order = first_frame_image_order(image_types, config)
    instruction = {"type": "text", "text": lang}
    if not config["enable"]:
        ordered = [images[i] for i in order] if image_types is not None else images
        return [{"type": "image", "image": image} for image in ordered] + [instruction]

    from ..models.vl_encoder.qwen_system_prompt import build_qwen_view_label
    content = []
    for i in order:
        content.append({"type": "text", "text": build_qwen_view_label(image_types[i])})
        content.append({"type": "image", "image": images[i]})
    return content + [instruction]


def history_types():
    from ..models.vl_encoder.feature_types import FeatureType as FT
    return (FT.IMAGE_HISTORY_0, FT.IMAGE_HISTORY_1, FT.IMAGE_HISTORY_2,
            FT.IMAGE_HISTORY_HEAD, FT.IMAGE_HISTORY_LEFT, FT.IMAGE_HISTORY_RIGHT)


def current_view_indices(image_types):
    from ..models.vl_encoder.feature_types import FeatureType as FT
    memory = (*history_types(), FT.IMAGE_INITIAL_HEAD)
    return [i for i, kind in enumerate(image_types) if kind not in memory]


def first_frame_resize_sizes(sizes, image_types):
    """Extend current-view or pre-anchor resize sizes by the corresponding camera role."""
    from ..models.vl_encoder.feature_types import FeatureType as FT
    if sizes is None or len(sizes) == 1 or len(sizes) == len(image_types):
        return sizes
    if len(sizes) == len(image_types) - 1:
        visible = [i for i, t in enumerate(image_types) if t != FT.IMAGE_INITIAL_HEAD]
        if len(visible) == len(sizes):
            by_index = dict(zip(visible, sizes))
            head_size = by_index[head_index(image_types)]
            return [head_size if t == FT.IMAGE_INITIAL_HEAD else by_index[i]
                    for i, t in enumerate(image_types)]
    current = current_view_indices(image_types)
    if len(current) != len(sizes):
        raise ValueError("image_size must describe current views or every input image")
    by_role = {image_types[i]: size for i, size in zip(current, sizes)}
    sources = {FT.IMAGE_INITIAL_HEAD: FT.IMAGE_HEAD, FT.IMAGE_HISTORY_HEAD: FT.IMAGE_HEAD,
               FT.IMAGE_HISTORY_LEFT: FT.IMAGE_LEFT, FT.IMAGE_HISTORY_RIGHT: FT.IMAGE_RIGHT,
               FT.IMAGE_HISTORY_0: FT.IMAGE_HEAD, FT.IMAGE_HISTORY_1: FT.IMAGE_HEAD,
               FT.IMAGE_HISTORY_2: FT.IMAGE_HEAD}
    return [by_role[sources.get(t, t)] for t in image_types]


# From cogact/datasets/sub_datasets/unified_v2/dataset.py at the same revision.
def resize_short_edge(img, short_edge, multiple=32):
    """Scale so the short edge is ``short_edge``; round the long edge to ``multiple``."""
    import cv2

    h, w = img.shape[:2]
    s = short_edge / min(h, w)
    if h <= w:
        dst = (short_edge, max(multiple, round(w * s / multiple) * multiple))
    else:
        dst = (max(multiple, round(h * s / multiple) * multiple), short_edge)
    if dst == (h, w):
        return img
    # INTER_AREA is the right kernel for downscaling and degenerates on upscale.
    interp = cv2.INTER_AREA if dst[0] < h else cv2.INTER_LINEAR
    return cv2.resize(img, (dst[1], dst[0]), interpolation=interp)
