"""Shared image-history configuration and frame selection for training and inference."""


def validate_observation_frame_id(frame):
    if type(frame) is not int or not 0 <= frame < 2**63:
        raise ValueError("observation_frame_id must be a nonnegative 64-bit integer")


def history_offsets(config):
    """Resolve explicit offsets or evenly spaced image-history settings.

    Args:
        config: Mapping with enable and optional offsets (relative negative
            integers or nonnegative absolute indices, in input order). Missing offsets uses
            n=1 and step=30 defaults; disabled history returns an empty list.

    Returns:
        List of integer frame selectors in configured order, including duplicates.
    """
    if not config.get("enable", False):
        return []
    if config.get("offsets") is not None:
        offsets = list(config["offsets"])
    else:
        n, step = int(config.get("n", 1)), int(config.get("step", 30))
        if n < 0 or step <= 0:
            raise ValueError("image_history requires n >= 0 and step > 0")
        offsets = [-k * step for k in range(n, 0, -1)]
    if any(type(offset) is not int for offset in offsets):
        raise ValueError("image_history.offsets entries must be integers")
    return offsets


def history_indices(frame_id, offsets):
    """Select relative or absolute frames, clamping to the observed frame range.

    Args:
        frame_id: Nonnegative int current frame index within an episode or buffer.
        offsets: List of integers; negative values are relative to frame_id,
            nonnegative values are absolute indices from the episode start.

    Returns:
        List of integer frame indices in offset order, retaining duplicates.
    """
    return [min(frame_id, max(0, frame_id + offset if offset < 0 else offset))
            for offset in offsets]
