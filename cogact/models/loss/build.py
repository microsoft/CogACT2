"""Loss-calculator factory.

Centralizes the ``loss_calculator_type -> class`` mapping and the yaml
``loss_config:`` -> ctor-kwargs plumbing. Callers pass the full loss_config
block verbatim; keys not accepted by the target calculator are dropped so
loss_config remains a shared union across calculator variants.
"""

from __future__ import annotations

import inspect
from typing import Any, Dict, Set

from cogact.overwatch import initialize_overwatch
from cogact.models.loss.simple_loss import SimpleLossCalculator


overwatch = initialize_overwatch(__name__)


LOSS_CALCULATOR_REGISTRY = {
    "SimpleLossCalculator": SimpleLossCalculator,
}


# Legacy loss-config keys that predate the current schema and should be dropped.
_LEGACY_DROP_KEYS = {
    "trans_scale", "rot_scale", "gripper_scale", "gripper_change_weight",
    "enable_cam_robot_trans_clamp", "cam_robot_trans_clamp_threshold",
}


def _accepted_kwargs(cls) -> Set[str]:
    """Return every named ctor kwarg reachable on ``cls``.

    A calculator that declares ``**kwargs`` forwards them to its parent, so the
    legal key set spans the whole MRO rather than a single ``__init__``.
    """
    names: Set[str] = set()
    for klass in cls.__mro__:
        init = klass.__dict__.get("__init__")
        if init is None:
            continue
        for name, p in inspect.signature(init).parameters.items():
            if name == "self" or p.kind == inspect.Parameter.VAR_KEYWORD:
                continue
            names.add(name)
    return names


def build_loss_calculator(loss_config: Dict[str, Any], *, rotation_type: str):
    """Factory over ``LOSS_CALCULATOR_REGISTRY``.

    ``loss_config`` is the yaml ``loss_config:`` block verbatim. It must
    contain ``loss_calculator_type``; keys the target calculator does not
    accept are silently dropped.
    """
    loss_kwargs = dict(loss_config)
    loss_calculator_type = loss_kwargs.pop("loss_calculator_type")
    assert loss_calculator_type in LOSS_CALCULATOR_REGISTRY, \
        f"Unknown loss_calculator_type={loss_calculator_type!r}; " \
        f"available: {sorted(LOSS_CALCULATOR_REGISTRY)}"
    cls = LOSS_CALCULATOR_REGISTRY[loss_calculator_type]
    kwargs: Dict[str, Any] = {k: v for k, v in loss_kwargs.items() if k not in _LEGACY_DROP_KEYS}
    accepted = _accepted_kwargs(cls)
    unknown = sorted(k for k in kwargs if k not in accepted)
    if unknown:
        overwatch.warning(
            f"loss_config keys not accepted by {loss_calculator_type} and dropped: "
            f"{unknown}. Check for typos if any of these were meant to take effect."
        )
    kwargs = {k: v for k, v in kwargs.items() if k in accepted}
    if "huber_clamp_losses" in kwargs:
        supported = cls.HUBER_CLAMP_NAME_TO_SLICES
        removed = [
            item["name"] for item in kwargs["huber_clamp_losses"]
            if item.get("name") not in supported
        ]
        if removed:
            overwatch.warning(
                f"Dropped legacy huber_clamp_losses entries not supported by "
                f"{loss_calculator_type}: {removed}"
            )
        kwargs["huber_clamp_losses"] = [
            item for item in kwargs["huber_clamp_losses"]
            if item.get("name") in supported
        ]
    return cls(rotation_type=rotation_type, **kwargs)
