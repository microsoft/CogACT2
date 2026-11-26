"""Fixed object pools, grasp parameters and seed schedule for pick_diverse_object."""

from copy import deepcopy
from math import isfinite, pi


FAMILIARITIES = ("seen", "unseen")
_DEFAULT_REST_QPOS = (0.707, 0.707, 0.0, 0.0)
_DEFAULT_ROTATE_LIM = (0.0, pi / 3, 0.0)

# Center the four top-down gripper orientations on the body of the apple.
APPLE_TOP_DOWN_CONTACT_ROTATIONS = (
    ((0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
    ((1.0, 0.0, 0.0), (0.0, 0.0, -1.0), (0.0, 1.0, 0.0)),
    ((-1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, 1.0, 0.0)),
    ((0.0, 0.0, -1.0), (-1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
)


def _contact_pose_at_center(rotation, center):
    return tuple(
        tuple(float(value) for value in rotation[row]) + (float(center[row]),)
        for row in range(3)
    ) + ((0.0, 0.0, 0.0, 1.0),)


def _apple_top_down_actor_config(native_config):
    """Return an isolated Apple config with body-centered top-down contacts."""
    if not isinstance(native_config, dict):
        raise ValueError("Apple top-down grasp requires native actor metadata")

    vectors = {}
    for key in ("center", "extents", "scale"):
        try:
            values = tuple(float(value) for value in native_config[key])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"invalid Apple {key} metadata") from exc
        if len(values) != 3 or not all(isfinite(value) for value in values):
            raise ValueError(f"invalid Apple {key} metadata")
        vectors[key] = values

    if not all(value > 0 for value in vectors["extents"]):
        raise ValueError("Apple extents must be positive")
    if not all(value > 0 for value in vectors["scale"]):
        raise ValueError("Apple scale must be positive")

    result = deepcopy(native_config)
    result["contact_points_pose"] = [
        [list(row) for row in _contact_pose_at_center(rotation, vectors["center"])]
        for rotation in APPLE_TOP_DOWN_CONTACT_ROTATIONS
    ]
    result["contact_points_group"] = [[0, 1, 2, 3]]
    result["contact_points_mask"] = [True]
    return result


def _entry(asset, model_ids, *, rest_qpos=_DEFAULT_REST_QPOS,
           rotate_rand=True, rotate_lim=_DEFAULT_ROTATE_LIM,
           grasp_strategy="default", pre_grasp_dis=0.1,
           contact_point_id=None, placement_radius=0.07):
    """Build an immutable-by-convention pool entry with centralized task config."""
    grasp_kwargs = {"pre_grasp_dis": float(pre_grasp_dis)}
    if contact_point_id is not None:
        grasp_kwargs["contact_point_id"] = int(contact_point_id)
    return {
        "asset": asset,
        "model_ids": tuple(model_ids),
        "rest_qpos": tuple(rest_qpos),
        "rotate_rand": bool(rotate_rand),
        "rotate_lim": tuple(rotate_lim),
        "grasp_strategy": grasp_strategy,
        "grasp_kwargs": grasp_kwargs,
        "placement_radius": float(placement_radius),
    }


# These variants appear in the native RoboTwin tasks. Their order defines the
# target cycle for even seeds.
SEEN_POOL = {
    "bottle": _entry(
        "001_bottle", (13,), rest_qpos=(0.707, 0.0, 0.0, 0.707),
        rotate_rand=False, rotate_lim=(0.0, 0.0, 0.0),
        grasp_strategy="bottle", placement_radius=0.065,
    ),
    "cup": _entry(
        "021_cup", (0,), rest_qpos=(0.5, 0.5, 0.5, 0.5),
        rotate_rand=False, rotate_lim=(0.0, 0.0, 0.0),
        grasp_strategy="cup", placement_radius=0.06,
    ),
    "shoe": _entry(
        "041_shoe", (8,), grasp_strategy="shoe", placement_radius=0.09,
    ),
    "mug": _entry(
        "039_mug", (0,), grasp_strategy="mug", pre_grasp_dis=0.05,
        placement_radius=0.07,
    ),
    "can": _entry(
        "071_can", (2,), rest_qpos=(0.5, 0.5, 0.5, 0.5),
        rotate_rand=False, rotate_lim=(0.0, 0.0, 0.0), placement_radius=0.045,
    ),
    "toy car": _entry("057_toycar", (5,), placement_radius=0.07),
    "phone": _entry(
        # Resting orientation for base1 in the native place_phone_stand task.
        "077_phone", (1,), rest_qpos=(0.5, 0.5, 0.5, 0.5),
        rotate_lim=(0.0, 0.7, 0.0), pre_grasp_dis=0.08,
        placement_radius=0.06,
    ),
    "soap": _entry("107_soap", (0,), placement_radius=0.055),
    "hamburger": _entry("006_hamburg", (0,), placement_radius=0.06),
    "bread": _entry("075_bread", (5,), placement_radius=0.07),
    "coffee box": _entry("113_coffee-box", (1,), placement_radius=0.065),
    "mouse": _entry("047_mouse", (2,), placement_radius=0.055),
}


def _production_apple_entry():
    """Canonical upright Apple with task-local, arm-symmetric top contacts."""
    return _entry(
        "035_apple",
        (1,),
        rest_qpos=(1.0, 0.0, 0.0, 0.0),
        rotate_rand=True,
        rotate_lim=(0.0, 0.0, pi),
        grasp_strategy="apple_top_down",
        pre_grasp_dis=0.08,
        placement_radius=0.055,
    )


# These categories are absent from the native RoboTwin tasks. Their order
# defines the target cycle for odd seeds.
UNSEEN_POOL = {
    "dumbbell": _entry("052_dumbbell", (0,), placement_radius=0.105),
    "apple": _production_apple_entry(),
    "wooden mallet": _entry("084_woodenmallet", (3,), placement_radius=0.10),
    "paintbrush": _entry(
        "093_brush-pen", (1,), contact_point_id=0, placement_radius=0.08,
    ),
}


def familiarity_for_seed(seed):
    """Alternate object familiarity on raw seed parity for exact 50/50 tried counts."""
    return FAMILIARITIES[int(seed) % len(FAMILIARITIES)]


def target_for_seed(seed, pool):
    """Return ``(noun, asset, model_id)`` using the per-group production schedule.

    ``seed // 2`` advances the schedule because adjacent raw seeds belong to different
    familiarity groups. Nouns cycle first; variants cycle only after a full noun cycle.
    """
    if not pool:
        raise ValueError("target pool is empty")
    nouns = tuple(pool)
    group_index = int(seed) // len(FAMILIARITIES)
    noun = nouns[group_index % len(nouns)]
    entry = pool[noun]
    model_ids = entry["model_ids"]
    if not model_ids:
        raise ValueError(f"{noun!r} has no locked model_ids")
    model_id = model_ids[(group_index // len(nouns)) % len(model_ids)]
    return noun, entry["asset"], model_id
