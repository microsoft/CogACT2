"""Per-leaf facts for the unified processed_v2.0 / v3.0 corpus."""

# fmt: off

UNIFIED_V2_DEFAULTS = {
    "action_source": "state_next",
    "clean_only": False,
    "instruction_pick": "random",
    "status": "ok",
    "calibration": "none",
}

# Keys that are FACTS about a leaf and therefore travel from this table into the
# dataset constructor. Anything else in a spec entry (status/calibration/notes)
# is bookkeeping and is not passed on.
SPEC_FACT_KEYS = (
    "fps", "cameras", "camera_feature_types", "clean_only",
    "action_source", "instruction_pick",
)

UNIFIED_V2_SPECS = {
    # TODO: `cameras` currently picks a subset; which camera is the reference and
    # how to use the rest is still open. `camera_feature_types` lists them all.
    # RoboTwin2.0 -- simulation, bimanual, 5 embodiments. `leftcam`/`rightcam` are
    # WRIST cameras (the optical centre travels with the arm, 7-14 cm to a gripper).
    # The 4th camera is `frontcam` on aloha-agilex and `thirdview` elsewhere.
    "RoboTwin2.0/aloha-agilex": {
        "path": "RoboTwin2.0/aloha-agilex", "fps": 30,
        "calibration": "full", "clean_only": True,
        "cameras": ["headcam", "leftcam", "rightcam", "frontcam"],
        "camera_feature_types": {
            "headcam": "IMAGE_HEAD", "leftcam": "IMAGE_LEFT",
            "rightcam": "IMAGE_RIGHT", "frontcam": "IMAGE_EXTRA_0",
        },
    },
    "RoboTwin2.0/arx-x5": {
        "path": "RoboTwin2.0/arx-x5", "fps": 30,
        "calibration": "full", "clean_only": True,
        "cameras": ["headcam", "leftcam", "rightcam", "thirdview"],
        "camera_feature_types": {
            "headcam": "IMAGE_HEAD", "leftcam": "IMAGE_LEFT",
            "rightcam": "IMAGE_RIGHT", "thirdview": "IMAGE_EXTRA_0",
        },
    },
    "RoboTwin2.0/franka": {
        "path": "RoboTwin2.0/franka", "fps": 25,
        "calibration": "full", "clean_only": True,
        "cameras": ["headcam", "leftcam", "rightcam", "thirdview"],
        "camera_feature_types": {
            "headcam": "IMAGE_HEAD", "leftcam": "IMAGE_LEFT",
            "rightcam": "IMAGE_RIGHT", "thirdview": "IMAGE_EXTRA_0",
        },
    },
    "RoboTwin2.0/piper": {
        "path": "RoboTwin2.0/piper", "fps": 30,
        "calibration": "full", "clean_only": True,
        "cameras": ["headcam", "leftcam", "rightcam", "thirdview"],
        "camera_feature_types": {
            "headcam": "IMAGE_HEAD", "leftcam": "IMAGE_LEFT",
            "rightcam": "IMAGE_RIGHT", "thirdview": "IMAGE_EXTRA_0",
        },
    },
    "RoboTwin2.0/ur5": {
        "path": "RoboTwin2.0/ur5", "fps": 30,
        "calibration": "full", "clean_only": True,
        "cameras": ["headcam", "leftcam", "rightcam", "thirdview"],
        "camera_feature_types": {
            "headcam": "IMAGE_HEAD", "leftcam": "IMAGE_LEFT",
            "rightcam": "IMAGE_RIGHT", "thirdview": "IMAGE_EXTRA_0",
        },
    },

    # ------------------------------------------------------------------ #
    # AgiBotWorld2026 -- real, bimanual. instruction pool's 2nd entry is a
    # scene label, not a phrasing of the task.
    # ------------------------------------------------------------------ #
    "AgiBotWorld2026": {
        "path": "AgiBotWorld2026", "fps": 30,
        "calibration": "full", "instruction_pick": "first",
        "cameras": ["top_head", "hand_left", "hand_right"],
        "camera_feature_types": {
            "top_head": "IMAGE_HEAD", "hand_left": "IMAGE_LEFT",
            "hand_right": "IMAGE_RIGHT",
        },
    },
    "AgiBotWorldBeta/gripper": {
        "path": "AgiBotWorldBeta/gripper", "fps": 30,
        "calibration": "partial", "instruction_pick": "first",
        "cameras": ["head_color", "hand_left", "hand_right"],
        "camera_feature_types": {
            "head_color": "IMAGE_HEAD", "hand_left": "IMAGE_LEFT",
            "hand_right": "IMAGE_RIGHT",
        },
    },

    # ------------------------------------------------------------------ #
    # InternData-A1 / M1
    # ------------------------------------------------------------------ #
    "InternData-A1/franka": {
        "path": "InternData-A1/franka", "fps": 30, "calibration": "full",
        "cameras": ["head", "hand"],
        "camera_feature_types": {"head": "IMAGE_HEAD", "hand": "IMAGE_LEFT"},
    },
    "InternData-A1/genie1": {
        "path": "InternData-A1/genie1", "fps": 30, "calibration": "full",
        "cameras": ["head", "hand_left", "hand_right"],
        "camera_feature_types": {
            "head": "IMAGE_HEAD", "hand_left": "IMAGE_LEFT",
            "hand_right": "IMAGE_RIGHT",
        },
    },
    "InternData-A1/lift2": {
        "path": "InternData-A1/lift2", "fps": 30, "calibration": "full",
        "cameras": ["head", "hand_left", "hand_right"],
        "camera_feature_types": {
            "head": "IMAGE_HEAD", "hand_left": "IMAGE_LEFT",
            "hand_right": "IMAGE_RIGHT",
        },
    },
    "InternData-A1/split_aloha": {
        "path": "InternData-A1/split_aloha", "fps": 30, "calibration": "full",
        "cameras": ["head", "hand_left", "hand_right"],
        "camera_feature_types": {
            "head": "IMAGE_HEAD", "hand_left": "IMAGE_LEFT",
            "hand_right": "IMAGE_RIGHT",
        },
    },
    "InternData-M1/agilex": {
        "path": "InternData-M1/agilex", "fps": 30, "calibration": "none",
        "cameras": ["top", "left", "right"],
        "camera_feature_types": {
            "top": "IMAGE_HEAD", "left": "IMAGE_LEFT", "right": "IMAGE_RIGHT",
        },
    },
    # `ego` stores a NaN extrinsic -- caught per frame by validate_extrinsics.
    "InternData-M1/franka": {
        "path": "InternData-M1/franka", "fps": 30, "calibration": "partial",
        "cameras": ["base", "ego"],
        "camera_feature_types": {
            "base": "IMAGE_HEAD", "ego": "IMAGE_LEFT", "base_2": "IMAGE_EXTRA_0",
        },
    },
    "InternData-M1/robotiq": {
        "path": "InternData-M1/robotiq", "fps": 30, "calibration": "partial",
        "cameras": ["base", "ego"],
        "camera_feature_types": {
            "base": "IMAGE_HEAD", "ego": "IMAGE_LEFT", "base_2": "IMAGE_EXTRA_0",
        },
    },

    # ------------------------------------------------------------------ #
    # RoboMIND -- `franka_3rgb`/`franka_2rgb`/`franka_fr3_dual` have NO wrist
    # camera; left/right there are scene cameras (verified by geometry).
    # ------------------------------------------------------------------ #
    "RoboMIND/agilex": {
        "path": "RoboMIND/agilex", "fps": 30, "calibration": "none",
        "cameras": ["front", "left_wrist", "right_wrist"],
        "camera_feature_types": {
            "front": "IMAGE_HEAD", "left_wrist": "IMAGE_LEFT",
            "right_wrist": "IMAGE_RIGHT",
        },
    },
    "RoboMIND/franka_1rgb": {
        "path": "RoboMIND/franka_1rgb", "fps": 30, "calibration": "none",
        "cameras": ["top"],
        "camera_feature_types": {"top": "IMAGE_HEAD"},
    },
    "RoboMIND/franka_2rgb": {
        "path": "RoboMIND/franka_2rgb", "fps": 30, "calibration": "full",
        "cameras": ["left"],
        "camera_feature_types": {
            "left": "IMAGE_HEAD", "right": "IMAGE_HEAD",
        },
    },
    "RoboMIND/franka_3rgb": {
        "path": "RoboMIND/franka_3rgb", "fps": 30, "calibration": "full",
        "cameras": ["right"],
        "camera_feature_types": {
            "top": "IMAGE_HEAD", "left": "IMAGE_HEAD", "right": "IMAGE_HEAD",
        },
    },
    "RoboMIND/franka_fr3_dual": {
        "path": "RoboMIND/franka_fr3_dual", "fps": 30, "calibration": "full",
        "cameras": ["top"],
        "camera_feature_types": {
            "top": "IMAGE_HEAD", "front": "IMAGE_HEAD",
            "left": "IMAGE_HEAD", "right": "IMAGE_HEAD",
        },
    },
    "RoboMIND/sim_franka": {
        "path": "RoboMIND/sim_franka", "fps": 10, "calibration": "none",
        "cameras": ["left_external", "handeye"],
        "camera_feature_types": {
            "front_external": "IMAGE_HEAD", "handeye": "IMAGE_LEFT",
            "left_external": "IMAGE_HEAD", "right_external": "IMAGE_HEAD",
        },
    },
    "RoboMIND/ur5": {
        "path": "RoboMIND/ur5", "fps": 30, "calibration": "none",
        "cameras": ["top"],
        "camera_feature_types": {"top": "IMAGE_HEAD"},
    },

    # ------------------------------------------------------------------ #
    # RoboMIND2.0 -- `left`/`right` here are THIRD-PERSON cameras; the wrist
    # cameras are `wrist_left`/`wrist_right`. franka_part{1,2,3} store an
    # all-zero extrinsic on the wrist cams.
    # ------------------------------------------------------------------ #
    "RoboMIND2.0/agilex": {
        "path": "RoboMIND2.0/agilex", "fps": 30, "calibration": "none",
        "cameras": ["front", "left", "right"],
        "camera_feature_types": {
            "front": "IMAGE_HEAD", "left": "IMAGE_LEFT", "right": "IMAGE_RIGHT",
        },
    },
    "RoboMIND2.0/ark": {
        "path": "RoboMIND2.0/ark", "fps": 30, "status": "pending",
        "calibration": "none",
        "cameras": ["top", "left", "right"],
        "camera_feature_types": {
            "top": "IMAGE_HEAD", "left": "IMAGE_LEFT", "right": "IMAGE_RIGHT",
        },
    },
    "RoboMIND2.0/franka_part1": {
        "path": "RoboMIND2.0/franka_part1", "fps": 30, "calibration": "partial",
        "cameras": ["top", "wrist_left", "wrist_right"],
        "camera_feature_types": {
            "front": "IMAGE_HEAD", "top": "IMAGE_HEAD", "left": "IMAGE_HEAD",
            "right": "IMAGE_HEAD", "wrist_left": "IMAGE_LEFT",
            "wrist_right": "IMAGE_RIGHT",
        },
    },
    "RoboMIND2.0/franka_part1_4cam": {
        "path": "RoboMIND2.0/franka_part1_4cam", "fps": 30, "calibration": "full",
        "cameras": ["top"],
        "camera_feature_types": {
            "front": "IMAGE_HEAD", "top": "IMAGE_HEAD",
            "left": "IMAGE_HEAD", "right": "IMAGE_HEAD",
        },
    },
    "RoboMIND2.0/franka_part2": {
        "path": "RoboMIND2.0/franka_part2", "fps": 30, "calibration": "mixed",
        "cameras": ["top", "wrist_left", "wrist_right"],
        "camera_feature_types": {
            "front": "IMAGE_HEAD", "top": "IMAGE_HEAD", "left": "IMAGE_HEAD",
            "right": "IMAGE_HEAD", "wrist_left": "IMAGE_LEFT",
            "wrist_right": "IMAGE_RIGHT",
        },
    },
    "RoboMIND2.0/franka_part3": {
        "path": "RoboMIND2.0/franka_part3", "fps": 30, "calibration": "mixed",
        "cameras": ["top", "wrist_left", "wrist_right"],
        "camera_feature_types": {
            "front": "IMAGE_HEAD", "top": "IMAGE_HEAD", "left": "IMAGE_HEAD",
            "right": "IMAGE_HEAD", "wrist_left": "IMAGE_LEFT",
            "wrist_right": "IMAGE_RIGHT",
        },
    },
    "RoboMIND2.0/franka_part4": {
        "path": "RoboMIND2.0/franka_part4", "fps": 30, "calibration": "mixed",
        "cameras": ["top", "wrist_left", "wrist_right"],
        "camera_feature_types": {
            "front": "IMAGE_HEAD", "top": "IMAGE_HEAD", "left": "IMAGE_HEAD",
            "right": "IMAGE_HEAD", "wrist_left": "IMAGE_LEFT",
            "wrist_right": "IMAGE_RIGHT",
        },
    },
    "RoboMIND2.0/franka_part5": {
        "path": "RoboMIND2.0/franka_part5", "fps": 30, "calibration": "partial",
        "cameras": ["top", "wrist_left", "wrist_right"],
        "camera_feature_types": {
            "front": "IMAGE_HEAD", "top": "IMAGE_HEAD", "left": "IMAGE_HEAD",
            "right": "IMAGE_HEAD", "wrist_left": "IMAGE_LEFT",
            "wrist_right": "IMAGE_RIGHT",
        },
    },
    "RoboMIND2.0/franka_part2_4cam": {
        "path": "RoboMIND2.0/franka_part2_4cam", "fps": 30, "calibration": "full",
        "cameras": ["top"],
        "camera_feature_types": {
            "front": "IMAGE_HEAD", "top": "IMAGE_HEAD",
            "left": "IMAGE_HEAD", "right": "IMAGE_HEAD",
        },
    },
    "RoboMIND2.0/franka_part3_4cam": {
        "path": "RoboMIND2.0/franka_part3_4cam", "fps": 30, "calibration": "full",
        "cameras": ["top"],
        "camera_feature_types": {
            "front": "IMAGE_HEAD", "top": "IMAGE_HEAD",
            "left": "IMAGE_HEAD", "right": "IMAGE_HEAD",
        },
    },
    "RoboMIND2.0/franka_part4_4cam": {
        "path": "RoboMIND2.0/franka_part4_4cam", "fps": 30, "calibration": "full",
        "cameras": ["top"],
        "camera_feature_types": {
            "front": "IMAGE_HEAD", "top": "IMAGE_HEAD",
            "left": "IMAGE_HEAD", "right": "IMAGE_HEAD",
        },
    },
    "RoboMIND2.0/franka_part5_4cam": {
        "path": "RoboMIND2.0/franka_part5_4cam", "fps": 30, "calibration": "full",
        "cameras": ["top"],
        "camera_feature_types": {
            "front": "IMAGE_HEAD", "top": "IMAGE_HEAD",
            "left": "IMAGE_HEAD", "right": "IMAGE_HEAD",
        },
    },
    "RoboMIND2.0/franka_sim": {
        "path": "RoboMIND2.0/franka_sim", "fps": 30, "calibration": "none",
        "cameras": ["top", "wrist_left", "wrist_right"],
        "camera_feature_types": {
            "front": "IMAGE_HEAD", "top": "IMAGE_HEAD", "left": "IMAGE_HEAD",
            "right": "IMAGE_HEAD", "wrist_left": "IMAGE_LEFT",
            "wrist_right": "IMAGE_RIGHT",
        },
    },
    "RoboMIND2.0/ur5": {
        "path": "RoboMIND2.0/ur5", "fps": 30, "status": "pending",
        "calibration": "none",
        "cameras": ["top", "wrist_left", "wrist_right"],
        "camera_feature_types": {
            "front": "IMAGE_HEAD", "top": "IMAGE_HEAD", "left": "IMAGE_HEAD",
            "right": "IMAGE_HEAD", "wrist_left": "IMAGE_LEFT",
            "wrist_right": "IMAGE_RIGHT",
        },
    },
    "RoboMIND2.0/ur5_ridfix": {
        "path": "RoboMIND2.0/ur5_ridfix", "fps": 30, "status": "pending",
        "calibration": "none",
        "cameras": ["top", "wrist_left", "wrist_right"],
        "camera_feature_types": {
            "front": "IMAGE_HEAD", "top": "IMAGE_HEAD", "left": "IMAGE_HEAD",
            "right": "IMAGE_HEAD", "wrist_left": "IMAGE_LEFT",
            "wrist_right": "IMAGE_RIGHT",
        },
    },

    # ------------------------------------------------------------------ #
    # RoboChallenge -- real. `main` on franka is aimed low at the table, so a
    # low in-frame ratio there is framing, not bad calibration.
    # ------------------------------------------------------------------ #
    "RoboChallenge/aloha": {
        "path": "RoboChallenge/aloha", "fps": 30, "calibration": "full",
        "cameras": ["global", "wrist_left", "wrist_right"],
        "camera_feature_types": {
            "global": "IMAGE_HEAD", "wrist_left": "IMAGE_LEFT",
            "wrist_right": "IMAGE_RIGHT",
        },
    },
    "RoboChallenge/arx5": {
        "path": "RoboChallenge/arx5", "fps": 30, "calibration": "full",
        "cameras": ["global", "wrist"],
        "camera_feature_types": {
            "global": "IMAGE_HEAD", "wrist": "IMAGE_LEFT", "right": "IMAGE_HEAD",
        },
    },
    "RoboChallenge/franka": {
        "path": "RoboChallenge/franka", "fps": 30, "calibration": "full",
        "cameras": ["main", "wrist"],
        "camera_feature_types": {
            "main": "IMAGE_HEAD", "wrist": "IMAGE_LEFT", "side": "IMAGE_HEAD",
        },
    },
    "RoboChallenge/ur5": {
        "path": "RoboChallenge/ur5", "fps": 30, "calibration": "full",
        "cameras": ["global", "wrist"],
        "camera_feature_types": {"global": "IMAGE_HEAD", "wrist": "IMAGE_LEFT"},
    },

    # ------------------------------------------------------------------ #
    # DROID -- the "instructions" are taxonomy labels rather than natural
    # language. That is a data property, not something the loader can fix.
    # ------------------------------------------------------------------ #
    "DROID": {
        "path": "DROID", "fps": 15, "calibration": "full",
        "cameras": ["exterior_1", "wrist"],
        "camera_feature_types": {
            "exterior_1": "IMAGE_HEAD", "wrist": "IMAGE_LEFT",
            "exterior_2": "IMAGE_HEAD",
        },
    },
    "DROID_success": {
        "path": "DROID_success", "fps": 15, "calibration": "full",
        "cameras": ["exterior_1", "wrist"],
        "camera_feature_types": {
            "exterior_1": "IMAGE_HEAD", "wrist": "IMAGE_LEFT",
            "exterior_2": "IMAGE_HEAD",
        },
    },

    # ------------------------------------------------------------------ #
    # CALVIN -- one h5 holds dozens of windows; `start_frame` is large and
    # non-zero (the first window starts at frame 9036 of 9415).
    # ------------------------------------------------------------------ #
    "CALVIN": {
        "path": "CALVIN", "fps": 25, "calibration": "full",
        "cameras": ["static", "gripper"],
        "camera_feature_types": {"static": "IMAGE_HEAD", "gripper": "IMAGE_LEFT"},
    },

    "RoboCasa365": {
        "path": "RoboCasa365", "fps": 20, "calibration": "partial",
        "cameras": ["agentview_left", "eye_in_hand"],
        "camera_feature_types": {
            "agentview_left": "IMAGE_HEAD", "eye_in_hand": "IMAGE_LEFT",
            "agentview_right": "IMAGE_HEAD",
        },
    },

    # ------------------------------------------------------------------ #
    # pending: layout does not match the unified spec yet.
    # ------------------------------------------------------------------ #
    "Libero": {
        "path": "Libero", "fps": 25, "status": "pending", "calibration": "full",
        "cameras": ["agentview", "eye_in_hand"],
        "camera_feature_types": {
            "agentview": "IMAGE_HEAD", "eye_in_hand": "IMAGE_LEFT",
        },
    },
    # Stores only pose_delta on the action side -> must stay on state_next.
    "SimplerEnv__Bridge": {
        "path": "SimplerEnv__Bridge", "fps": 5, "status": "pending",
        "calibration": "none",
        "cameras": ["exterior"],
        "camera_feature_types": {"exterior": "IMAGE_HEAD"},
    },
}

# fmt: on


# Family groupings for the aggregate mixtures. A leaf belongs to the family its
# path starts with; leaves not listed here are only reachable individually or
# through ``unified_v2_all``.
UNIFIED_V2_FAMILIES = {
    "robotwin": ["RoboTwin2.0/"],
    "agibot": ["AgiBotWorld2026", "AgiBotWorldBeta/"],
    "interndata": ["InternData-A1/", "InternData-M1/"],
    "robomind": ["RoboMIND/"],
    "robomind2": ["RoboMIND2.0/"],
    "robochallenge": ["RoboChallenge/"],
    "droid": ["DROID"],
    "calvin": ["CALVIN"],
    "robocasa": ["RoboCasa365"],
}

# Leaves that are rendered rather than recorded. Used by the sim/real mixtures.
UNIFIED_V2_SIM_PREFIXES = (
    "RoboTwin2.0/", "RoboCasa365", "CALVIN", "Libero", "SimplerEnv__Bridge",
    "RoboMIND/sim_franka", "RoboMIND2.0/franka_sim",
)

# A handful of small leaves for smoke tests.
UNIFIED_V2_SMOKE = ["RoboTwin2.0/aloha-agilex"]

ROBOT_V1 = [
    ("AgiBotWorld2026", 1.0),
    ("InternData-A1/franka", 1.0),
    ("InternData-A1/genie1", 1.0),
    ("InternData-A1/lift2", 1.0),
    ("InternData-A1/split_aloha", 1.0),
    ("InternData-M1/franka", 1.0),
    ("InternData-M1/robotiq", 1.0),
    ("RoboMIND/franka_2rgb", 1.0),
    ("RoboMIND/franka_3rgb", 1.0),
    ("RoboMIND/franka_fr3_dual", 1.0),
    # ("RoboMIND2.0/franka_part1", 1.0),
    # ("RoboMIND2.0/franka_part1_4cam", 1.0),
    # ("RoboMIND2.0/franka_part2", 1.0),
    # ("RoboMIND2.0/franka_part3", 1.0),
    # ("RoboMIND2.0/franka_part4", 1.0),
    # ("RoboMIND2.0/franka_part5", 1.0),
    # ("RoboMIND2.0/franka_part2_4cam", 1.0),
    # ("RoboMIND2.0/franka_part3_4cam", 1.0),
    # ("RoboMIND2.0/franka_part4_4cam", 1.0),
    # ("RoboMIND2.0/franka_part5_4cam", 1.0),
    ("RoboChallenge/aloha", 1.0),
    ("RoboChallenge/arx5", 1.0),
    ("RoboChallenge/franka", 1.0),
    ("RoboChallenge/ur5", 1.0),
    # ("DROID_success", 2.0),
    ("RoboCasa365", 1.0),
    ("AgiBotWorldBeta/gripper", 1.0),
]


def spec(name):
    """One leaf's spec with defaults filled in. Raises on an unknown name."""
    if name not in UNIFIED_V2_SPECS:
        raise KeyError(
            f"unknown unified_v2 leaf {name!r}; known: {sorted(UNIFIED_V2_SPECS)}"
        )
    out = dict(UNIFIED_V2_DEFAULTS)
    out.update(UNIFIED_V2_SPECS[name])
    out.setdefault("path", name)
    return out


def leaf_names(status="ok"):
    """Leaf names filtered by status (``None`` for all), in table order."""
    return [n for n in UNIFIED_V2_SPECS if status is None or spec(n)["status"] == status]


def mixture_entry(name, weight=1.0):
    """One ``DATASETS_NAMED_MIXTURES`` entry for a leaf."""
    s = spec(name)
    entry = {
        "dataset_class": "UnifiedV2EpisodicDataset",
        "dataset_folder": s["path"],
        "weight": weight,
        "metadata_file": "",
        "spec_name": name,
    }
    entry.update({k: s[k] for k in SPEC_FACT_KEYS if k in s})
    return entry


def _is_sim(name):
    return name.startswith(UNIFIED_V2_SIM_PREFIXES)


def unified_v2_mixture_entries():
    """All generated ``unified_v2*`` named mixtures.

    Names avoid ``,`` and ``:`` because ``parse_dataset_name_and_weight`` splits
    ``data_mix`` on both.
    """
    ok = leaf_names("ok")
    mixes = {}

    # One mixture per leaf: unified_v2__<path with / -> __>
    for name in ok:
        mixes["unified_v2__" + name.replace("/", "__")] = [mixture_entry(name)]

    mixes["unified_v2_all"] = [mixture_entry(n) for n in ok]
    mixes["unified_v2_sim"] = [mixture_entry(n) for n in ok if _is_sim(n)]
    mixes["unified_v2_real"] = [mixture_entry(n) for n in ok if not _is_sim(n)]
    mixes["robot_v1"] = [mixture_entry(name, weight) for name, weight in ROBOT_V1]

    for family, prefixes in UNIFIED_V2_FAMILIES.items():
        members = [n for n in ok if n.startswith(tuple(prefixes))]
        # RoboMIND2.0 also matches the "RoboMIND/" prefix test only if we are
        # careless -- the prefixes above end in "/" precisely to avoid that.
        if members:
            mixes[f"unified_v2_{family}"] = [mixture_entry(n) for n in members]

    smoke = [n for n in UNIFIED_V2_SMOKE if n in UNIFIED_V2_SPECS]
    if smoke:
        mixes["unified_v2_smoke"] = [mixture_entry(n) for n in smoke]
    return mixes
