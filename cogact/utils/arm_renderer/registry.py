"""Registry mapping short arm names to URDF paths and joint layouts.

Unified gripper convention (adopted for all end-effector poses passed into this package):
    +z_local = gripper forward (direction the fingers extend toward the object)
    +y_local = gripper open/close (line between the two fingertips)
    +x_local = direction from the gripper toward its wrist-mounted camera

Each arm spec stores the URDF-native end-effector link name plus a 3x3 rotation
`ee_convention_R` mapping that link's local frame onto the unified frame above.
Callers only ever work with the unified frame; the conversion is internal.

A registered name is an arm *instance*, not a robot model. A bimanual rig needs two of them,
and a single-arm URDF supplies both by being registered twice under different names, since
every cache downstream (geometry, IK chain, oriented boxes) is keyed by the name. `arm_model_of`
takes an instance back to the model it is an instance of, which is what the per-robot tables --
pose anchors, gripper shapes, reach boxes -- are keyed by.
"""
import os
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

import numpy as np


def _default_root() -> Path:
    """Resolve the robot asset directory from the environment or package location.

    Returns:
        Path to the directory containing robot URDFs and meshes.
    """
    env = os.environ.get("COGACT_ARM_ASSETS_ROOT")
    if env:
        return Path(env)
    assets = os.environ.get("COGACT_ASSETS_DIR", str(Path(__file__).resolve().parents[3] / "assets"))
    return Path(assets) / "arm_urdfs"


ARM_ASSETS_ROOT = _default_root()

_IDENTITY_R = np.eye(3)


class RobotModel(str, Enum):
    """Registered robot models, using their config strings as values."""

    ALOHA_AGILEX = "aloha_agilex"
    FRANKA_PANDA = "franka_panda"
    ARX_X5 = "arx_x5"
    PIPER = "piper"
    UR5_WSG = "ur5_wsg"
    UNITREE_G1_GLORIA = "unitree_g1_gloria"
    AGIBOT_G1 = "agibot_g1"

    def __str__(self) -> str:
        return self.value


@dataclass
class ArmSpec:
    """Everything the package needs to know about one arm.

    urdf_rel: path to the URDF, relative to `ARM_ASSETS_ROOT`.
    arm_joints: the actuated joints, in the order every joint-angle array uses.
    gripper_joints / gripper_open / gripper_closed: the finger joints and their two end
        positions, which a gripper value in [0, 1] interpolates between. These are URDF joint
        values and must lie inside each joint's own declared limit. Whether the two jaws take
        the same sign or opposite ones is the URDF's business: most grippers already mirror
        their fingers through opposed joint axes, and mirroring the value on top of that
        drives both jaws the same way, sliding the hand sideways instead of opening it.
    extra_fixed_cfg: joints held at a value that is neither an arm joint nor a finger.
    finger_links: the links the fingertips sit on, which is what `measure_gripper_shape` reads
        the tool offset off. Empty means the children of `gripper_joints`, which is right for a
        hand whose jaws hang directly off their own joints and wrong for one driven through a
        linkage — Unitree G1's Gloria-M turns a single eccentric into two sliders through
        eight mimic joints, so its finger joint's child is the cam rather than a finger.
    base_link_name: the link an arm hangs off, which is what a pose places. A multi-arm URDF
        holds several, and only the subtree under this one belongs to this arm.
    shoulder_check_links: links to project when asking whether the shoulder is out of frame.
    ee_link_name / ee_convention_R: the URDF's own end-effector link, and the rotation taking
        its frame onto the unified gripper convention above.
    base_up_axis: which local axis of `base_link_name` points up when the arm stands level.
    joint_limit_overrides: {joint name: (lower, upper)} in radians, replacing what the URDF
        declares. For a limit the URDF narrowed for reasons that do not apply here -- a bound
        that keeps the arm above a table it is not standing on, say.
    """

    urdf_rel: str
    arm_joints: list[str]
    gripper_joints: list[str] = field(default_factory=list)
    gripper_open: list[float] = field(default_factory=list)
    gripper_closed: list[float] = field(default_factory=list)
    extra_fixed_cfg: dict = field(default_factory=dict)
    finger_links: list[str] = field(default_factory=list)
    base_link_name: str = ""
    shoulder_check_links: list[str] = field(default_factory=list)
    ee_link_name: str = ""
    ee_convention_R: np.ndarray = field(default_factory=lambda: _IDENTITY_R.copy())
    base_up_axis: tuple[float, float, float] = (0.0, 0.0, 1.0)
    joint_limit_overrides: dict = field(default_factory=dict)

    @property
    def urdf_path(self) -> Path:
        return ARM_ASSETS_ROOT / self.urdf_rel

    @property
    def n_arm_joints(self) -> int:
        return len(self.arm_joints)


_ALOHA_URDF = "aloha_agilex/urdf/arx5_description_isaac.urdf"

_UNITREE_G1_URDF = "unitree_g1_gloria/final.urdf"

# The Gloria-M's two jaws separate along its base link's +x and the wrist camera sits on its +y,
# so the unified frame is the URDF's turned a quarter about the shared forward axis. Which way
# the open/close axis points is free — a parallel gripper is unchanged by a half turn about its
# approach — and it is picked here to make +x the camera rather than the other way.
_UNITREE_G1_EE_R = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=np.float64)

# One eccentric joint drives both jaws through the mimic chains `ArmKinematics` resolves; its
# upper limit is the widest the hand goes (jaw centres 31 mm apart closed, 79 mm open).
_UNITREE_G1_ECCENTRIC_OPEN = 2.7637


_AGIBOT_G1_URDF = "agibot_g1/agibot_g1_with_omnipicker.urdf"

# The OmniPicker's own base frame is already the unified convention up to which way the two free
# axes point: its jaws separate along +y and the fingertips sit 10 cm out along +z. Its wrist
# camera looks down -x, so the frame is turned a half turn about the approach axis to put the
# camera on +x -- a turn that leaves a parallel jaw where it was.
_AGIBOT_G1_EE_R = np.diag([-1.0, -1.0, 1.0])


def _agibot_g1_arm(side: str) -> ArmSpec:
    """One of AgiBot G1's two 7-joint arms, from its torso mount out to the OmniPicker.

    Both arm bases hang off the torso lying on their side -- their own +y points at the floor --
    and the right one is turned a half turn from the left about that axis rather than mirrored
    onto it, which is why the pair does not share one mount rotation the way aloha's does.

    The fingertips are read off the last meshed link of each jaw rather than the child of the
    driven joint, since one eccentric joint drives both jaws through seven mimics. The `*4_Link`
    below each is the tip frame and carries no geometry, so the shape has to be measured on the
    link that does.
    """
    j = "l" if side == "left" else "r"
    return ArmSpec(
        urdf_rel=_AGIBOT_G1_URDF,
        arm_joints=[f"{side}_joint{i}" for i in range(1, 8)],
        gripper_joints=[f"{side}_gripper_joint"],
        gripper_open=[0.78],
        gripper_closed=[0.1],
        finger_links=[f"{side}_narrow3_Link", f"{side}_wide3_Link"],
        base_link_name=f"{side}_base_link",
        shoulder_check_links=[f"{side}_base_link", f"{side}_link1", f"{side}_link2"],
        ee_link_name=f"gripper_{j}_base_link",
        ee_convention_R=_AGIBOT_G1_EE_R.copy(),
        base_up_axis=(0.0, -1.0, 0.0),
    )


def _unitree_g1_arm(side: str) -> ArmSpec:
    """One of Unitree G1's two arms, from its torso mount down through the Gloria-M hand.

    The base is the `*_arm_base_link` the asset adds — torso-aligned, at the shoulder joint's
    origin — rather than `torso_link`, which both arms and the head share and whose subtree
    would therefore be all of them. The 16-degree mounting roll stays on the shoulder joint
    below it, so the arm is drawn leaning the way the real one does.
    """
    return ArmSpec(
        urdf_rel=_UNITREE_G1_URDF,
        arm_joints=[f"{side}_{j}_joint" for j in
                    ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
                     "wrist_roll", "wrist_pitch", "wrist_yaw")],
        gripper_joints=[f"{side}_eccentric_joint"],
        gripper_open=[_UNITREE_G1_ECCENTRIC_OPEN],
        gripper_closed=[0.0],
        finger_links=[f"{side}_left_slider", f"{side}_right_slider"],
        base_link_name=f"{side}_arm_base_link",
        shoulder_check_links=[f"{side}_shoulder_pitch_link", f"{side}_shoulder_roll_link",
                              f"{side}_shoulder_yaw_link"],
        ee_link_name=f"{side}_gripper_base",
        ee_convention_R=_UNITREE_G1_EE_R.copy(),
    )


ARM_SPECS: dict[str, ArmSpec] = {
    "franka_panda": ArmSpec(
        urdf_rel="franka_panda/panda.urdf",
        arm_joints=[f"panda_joint{i}" for i in range(1, 8)],
        gripper_joints=["panda_finger_joint1", "panda_finger_joint2"],
        gripper_open=[0.04, 0.04],
        gripper_closed=[0.0, 0.0],
        base_link_name="panda_link0",
        shoulder_check_links=["panda_link0", "panda_link1", "panda_link2"],
        ee_link_name="panda_hand",
        ee_convention_R=_IDENTITY_R.copy(),
    ),
    "arx_x5": ArmSpec(
        urdf_rel="arx_x5/X5A.urdf",
        arm_joints=[f"joint{i}" for i in range(1, 7)],
        gripper_joints=["joint7", "joint8"],
        gripper_open=[0.044, 0.044],
        gripper_closed=[0.0, 0.0],
        base_link_name="base_link",
        shoulder_check_links=["base_link", "link1", "link2"],
        ee_link_name="link6",
        ee_convention_R=np.array([[0, 0, 1], [0, -1, 0], [1, 0, 0]], dtype=np.float64),
    ),
    "piper": ArmSpec(
        urdf_rel="piper/piper.urdf",
        arm_joints=[f"joint{i}" for i in range(1, 7)],
        gripper_joints=["joint7", "joint8"],
        gripper_open=[0.035, 0.035],
        gripper_closed=[0.0, 0.0],
        base_link_name="base_link",
        shoulder_check_links=["base_link", "link1", "link2"],
        ee_link_name="link6",
        ee_convention_R=np.array([[-1, 0, 0], [0, -1, 0], [0, 0, 1]], dtype=np.float64),
    ),
    "ur5_wsg": ArmSpec(
        urdf_rel="ur5_wsg/ur5_wsg_gripper.urdf",
        arm_joints=[
            "shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
            "wrist_1_joint", "wrist_2_joint", "wrist_3_joint",
        ],
        gripper_joints=["base_joint_gripper_left", "base_joint_gripper_right"],
        gripper_open=[-0.055, 0.055],
        gripper_closed=[-0.0027, 0.0027],
        base_link_name="base_link",
        shoulder_check_links=["base_link", "shoulder_link", "upper_arm_link"],
        ee_link_name="wsg_50_base_link",
        ee_convention_R=np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=np.float64),
        # Use the hardware's +/-360-degree wrist range for shoulder-mounted sampling.
        joint_limit_overrides={"wrist_1_joint": (-2.0 * np.pi, 2.0 * np.pi)},
    ),
    "aloha_agilex_left": ArmSpec(
        urdf_rel=_ALOHA_URDF,
        arm_joints=[f"fl_joint{i}" for i in range(1, 7)],
        gripper_joints=["fl_joint7", "fl_joint8"],
        gripper_open=[0.035, 0.035],
        gripper_closed=[0.0, 0.0],
        base_link_name="fl_base_link",
        shoulder_check_links=["fl_base_link", "fl_link1", "fl_link2"],
        ee_link_name="fl_link6",
        ee_convention_R=np.array([[0, 0, 1], [0, -1, 0], [1, 0, 0]], dtype=np.float64),
    ),
    "aloha_agilex_right": ArmSpec(
        urdf_rel=_ALOHA_URDF,
        arm_joints=[f"fr_joint{i}" for i in range(1, 7)],
        gripper_joints=["fr_joint7", "fr_joint8"],
        gripper_open=[0.035, 0.035],
        gripper_closed=[0.0, 0.0],
        base_link_name="fr_base_link",
        shoulder_check_links=["fr_base_link", "fr_link1", "fr_link2"],
        ee_link_name="fr_link6",
        ee_convention_R=np.array([[0, 0, 1], [0, -1, 0], [1, 0, 0]], dtype=np.float64),
    ),
    "unitree_g1_gloria_left": _unitree_g1_arm("left"),
    "unitree_g1_gloria_right": _unitree_g1_arm("right"),
    "agibot_g1_left": _agibot_g1_arm("left"),
    "agibot_g1_right": _agibot_g1_arm("right"),
}


def list_arm_models() -> list[str]:
    """Every registered arm's short name."""
    return list(ARM_SPECS.keys())


def get_arm_spec(name: str) -> ArmSpec:
    """The spec for `name`, checking that its URDF is actually on disk."""
    if name not in ARM_SPECS:
        raise KeyError(f"Unknown arm model {name!r}. Known: {list(ARM_SPECS)}")
    spec = ARM_SPECS[name]
    assert spec.urdf_path.exists(), f"URDF not found: {spec.urdf_path}"
    return spec


# ---- robot models and their arm instances --------------------------------------------

# Which robot each registered arm instance belongs to. Multi-arm URDFs register both sides;
# single-arm URDFs get a second instance on demand from `arm_instance_pair`.
_INSTANCE_MODEL: dict[str, RobotModel] = {
    "aloha_agilex_left": RobotModel.ALOHA_AGILEX,
    "aloha_agilex_right": RobotModel.ALOHA_AGILEX,
    "unitree_g1_gloria_left": RobotModel.UNITREE_G1_GLORIA,
    "unitree_g1_gloria_right": RobotModel.UNITREE_G1_GLORIA,
    "agibot_g1_left": RobotModel.AGIBOT_G1,
    "agibot_g1_right": RobotModel.AGIBOT_G1,
    "franka_panda": RobotModel.FRANKA_PANDA,
    "arx_x5": RobotModel.ARX_X5,
    "piper": RobotModel.PIPER,
    "ur5_wsg": RobotModel.UR5_WSG,
}

# The arm instances a bimanual rig of each model is built from. A model absent here has its
# pair created as two aliases of its single-arm spec.
_MODEL_PAIR: dict[RobotModel, tuple[str, str]] = {
    RobotModel.ALOHA_AGILEX: ("aloha_agilex_left", "aloha_agilex_right"),
    RobotModel.UNITREE_G1_GLORIA: ("unitree_g1_gloria_left", "unitree_g1_gloria_right"),
    RobotModel.AGIBOT_G1: ("agibot_g1_left", "agibot_g1_right"),
}

ROBOT_MODELS: tuple[RobotModel, ...] = tuple(RobotModel)


def arm_model_of(name: str | RobotModel) -> RobotModel:
    """The robot model `name` is an arm of, or `name` itself if it already is one.

    The per-robot tables — pose anchors, gripper shapes, reach boxes — are keyed by model, while
    everything that touches geometry is keyed by instance, so this is the bridge between them.
    """
    if isinstance(name, RobotModel):
        return name
    try:
        return RobotModel(name)
    except ValueError:
        pass
    assert name in _INSTANCE_MODEL, (
        f"unknown arm instance {name!r}; known: {sorted(_INSTANCE_MODEL)} "
        f"and the models {sorted(model.value for model in RobotModel)}"
    )
    return _INSTANCE_MODEL[name]


def register_arm_instance(name: str, model: str | RobotModel) -> str:
    """Register `model`'s spec a second time under `name`, so one URDF can supply two arms.

    The two instances share an `ArmSpec` — same URDF, same joints, same base link — and differ
    only in the name every cache downstream is keyed by, which is what lets them hold separate
    geometry, IK chains and poses. Idempotent.
    """
    model_name = arm_model_of(model).value
    assert model_name in ARM_SPECS, (
        f"unknown arm model {model_name!r}; known: {sorted(ARM_SPECS)}"
    )
    if name in ARM_SPECS:
        assert ARM_SPECS[name] is ARM_SPECS[model_name], (
            f"{name!r} is already registered as a different arm than {model_name!r}"
        )
        return name
    ARM_SPECS[name] = ARM_SPECS[model_name]
    _INSTANCE_MODEL[name] = arm_model_of(model_name)
    return name


def arm_instance_pair(model: str | RobotModel) -> tuple[str, str]:
    """(left, right) arm instances making up a bimanual rig of `model`.

    A model that ships both arms in one URDF returns the two it already has; a single-arm one
    gets `<model>__left` and `<model>__right` registered as aliases of its spec. The two arms
    are not mirrored — a bimanual rig is two same-handed arms bolted side by side, and reaching
    across the midline is done by mirroring the target pose, not the robot.
    """
    robot_model = arm_model_of(model)
    if robot_model in _MODEL_PAIR:
        return _MODEL_PAIR[robot_model]
    model_name = robot_model.value
    assert model_name in ARM_SPECS, (
        f"unknown arm model {model_name!r}; known: {sorted(ARM_SPECS)}"
    )
    return (register_arm_instance(f"{model_name}__left", robot_model),
            register_arm_instance(f"{model_name}__right", robot_model))
