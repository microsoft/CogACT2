"""Sample gripper poses around dataset-derived position/rotation anchors.

Draw anchors by their recorded cluster weights, then jitter translation and rotation.
Assets are read from `ANCHOR_ROOT/<dataset>/<arm>/k<K>.npz`; `ANCHOR_ROOT` uses
`COGACT_ASSETS_DIR` when set.
"""
from __future__ import annotations

import functools
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .pose import SAGITTAL_MIRROR
from .registry import RobotModel, arm_instance_pair, arm_model_of

ANCHOR_ROOT = Path(os.environ.get(
    "COGACT_ASSETS_DIR", str(Path(__file__).resolve().parents[3] / "assets")
)) / "init_pose_anchors"

# Anchor asset directories keyed by robot model. Each file pools both arms in the
# canonical left-arm frame; right-arm sampling reflects those poses across y = 0.
ANCHOR_ARMS: dict[RobotModel, str] = {
    RobotModel.ALOHA_AGILEX: "aloha_agilex",
    RobotModel.FRANKA_PANDA: "franka_panda",
    RobotModel.ARX_X5: "arx_x5",
    RobotModel.PIPER: "piper",
    RobotModel.UR5_WSG: "ur5_wsg",
    RobotModel.AGIBOT_G1: "agibot_g1",
    RobotModel.UNITREE_G1_GLORIA: "unitree_g1_gloria",
}

DEFAULT_ANCHOR_DATASET = "multisource_fk_v1"
DEFAULT_ANCHOR_K = 131072
DEFAULT_ANCHOR_JITTER_M = 0.03
DEFAULT_ANCHOR_JITTER_DEG = 5.0


@dataclass(frozen=True)
class PoseAnchors:
    """`k` gripper poses clustered out of a dataset, plus how the robot they came from stands.

    The poses are in the arm's **canonical** base frame: +x robot forward, +y robot left, +z up.
    `mount_rotation` maps each arm's URDF base frame to this canonical frame.
    IK and rendering use the corresponding inverse to transform poses into the
    URDF frame. Each arm has its own mount rotation.

    position: (k,3) metres.
    rotation: (k,3,3) in the unified convention — columns are +x wrist camera, +y open/close,
        +z forward.
    weight: (k,) share of the source frames each anchor won, so drawing by weight reproduces
        how often the dataset visits that neighbourhood.
    mount_rotation: (2,3,3) taking a vector in each arm's URDF base frame to the canonical
        one, left arm first. `arm_mount` picks the row an arm instance wants.
    shoulder_gap_m: distance between the rig's two arm bases, as the dataset has them.
    """

    position: np.ndarray
    rotation: np.ndarray
    weight: np.ndarray
    mount_rotation: np.ndarray
    shoulder_gap_m: float

    def __len__(self) -> int:
        return len(self.position)


def _two_mounts(blob: np.ndarray) -> np.ndarray:
    """(2,3,3) mount rotations from an asset that stores either one for the rig or one per arm.

    A shared matrix describes rigs whose arms use the same mount rotation.
    """
    m = np.asarray(blob, dtype=np.float64)
    if m.shape == (3, 3):
        return np.stack([m, m])
    assert m.shape == (2, 3, 3), f"mount_rotation must be (3,3) or (2,3,3), got {m.shape}"
    return m


def arm_mount(anchors: "PoseAnchors", arm: str) -> np.ndarray:
    """(3,3) the mount rotation of `arm`.

    A name that is not one of the robot's two arm instances -- a bare model name, or a
    single-arm URDF asked about on its own -- takes the left arm's, which is the one such a
    robot is mounted as.
    """
    pair = arm_instance_pair(arm_model_of(arm))
    return anchors.mount_rotation[pair.index(arm) if arm in pair else 0]


@functools.lru_cache(maxsize=8)
def load_pose_anchors(arm_model: str, dataset: str = DEFAULT_ANCHOR_DATASET,
                      k: int = DEFAULT_ANCHOR_K) -> PoseAnchors:
    """Anchors from `assets/init_pose_anchors/<dataset>/<arm>/k<k>.npz`.

    `arm_model` may be either a robot model or one of its arm instances.
    """
    model = arm_model_of(arm_model)
    assert model in ANCHOR_ARMS, (
        f"no anchor asset registered for {model.value!r}; known: "
        f"{sorted(item.value for item in ANCHOR_ARMS)}"
    )
    path = ANCHOR_ROOT / dataset / ANCHOR_ARMS[model] / f"k{k}.npz"
    assert path.exists(), (
        f"anchors not found at {path}; fit them with "
        f"workspace/yaobo/scripts/init_pose_cluster/run_cluster.py --dataset {dataset} --k {k}"
    )
    with np.load(path) as blob:
        anchors = PoseAnchors(position=blob["position"].astype(np.float64),
                              rotation=blob["rotation"].astype(np.float64),
                              weight=blob["weight"].astype(np.float64),
                              mount_rotation=_two_mounts(blob["mount_rotation"]),
                              shoulder_gap_m=float(blob["shoulder_gap_m"]))
    assert len(anchors.position) == k, f"{path} holds {len(anchors.position)} anchors, not {k}"
    assert anchors.weight.sum() > 0, f"{path} has no positive weights"
    assert anchors.shoulder_gap_m > 0, f"{path} has a non-positive shoulder gap"
    return anchors


def mirrored(anchors: PoseAnchors) -> PoseAnchors:
    """The same anchors reflected across the sagittal plane, so the arm reaches the other way.

    Only valid in the canonical frame the anchors are stored in, where the sagittal plane is
    y = 0; `mount_rotation` is carried through unchanged, being a property of the robot rather
    than of the poses.
    """
    return PoseAnchors(position=anchors.position @ SAGITTAL_MIRROR,
                       rotation=SAGITTAL_MIRROR @ anchors.rotation @ SAGITTAL_MIRROR,
                       weight=anchors.weight,
                       mount_rotation=anchors.mount_rotation,
                       shoulder_gap_m=anchors.shoulder_gap_m)


def _jitter_positions(n: int, radius: float, rng: np.random.Generator) -> np.ndarray:
    """(n,3) offsets uniform in a ball of `radius`."""
    if radius <= 0:
        return np.zeros((n, 3))
    direction = rng.normal(size=(n, 3))
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    return direction * radius * rng.uniform(size=(n, 1)) ** (1 / 3)


def _jitter_rotations(n: int, max_deg: float, rng: np.random.Generator) -> np.ndarray:
    """(n,3,3) rotations Haar-uniform inside a geodesic ball of radius `max_deg`.

    On SO(3) the measure of the shell at angle theta goes as 1 - cos theta, so the angle is
    drawn by inverting that rather than uniformly, which would crowd the ball's centre.
    """
    if max_deg <= 0:
        return np.tile(np.eye(3), (n, 1, 1))
    grid = np.linspace(0.0, np.radians(max_deg), 4096)
    cdf = grid - np.sin(grid)
    angle = np.interp(rng.uniform(0.0, cdf[-1], n), cdf, grid)
    axis = rng.normal(size=(n, 3))
    axis /= np.linalg.norm(axis, axis=1, keepdims=True)
    return Rotation.from_rotvec(axis * angle[:, None]).as_matrix()


def draw_candidates(anchors: PoseAnchors, n: int, jitter_m: float, jitter_deg: float,
                    rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """(n,4,4) candidate gripper poses and (n,) the anchor each was drawn from."""
    assert jitter_m >= 0, f"jitter_m must be non-negative, got {jitter_m}"
    assert jitter_deg >= 0, f"jitter_deg must be non-negative, got {jitter_deg}"
    index = rng.choice(len(anchors), size=n, p=anchors.weight / anchors.weight.sum())
    poses = np.tile(np.eye(4), (n, 1, 1))
    poses[:, :3, :3] = anchors.rotation[index] @ _jitter_rotations(n, jitter_deg, rng)
    poses[:, :3, 3] = anchors.position[index] + _jitter_positions(n, jitter_m, rng)
    return poses, index
