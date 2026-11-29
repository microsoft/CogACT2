"""Sample gripper positions and orientations from measured reach boxes.

Each box pairs a base-frame position cuboid with a nominal orientation. Positions are
capped by `max_radius`, orientations are perturbed, and the pose sampler rejects IK
failures. This method needs no fitted pose-anchor asset.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
from scipy.spatial.transform import Rotation

from .pose import SAGITTAL_MIRROR
from .registry import RobotModel


@dataclass(frozen=True)
class ReachBox:
    """Positions reachable at one nominal gripper orientation, in the arm's base frame.

    rotation: (3,3) orientation whose columns are the unified convention's local axes —
        +x wrist camera, +y open/close, +z forward.
    aabb: (3,2) lower and upper xyz bounds, metres.
    max_radius: positions further than this from the base origin are rejected.
    weight: how often this box is drawn when `sample_arm_pose` gets no `box_weights`.
        Weights are normalised across an arm's boxes, so they need not sum to one.
    """

    rotation: np.ndarray
    aabb: np.ndarray
    max_radius: float = 0.55
    weight: float = 1.0


def orientation(wrist_cam, open_close, forward) -> np.ndarray:
    """(3,3) gripper orientation from its three unified-convention axes in the base frame."""
    R = np.stack([np.asarray(a, dtype=np.float64) for a in (wrist_cam, open_close, forward)],
                 axis=1)
    det = np.linalg.det(R)
    assert abs(det - 1.0) < 1e-9, f"axes do not form a right-handed frame: det={det}"
    return R


# Left-arm bounds use +x robot forward, +y left, +z up. All boxes share a cuboid
# with different nominal orientations and sampling weights. A parallel gripper is
# unchanged by a half turn about its forward axis; choose the open/close sign
# to keep each orientation right-handed.
_ALOHA_AABB = np.array([[0.10, 0.50], [-0.40, 0.05], [0.05, 0.30]])
_ALOHA_AABB.flags.writeable = False  # shared by the three boxes below
_ALOHA_BOXES = (
    ReachBox(orientation((0, 0, 1), (0, -1, 0), (1, 0, 0)), _ALOHA_AABB, weight=0.1),
    ReachBox(orientation((0, 0, 1), (-1, 0, 0), (0, -1, 0)), _ALOHA_AABB, weight=0.3),
    ReachBox(orientation((1, 0, 0), (0, -1, 0), (0, 0, -1)), _ALOHA_AABB, weight=0.6),
)

# Unitree G1 left-arm bounds use the shoulder as origin, +x forward, +y left,
# +z up. The reachable cuboid lies in front of and below the shoulder; sampling
# weights favor orientations allowed by its joint limits.
_UNITREE_G1_AABB = np.array([[0.12, 0.36], [-0.05, 0.24], [-0.28, 0.02]])
_UNITREE_G1_AABB.flags.writeable = False
_UNITREE_G1_BOXES = (
    ReachBox(orientation((0, 0, 1), (0, -1, 0), (1, 0, 0)), _UNITREE_G1_AABB, 0.45, weight=0.35),
    ReachBox(orientation((0, 0, 1), (-1, 0, 0), (0, -1, 0)), _UNITREE_G1_AABB, 0.45, weight=0.15),
    ReachBox(orientation((1, 0, 0), (0, -1, 0), (0, 0, -1)), _UNITREE_G1_AABB, 0.45, weight=0.50),
)

# Keyed by robot model: both arms share base-frame kinematics. `mirror` changes
# the sampled reach direction without changing those kinematics.
REACH_BOXES: dict[RobotModel, tuple[ReachBox, ...]] = {
    RobotModel.ALOHA_AGILEX: _ALOHA_BOXES,
    RobotModel.UNITREE_G1_GLORIA: _UNITREE_G1_BOXES,
}


def mirrored(box: ReachBox) -> ReachBox:
    """The same box reflected across the sagittal plane, so the arm reaches the other way."""
    lo, hi = box.aabb[1]
    return ReachBox(rotation=SAGITTAL_MIRROR @ box.rotation @ SAGITTAL_MIRROR,
                    aabb=np.stack([box.aabb[0], [-hi, -lo], box.aabb[2]]),
                    max_radius=box.max_radius,  # a reflection preserves distance to the origin
                    weight=box.weight)


def draw_weights(boxes: tuple[ReachBox, ...],
                 box_weights: Optional[Sequence[float]]) -> np.ndarray:
    """Normalised draw probability per box, from `box_weights` or each box's own `weight`."""
    if box_weights is None:
        w = np.array([box.weight for box in boxes], dtype=np.float64)
    else:
        w = np.asarray(box_weights, dtype=np.float64)
        assert w.shape == (len(boxes),), f"expected {len(boxes)} weights, got {w.shape}"
    assert np.all(w >= 0) and w.sum() > 0, f"weights must be non-negative, got {w}"
    return w / w.sum()


def _sample_positions(box: ReachBox, n: int, rng: np.random.Generator) -> np.ndarray:
    """(n,3) positions uniform in `box.aabb` and within `box.max_radius` of the base origin.

    Reject points outside the radius while preserving a uniform density inside the intersection.
    """
    out = np.empty((n, 3))
    filled = 0
    while filled < n:
        want = n - filled
        cand = rng.uniform(box.aabb[:, 0], box.aabb[:, 1], size=(2 * want + 8, 3))
        cand = cand[np.linalg.norm(cand, axis=1) <= box.max_radius]
        take = min(len(cand), want)
        out[filled:filled + take] = cand[:take]
        filled += take
    return out


def _sample_orientations(nominal: np.ndarray, n: int, max_tilt_deg: float, max_roll_deg: float,
                         rng: np.random.Generator) -> np.ndarray:
    """(n,3,3) orientations near `nominal`: roll about the forward axis, then tilt that axis.

    The two are separate because only the tilt moves the forward axis, and so only the tilt
    changes what the arm has to reach. Tilt is uniform on the spherical cap — uniform in its
    cosine — since uniform in the angle would crowd samples toward the cap's centre.
    """
    roll = rng.uniform(-max_roll_deg, max_roll_deg, n)
    tilt = np.arccos(rng.uniform(np.cos(np.radians(max_tilt_deg)), 1.0, n))
    azimuth = rng.uniform(0.0, 2.0 * np.pi, n)
    axis = np.stack([np.cos(azimuth), np.sin(azimuth), np.zeros(n)], axis=1)
    spin = Rotation.from_euler("z", roll, degrees=True).as_matrix()
    lean = Rotation.from_rotvec(axis * tilt[:, None]).as_matrix()
    return nominal @ lean @ spin


def draw_candidates(boxes: tuple[ReachBox, ...], weights: np.ndarray, n: int,
                    max_tilt_deg: float, max_roll_deg: float,
                    rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """(n,4,4) candidate gripper poses and (n,) the box each was drawn from."""
    box_index = rng.choice(len(boxes), size=n, p=weights)
    poses = np.tile(np.eye(4), (n, 1, 1))
    for i, box in enumerate(boxes):
        take = box_index == i
        count = int(take.sum())
        if count:
            poses[take, :3, :3] = _sample_orientations(box.rotation, count, max_tilt_deg,
                                                       max_roll_deg, rng)
            poses[take, :3, 3] = _sample_positions(box, count, rng)
    return poses, box_index
