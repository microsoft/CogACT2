"""Sample head-camera poses relative to the midpoint of the shoulder base links.

The root frame is +x robot forward, +y left, +z up. The camera uses OpenCV axes:
+x right, +y down, +z forward. Its pose is

    position = (depth, lateral, height)
    R = Rz(yaw) @ LEVEL @ Rx(-pitch) @ Rz(roll)

`LEVEL` aligns the camera along root +x; negating pitch tips the optical axis down.
The uniform sampler draws each degree of freedom independently without aiming at the
sampled grippers. Robot-specific sampling can use measured bounds or correlated modes.

`ranges_for_robot` scales tabletop distance bounds by reach while preserving angle
bounds, and uses measured bounds for registered humanoids. The uniform ranges require
at least the calibrated `Large_D435` field of view (48.1 x 37.0 degrees at 320x240).
`roll_from_gravity` supplies a scene-aligned roll through the `roll_deg` override.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Optional

import numpy as np
from scipy.spatial.transform import Rotation

from .registry import RobotModel, arm_model_of

# Root axes to an OpenCV camera looking along the root's +x: camera +x is root -y, camera +y is
# root -z, camera +z is root +x.
_LEVEL = np.array([[0.0, 0.0, 1.0],
                   [-1.0, 0.0, 0.0],
                   [0.0, -1.0, 0.0]])

# RoboTwin's own head camera, read out of `state/camera_space` and matching its config.yml.
ROBOTWIN_CAMERA = {"depth": -0.031, "lateral": 0.037, "height": 0.569,
                   "pitch_deg": 53.1, "yaw_deg": 0.0, "roll_deg": 0.0}


def fov_deg(intrinsic: np.ndarray, image_hw: tuple[int, int]) -> tuple[float, float]:
    """(horizontal, vertical) field of view in degrees."""
    intrinsic = np.asarray(intrinsic, dtype=np.float64)
    assert intrinsic.shape == (3, 3), f"intrinsic must be (3,3), got {intrinsic.shape}"
    h, w = int(image_hw[0]), int(image_hw[1])
    assert h > 0 and w > 0, f"image_hw must be positive, got {image_hw}"
    fx, fy = float(intrinsic[0, 0]), float(intrinsic[1, 1])
    assert fx > 0 and fy > 0, f"intrinsic must have positive focal lengths, got fx={fx}, fy={fy}"
    return (float(np.degrees(2 * np.arctan(0.5 * w / fx))),
            float(np.degrees(2 * np.arctan(0.5 * h / fy))))


# Minimum field of view for the sampling ranges, derived from RoboTwin's Large_D435 intrinsic.
CALIBRATION_INTRINSIC = np.array([[358.64218, 0.0, 160.0],
                                  [0.0, 358.64218, 120.0],
                                  [0.0, 0.0, 1.0]])
CALIBRATION_IMAGE_HW = (240, 320)
CALIBRATION_FOV_DEG = fov_deg(CALIBRATION_INTRINSIC, CALIBRATION_IMAGE_HW)
# Slack on that check, so a caller who rounds the focal length is not rejected over 0.01 degrees.
FOV_SLACK_DEG = 0.5


@dataclass(frozen=True)
class CameraRanges:
    """Bounds each of the six degrees of freedom is drawn uniformly from.

    lateral_m: left-right offset from the midpoint of the two shoulders, metres, +y left.
    depth_m: fore-aft offset, metres, +x toward the arms.
    height_m: height above the shoulder plane, metres.
    pitch_deg: how far the optical axis tips down from level.
    yaw_deg: how far it swings left or right.
    roll_deg: how far the camera spins about its own optical axis.
    """

    lateral_m: tuple[float, float] = (-0.05, 0.05)
    depth_m: tuple[float, float] = (-0.10, 0.10)
    height_m: tuple[float, float] = (0.45, 0.75)
    pitch_deg: tuple[float, float] = (40.0, 60.0)
    yaw_deg: tuple[float, float] = (-10.0, 10.0)
    roll_deg: tuple[float, float] = (-10.0, 10.0)

    def __post_init__(self) -> None:
        for name in ("lateral_m", "depth_m", "height_m", "pitch_deg", "yaw_deg", "roll_deg"):
            lo, hi = getattr(self, name)
            assert lo <= hi, f"{name} bounds are reversed: ({lo}, {hi})"


DEFAULT_RANGES = CameraRanges()

# Scale distance bounds by the 99th-percentile gripper reach relative to aloha-agilex;
# angle bounds stay fixed to preserve comparable framing.
ROBOT_RANGE_SCALE: dict[RobotModel, float] = {
    RobotModel.ALOHA_AGILEX: 1.00,
    RobotModel.ARX_X5: 0.99,
    RobotModel.PIPER: 1.09,
    RobotModel.UR5_WSG: 1.51,
    RobotModel.FRANKA_PANDA: 1.76,
    RobotModel.AGIBOT_G1: 1.29,
}

# Humanoids whose camera-to-shoulder geometry cannot be scaled from a tabletop rig use measured
# bounds. AgiBot G1 uses correlated modes because its waist and head configurations move together.
ROBOT_RANGES: dict[RobotModel, CameraRanges] = {
    RobotModel.UNITREE_G1_GLORIA: CameraRanges(
        lateral_m=(-0.019, 0.055), depth_m=(-0.074, 0.074),
        height_m=(0.093, 0.315), pitch_deg=(44.0, 60.0)),
}

# Correlated head-camera modes measured from AgiBotWorldBeta episodes. Each row is
# (weight, lateral, depth, height, pitch, yaw, roll), with position relative to the moving
# midpoint of the shoulder mounts. Recovering that midpoint from recorded arm joints and end
# poses retains the waist configuration that a base-relative camera translation alone loses.
_AGIBOT_G1_CAMERA_MODES = np.array([
    [0.218703, -0.02057, 0.14610, 0.24264, 9.85843, -0.45939, -0.34823],
    [0.205128, -0.01148, 0.15497, 0.18900, 28.55312, 0.15752, 0.08807],
    [0.193062, -0.00400, 0.15099, 0.20112, 21.54611, 0.29214, 0.06013],
    [0.156863, -0.01652, 0.14522, 0.20444, 20.08362, 1.57200, 0.82590],
    [0.129713, -0.01939, 0.15451, 0.21825, 11.67872, -0.17248, -0.67161],
    [0.079940, -0.03013, 0.14818, 0.20106, 21.79876, -9.53950, 0.04940],
    [0.010558, -0.03728, 0.15254, 0.19065, 25.50052, -8.77372, 0.31809],
    [0.006033, -0.05647, 0.15486, 0.18657, 28.37270, -2.15824, -0.86299],
], dtype=np.float64)
_AGIBOT_G1_CAMERA_STD = np.array([
    [0.00258, 0.00109, 0.00275, 1.26025, 0.19831, 0.20497],
    [0.00433, 0.00273, 0.01062, 2.16852, 0.54648, 0.30967],
    [0.00364, 0.00242, 0.00333, 1.10285, 0.25608, 0.23383],
    [0.00313, 0.00132, 0.00665, 3.45524, 0.69670, 0.39479],
    [0.00680, 0.00182, 0.00911, 3.68854, 1.11892, 0.44036],
    [0.00107, 0.00084, 0.00154, 0.68592, 0.22416, 0.16492],
    [0.00623, 0.00340, 0.00762, 1.35942, 2.00429, 0.50587],
    [0.00050, 0.00050, 0.00791, 4.32558, 0.09360, 0.21737],
], dtype=np.float64)


def _sample_agibot_g1_camera_in_root(
    n: int,
    *,
    roll_deg: Optional[float] = None,
    rng: Optional[np.random.Generator] = None,
) -> CameraSample:
    """Draw AgiBot G1 camera poses from its recorded waist/head configurations."""
    assert n > 0, f"n must be positive, got {n}"
    rng = np.random.default_rng() if rng is None else rng
    weights = _AGIBOT_G1_CAMERA_MODES[:, 0]
    modes = rng.choice(len(weights), size=n, p=weights / weights.sum())
    centre = _AGIBOT_G1_CAMERA_MODES[modes, 1:]
    std = _AGIBOT_G1_CAMERA_STD[modes]
    values = centre + np.clip(rng.normal(size=(n, 6)), -2.0, 2.0) * std
    lateral, depth, height, pitch, yaw, roll = values.T
    if roll_deg is not None:
        roll = np.full(n, float(roll_deg))
    return CameraSample(
        pose=camera_in_root(np.stack([depth, lateral, height], axis=1), pitch, yaw, roll),
        lateral=lateral, depth=depth, height=height,
        pitch_deg=pitch, yaw_deg=yaw, roll_deg=roll,
    )


def ranges_for_robot(robot_model: str | RobotModel,
                     ranges: Optional[CameraRanges] = None) -> CameraRanges:
    """Where `robot_model`'s head camera stands, relative to its two shoulders.

    A robot in `ROBOT_RANGES` has its own measured bounds and takes them as they are. Everything
    else takes `DEFAULT_RANGES` with the three distance bounds scaled to its reach. Passing
    `ranges` applies reach-based distance scaling to the supplied bounds.
    """
    model = arm_model_of(robot_model)
    if ranges is None:
        if model in ROBOT_RANGES:
            return ROBOT_RANGES[model]
        ranges = DEFAULT_RANGES
    assert model in ROBOT_RANGE_SCALE, (
        f"no camera placement for {model.value!r}; known: "
        f"{sorted(item.value for item in set(ROBOT_RANGE_SCALE) | set(ROBOT_RANGES))}"
    )
    s = ROBOT_RANGE_SCALE[model]
    return replace(ranges,
                   lateral_m=(ranges.lateral_m[0] * s, ranges.lateral_m[1] * s),
                   depth_m=(ranges.depth_m[0] * s, ranges.depth_m[1] * s),
                   height_m=(ranges.height_m[0] * s, ranges.height_m[1] * s))


@dataclass(frozen=True)
class CameraSample:
    """`n` camera placements in the root frame, and the draws they came from.

    pose: (n,4,4) camera in the root frame; `np.linalg.inv(pose) @ shoulder_in_root` is the
        `ArmPose.base_in_camera` the renderers take.
    lateral, depth, height: (n,) metres.
    pitch_deg, yaw_deg, roll_deg: (n,) degrees.
    """

    pose: np.ndarray
    lateral: np.ndarray
    depth: np.ndarray
    height: np.ndarray
    pitch_deg: np.ndarray
    yaw_deg: np.ndarray
    roll_deg: np.ndarray

    def __len__(self) -> int:
        return len(self.pose)


def camera_in_root(position: np.ndarray, pitch_deg, yaw_deg, roll_deg) -> np.ndarray:
    """(n,4,4) camera poses in the root frame from positions and the three angles."""
    position = np.atleast_2d(np.asarray(position, dtype=np.float64))
    n = len(position)
    assert position.shape == (n, 3), f"position must be (n,3), got {position.shape}"
    yaw = Rotation.from_euler("z", np.broadcast_to(yaw_deg, (n,)), degrees=True).as_matrix()
    pitch = Rotation.from_euler("x", -np.broadcast_to(pitch_deg, (n,)), degrees=True).as_matrix()
    roll = Rotation.from_euler("z", np.broadcast_to(roll_deg, (n,)), degrees=True).as_matrix()
    T = np.tile(np.eye(4), (n, 1, 1))
    T[:, :3, :3] = yaw @ _LEVEL @ pitch @ roll
    T[:, :3, 3] = position
    return T


def robotwin_camera_pose() -> np.ndarray:
    """(4,4) RoboTwin's own head camera in the root frame, the anchor the ranges sit around."""
    return camera_in_root(
        [[ROBOTWIN_CAMERA["depth"], ROBOTWIN_CAMERA["lateral"], ROBOTWIN_CAMERA["height"]]],
        ROBOTWIN_CAMERA["pitch_deg"], ROBOTWIN_CAMERA["yaw_deg"], ROBOTWIN_CAMERA["roll_deg"],
    )[0]


def roll_from_gravity(gravity_cam: np.ndarray) -> float:
    """Roll, in degrees, that stands the root frame's +z against a scene's own gravity.

    Reading the root's up axis in the camera frame off the pose above gives

        R.T @ (0,0,1) = (-cos(pitch) sin(roll), -cos(pitch) cos(roll), -sin(pitch))

    and yaw drops out of it, since yaw turns about that very axis. Setting the result equal to
    `-gravity_cam` and dividing the first component by the second cancels `cos(pitch)`, so the
    roll follows from the gravity alone and the pitch stays free to sample.

    Degenerate for a camera pointing straight down, where `cos(pitch)` vanishes and the two
    components this reads are both near zero -- but that is also the picture with no visible
    horizon in it, where every roll looks equally right.
    """
    g = np.asarray(gravity_cam, dtype=np.float64).reshape(3)
    norm = np.linalg.norm(g)
    assert norm > 1e-6, f"gravity_cam must be a non-zero vector, got {gravity_cam}"
    return float(np.degrees(np.arctan2(g[0], g[1])))


def sample_camera_in_root(
    n: int,
    *,
    ranges: CameraRanges = DEFAULT_RANGES,
    roll_deg: Optional[float] = None,
    rng: Optional[np.random.Generator] = None,
) -> CameraSample:
    """Draw `n` camera placements in the root frame, all six degrees of freedom independent.

    Makes no reference to any camera's field, so it is also the right entry for a caller that
    only wants a plausible placement and is not going to render through it. Callers that do
    render should go through `sample_camera_pose`, which checks the field first.
    """
    assert n > 0, f"n must be positive, got {n}"
    rng = np.random.default_rng() if rng is None else rng

    lateral = rng.uniform(*ranges.lateral_m, n)
    depth = rng.uniform(*ranges.depth_m, n)
    height = rng.uniform(*ranges.height_m, n)
    pitch = rng.uniform(*ranges.pitch_deg, n)
    yaw = rng.uniform(*ranges.yaw_deg, n)
    roll = (rng.uniform(*ranges.roll_deg, n) if roll_deg is None
            else np.full(n, float(roll_deg)))
    return CameraSample(
        pose=camera_in_root(np.stack([depth, lateral, height], axis=1), pitch, yaw, roll),
        lateral=lateral, depth=depth, height=height,
        pitch_deg=pitch, yaw_deg=yaw, roll_deg=roll,
    )


def _assert_calibrated_fov(intrinsic: np.ndarray, image_hw: tuple[int, int]) -> None:
    horizontal, vertical = fov_deg(intrinsic, image_hw)
    assert (horizontal >= CALIBRATION_FOV_DEG[0] - FOV_SLACK_DEG
            and vertical >= CALIBRATION_FOV_DEG[1] - FOV_SLACK_DEG), (
        f"camera placement requires at least {CALIBRATION_FOV_DEG[0]:.1f} x "
        f"{CALIBRATION_FOV_DEG[1]:.1f} degrees, got {horizontal:.1f} x {vertical:.1f} "
        f"over {image_hw[0]}x{image_hw[1]}"
    )


def sample_camera_pose(
    n: int,
    intrinsic: np.ndarray,
    image_hw: tuple[int, int],
    *,
    ranges: CameraRanges = DEFAULT_RANGES,
    roll_deg: Optional[float] = None,
    rng: Optional[np.random.Generator] = None,
) -> CameraSample:
    """Draw `n` camera placements in the root frame, all six degrees of freedom independent.

    Args:
        n: how many placements to draw.
        intrinsic: (3,3) the camera the images will be rendered with. Checked, not used: the
            ranges were calibrated at `CALIBRATION_FOV_DEG`, and a wider field only frames
            more, so a narrower one is rejected rather than silently mis-framed.
        image_hw: (height, width) of those images, in pixels.
        ranges: bounds for each degree of freedom.
        roll_deg: use this roll for every placement instead of drawing from `ranges`. Pass what
            `roll_from_gravity` returns to stand the arms up against a scene's own gravity.
    """
    assert n > 0, f"n must be positive, got {n}"
    _assert_calibrated_fov(intrinsic, image_hw)
    return sample_camera_in_root(n, ranges=ranges, roll_deg=roll_deg, rng=rng)


def sample_robot_camera_in_root(
    robot_model: str | RobotModel,
    n: int,
    *,
    roll_deg: Optional[float] = None,
    rng: Optional[np.random.Generator] = None,
) -> CameraSample:
    """Draw camera placements using the registered distribution for a robot model."""
    model = arm_model_of(robot_model)
    if model is RobotModel.AGIBOT_G1:
        return _sample_agibot_g1_camera_in_root(n, roll_deg=roll_deg, rng=rng)
    return sample_camera_in_root(
        n, ranges=ranges_for_robot(model), roll_deg=roll_deg, rng=rng)


def sample_robot_camera_pose(
    robot_model: str | RobotModel,
    n: int,
    intrinsic: np.ndarray,
    image_hw: tuple[int, int],
    *,
    roll_deg: Optional[float] = None,
    rng: Optional[np.random.Generator] = None,
) -> CameraSample:
    """Draw registered robot camera placements after validating the image field of view."""
    model = arm_model_of(robot_model)
    if model is RobotModel.AGIBOT_G1:
        _assert_calibrated_fov(intrinsic, image_hw)
        return _sample_agibot_g1_camera_in_root(n, roll_deg=roll_deg, rng=rng)
    return sample_camera_pose(
        n, intrinsic, image_hw, ranges=ranges_for_robot(model), roll_deg=roll_deg, rng=rng)
