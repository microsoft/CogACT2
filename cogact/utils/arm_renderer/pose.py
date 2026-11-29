"""The per-frame input every arm renderer takes, and the frame convention the samplers share."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

# Reflection across the robot's sagittal plane, in a base or root frame whose +y points left.
# Mirroring a pose with it turns "reach to the left" into "reach to the right"; it says nothing
# about kinematics, since the two aloha arms are translated copies rather than mirror images.
SAGITTAL_MIRROR = np.diag([1.0, -1.0, 1.0])
SAGITTAL_MIRROR.flags.writeable = False


@dataclass
class ArmPose:
    """One arm's state for a frame.

    joint_angles: (n_arm_joints,) radians (meters for prismatic joints).
    base_in_camera: (4, 4) pose of the arm base link in the OpenCV camera frame.
    gripper_value: 0.0 (closed) .. 1.0 (open); None puts the gripper joints at zero.
    """

    joint_angles: np.ndarray
    base_in_camera: np.ndarray
    gripper_value: Optional[float] = None
