"""Render URDF arms as premultiplied RGBA overlays and sample their poses.

`BatchArmRenderer` renders configurations together; `composite_over` blends the overlays.
`sample_appearance` controls material and lighting randomization. `sample_arm_pose` and
`sample_bimanual_pose` draw reachable configurations from pose anchors or measured boxes;
`sample_camera_pose` draws the camera placement. Kinematics uses the unified gripper frame.
"""
from .appearance import (APPEARANCE_RANGES, DEFAULT_APPEARANCE, ROBOT_APPEARANCE_RANGES,
                         Appearance, sample_appearance)
from .batch_renderer import BatchArmRenderer
from .compositing import composite_over
from .kinematics import (IKBatchSolution, IKSolution, forward_kinematics, joint_limits,
                         load_arm_chain, solve_ik, solve_ik_batch)
from .pose import SAGITTAL_MIRROR, ArmPose
from .registry import (ROBOT_MODELS, RobotModel, arm_instance_pair, arm_model_of, get_arm_spec,
                       list_arm_models, register_arm_instance)
from .sample_anchor import (ANCHOR_ARMS, DEFAULT_ANCHOR_DATASET, DEFAULT_ANCHOR_JITTER_DEG,
                            DEFAULT_ANCHOR_JITTER_M, DEFAULT_ANCHOR_K, PoseAnchors,
                            arm_mount, load_pose_anchors)
from .sample_camera import (CALIBRATION_FOV_DEG, CameraRanges, CameraSample, DEFAULT_RANGES,
                            ROBOTWIN_CAMERA, camera_in_root, fov_deg, ranges_for_robot,
                            robotwin_camera_pose, roll_from_gravity, sample_camera_in_root,
                            sample_camera_pose, sample_robot_camera_in_root,
                            sample_robot_camera_pose)
from .sample_pose import (ArmSample, BimanualSample, default_pose_method,
                          nominal_shoulder_gap, sample_arm_pose, sample_bimanual_pose)
from .sample_reach_box import REACH_BOXES, ReachBox

__all__ = [
    "BatchArmRenderer", "ArmPose", "SAGITTAL_MIRROR",
    "composite_over",
    "Appearance", "DEFAULT_APPEARANCE", "APPEARANCE_RANGES", "ROBOT_APPEARANCE_RANGES",
    "sample_appearance",
    "solve_ik", "solve_ik_batch", "forward_kinematics", "joint_limits",
    "IKSolution", "IKBatchSolution", "load_arm_chain",
    "sample_arm_pose", "sample_bimanual_pose", "ArmSample", "BimanualSample",
    "nominal_shoulder_gap", "default_pose_method",
    "ReachBox", "REACH_BOXES",
    "PoseAnchors", "load_pose_anchors", "arm_mount", "ANCHOR_ARMS", "DEFAULT_ANCHOR_DATASET",
    "DEFAULT_ANCHOR_K", "DEFAULT_ANCHOR_JITTER_M", "DEFAULT_ANCHOR_JITTER_DEG",
    "sample_camera_pose", "CameraSample", "CameraRanges", "DEFAULT_RANGES",
    "ranges_for_robot", "sample_camera_in_root",
    "sample_robot_camera_in_root", "sample_robot_camera_pose",
    "camera_in_root", "fov_deg", "robotwin_camera_pose", "ROBOTWIN_CAMERA",
    "roll_from_gravity",
    "CALIBRATION_FOV_DEG",
    "RobotModel", "list_arm_models", "get_arm_spec", "arm_model_of", "arm_instance_pair",
    "register_arm_instance", "ROBOT_MODELS",
]
