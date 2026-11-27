# Source: cogact/models/loss/build.py
# Source: cogact/models/loss/simple_loss.py
# Source: cogact/models/loss/derivative_loss.py
# Source: cogact/models/loss/keypoint_loss.py

"""Validate the loss metadata in saved flow-head configurations at load time."""

import math


_LOSS_TYPES = {
    "SimpleLossCalculator", "FingertipPositionLossCalculator", "ExperimentalLossCalculator",
    "DerivativeAwareLossCalculator", "KeypointLossCalculator",
}
_HUBER_CLAMP_NAMES = {
    "trans", "rot", "gripper_open", "joint", "image_xy", "point_xyz",
    "cam_robot_trans", "cam_robot_rot", "cam_robot_gripper",
    "bbox_pose_trans", "bbox_pose_rot", "bbox_pose_size",
}


def validate_flow_loss_config(config, *, rotation_type, predict_x0, predict_x0_v):
    """Check the saved loss type, its validated fields, and the flow prediction mode."""
    loss_type = config["loss_calculator_type"]
    assert loss_type in _LOSS_TYPES, (
        f"Unknown loss_calculator_type={loss_type!r}; available: {sorted(_LOSS_TYPES)}"
    )
    if loss_type == "ExperimentalLossCalculator":
        return

    for item in config.get("huber_clamp_losses") or ():
        assert item["name"] in _HUBER_CLAMP_NAMES, f"unknown huber_clamp_losses name={item['name']!r}"

    if loss_type == "DerivativeAwareLossCalculator":
        # The training constructor accepts numeric strings for these fields.
        for field in (
            "vel_match_weight", "vel_match_trans_eps", "vel_match_rot_eps",
            "minimize_accel_weight", "minimize_accel_trans_eps", "minimize_accel_rot_eps",
            "minimize_jerk_weight", "minimize_jerk_trans_eps", "minimize_jerk_rot_eps",
        ):
            if field in config:
                float(config[field])
        if "derivative_loss_start_step" in config:
            int(config["derivative_loss_start_step"])

    if loss_type != "KeypointLossCalculator":
        return

    derivative_weights = (
        float(config.get("first_order_weight", 0)),
        float(config.get("second_order_weight", 0)),
    )
    if any(not math.isfinite(w) or w < 0 for w in derivative_weights):
        raise ValueError("Action derivative loss weights must be finite and nonnegative")
    keypoint_weights = (
        float(config.get("kp_loss_weight", 1)),
        float(config.get("kp_1st_order_loss_weight", 0)),
        float(config.get("kp_2nd_order_loss_weight", 0)),
    )
    if any(not math.isfinite(w) or w < 0 for w in keypoint_weights):
        raise ValueError("Keypoint loss weights must be finite and nonnegative")
    if any(keypoint_weights):
        if rotation_type != "6d":
            raise ValueError("Keypoint loss requires wrist rotation_type=6d")
        if not config.get("mano_model_path"):
            raise ValueError("Keypoint loss requires mano_model_path")
    assert predict_x0 and not predict_x0_v, (
        "KeypointLossCalculator requires predict_x0=True and predict_x0_v=False"
    )
