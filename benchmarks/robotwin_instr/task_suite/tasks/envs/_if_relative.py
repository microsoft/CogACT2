"""Place-Relative checks use the world positions of the named mover and reference
object, measured in meters. All three placements require both grippers to be open.
"""
import numpy as np

# Active lateral directions. Front/back remain retired.
_AXIS = {"x": 0, "y": 1}
DIRECTIONS = {
    "left":  ("x", -1.0),
    "right": ("x", +1.0),
}


def _planar_dist(a, b):
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def _grippers_open(task):
    return bool(task.robot.is_left_gripper_open() and task.robot.is_right_gripper_open())


def placed_in_direction(task, mover, reference, axis, sign,
                        lo=0.08, hi=0.20, orth_lock=0.05, same_z=0.04):
    """The mover must be on the instructed side of the reference. At the default
    limits, planar separation is 0.08 to 0.20 m inclusive, perpendicular offset
    is less than 0.05 m, and the absolute height difference is less than 0.04 m.
    """
    a = mover.get_pose().p
    b = reference.get_pose().p
    ai = _AXIS[axis]
    oi = 1 - ai
    d = _planar_dist(a, b)
    signed = (a[ai] - b[ai]) * sign          # >0 means on the commanded side
    orth = abs(a[oi] - b[oi])
    return bool(lo <= d <= hi and signed > 0 and orth < orth_lock
                and abs(a[2] - b[2]) < same_z and _grippers_open(task))


def placed_on_top(task, mover, reference, planar=0.05, min_rise=0.02):
    """At the default limits, the mover must be more than 0.02 m above the
    reference and less than 0.05 m away in the horizontal plane.
    """
    a = mover.get_pose().p
    b = reference.get_pose().p
    return bool(_planar_dist(a, b) < planar and (a[2] - b[2]) > min_rise and _grippers_open(task))
