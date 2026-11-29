"""Forward and inverse kinematics in the unified gripper frame.

Boundary poses use +z gripper forward, +y open/close and +x wrist camera. Per-arm
`ArmSpec.ee_convention_R` converts to the URDF end-effector frame internally; omitting
that rotation would preserve position while changing the gripper orientation.

Joint names, end-effector links and convention rotations come from `ArmSpec`; joint
limits come from the URDF unless overridden there. `ArmKinematics` returns every link
pose, while `forward_kinematics` and the IK solvers operate on the gripper.

`solve_ik_batch` uses damped least squares with an analytic Jacobian. `solve_ik` is the
independent single-target reference implemented with ikpy.
"""
from __future__ import annotations

import functools
import warnings
from dataclasses import dataclass
from typing import Optional

import numpy as np
from ikpy.chain import Chain
from scipy.spatial.transform import Rotation
from yourdfpy import URDF

from .registry import ArmSpec, get_arm_spec
from .urdf import link_subtree, load_urdf


# ---- link transforms -----------------------------------------------------------------


def _check_gripper_endpoints(robot: URDF, spec: ArmSpec) -> None:
    """Assert `spec`'s two gripper end positions are values the URDF's joints accept.

    A jaw driven past its limit does not stop there: the transform is computed anyway, so the
    finger slides on through its own knuckle and the render looks like a hand that never opens.
    """
    for name, open_v, closed_v in zip(spec.gripper_joints, spec.gripper_open,
                                      spec.gripper_closed):
        limit = getattr(robot.joint_map[name], "limit", None)
        if limit is None or limit.lower is None or limit.upper is None:
            continue
        for label, value in (("gripper_open", open_v), ("gripper_closed", closed_v)):
            assert limit.lower - 1e-9 <= value <= limit.upper + 1e-9, (
                f"{spec.urdf_rel}: {label} gives joint {name!r} the value {value}, outside its "
                f"declared limit [{limit.lower}, {limit.upper}]. The URDF mirrors the two jaws "
                f"through their joint axes; mirroring the value on top of that slides the whole "
                f"hand sideways instead of opening it."
            )


class ArmKinematics:
    """Evaluate every link pose for a batch of arm configurations using NumPy.

    Traverses the URDF joint tree for rendering and reach checks. The gripper IK
    solvers use `_chain_fk` to obtain end-effector poses and joint axes.
    """

    def __init__(self, robot: URDF, spec: ArmSpec):
        self.spec = spec
        self.links = link_subtree(robot, spec.base_link_name)
        parent_joint = {j.child: j for j in robot.joint_map.values()}

        # chain of joints from the arm base down to each link, base first
        self.chains: dict[str, list] = {spec.base_link_name: []}
        pending = [link for link in self.links if link != spec.base_link_name]
        while pending:
            progressed = False
            for link in list(pending):
                joint = parent_joint.get(link)
                if joint is None or joint.parent not in self.chains:
                    continue
                self.chains[link] = self.chains[joint.parent] + [joint]
                pending.remove(link)
                progressed = True
            assert progressed, f"cannot reach {pending} from {spec.base_link_name}"

        self.arm_index = {name: i for i, name in enumerate(spec.arm_joints)}
        self.gripper_index = {name: i for i, name in enumerate(spec.gripper_joints)}
        # {joint: (driver, multiplier, offset)} for the joints the URDF drives off another one. A
        # gripper whose jaws hang off a linkage declares them this way -- Unitree G1's Gloria-M
        # runs each finger through eight chained prismatic joints mimicking one eccentric -- and
        # the offsets are centimetres, so a joint left at zero is not a small error.
        self.mimics = {
            name: (joint.mimic.joint, float(joint.mimic.multiplier), float(joint.mimic.offset))
            for name, joint in robot.joint_map.items()
            if getattr(joint, "mimic", None) is not None and joint.child in self.links
        }
        _check_gripper_endpoints(robot, spec)

    def _joint_matrices(self, joint, angles: np.ndarray) -> np.ndarray:
        """(B,4,4) transform of `joint` for a batch of joint values."""
        B = angles.shape[0]
        origin = np.asarray(joint.origin if joint.origin is not None else np.eye(4),
                            dtype=np.float64)
        T = np.tile(origin, (B, 1, 1))
        if joint.type in ("revolute", "continuous"):
            axis = np.asarray(joint.axis, dtype=np.float64)
            rot = Rotation.from_rotvec(angles[:, None] * axis[None, :]).as_matrix()
            T[:, :3, :3] = T[:, :3, :3] @ rot
        elif joint.type == "prismatic":
            axis = np.asarray(joint.axis, dtype=np.float64)
            T[:, :3, 3] += (T[:, :3, :3] @ axis[None, :, None])[:, :, 0] * angles[:, None]
        return T

    def link_transforms(self, joint_angles: np.ndarray, gripper: np.ndarray) -> dict:
        """{link: (B,4,4)} in the arm base frame.

        joint_angles: (B, n_arm_joints); gripper: (B,) in [0,1].

        A joint nobody names is held at zero, which is right for a joint the arm does not use
        and wrong for a mimic: `multiplier * driver + offset` puts it at `offset` when its
        driver is at zero. Mimics are therefore resolved here, from whatever the arm and
        gripper values just set; one whose driver belongs to another arm falls back to its own
        offset. `extra_fixed_cfg` is applied last, so it still overrides.
        """
        B = joint_angles.shape[0]
        spec = self.spec
        values: dict[str, np.ndarray] = {}
        for name, i in self.arm_index.items():
            values[name] = joint_angles[:, i]
        for name, i in self.gripper_index.items():
            lo, hi = spec.gripper_closed[i], spec.gripper_open[i]
            values[name] = lo + (hi - lo) * gripper
        for name, (driver, multiplier, offset) in self.mimics.items():
            source = values.get(driver)
            values[name] = (multiplier * source + offset if source is not None
                            else np.full(B, offset))
        for name, val in spec.extra_fixed_cfg.items():
            values[name] = np.full(B, float(val))

        cache: dict[str, np.ndarray] = {}
        out = {}
        for link, chain in self.chains.items():
            T = np.tile(np.eye(4), (B, 1, 1))
            key = ""
            for joint in chain:
                key = f"{key}/{joint.name}"
                step = cache.get(key)
                if step is None:
                    angles = values.get(joint.name, np.zeros(B))
                    step = T @ self._joint_matrices(joint, angles)
                    cache[key] = step
                T = step
            out[link] = T
        return out


@functools.lru_cache(maxsize=8)
def arm_kinematics(arm_model: str) -> ArmKinematics:
    """Batched forward kinematics for a registered arm. Reads only the joint tree, so one
    instance serves every configuration."""
    spec = get_arm_spec(arm_model)
    return ArmKinematics(load_urdf(str(spec.urdf_path)), spec)


# ---- the gripper ---------------------------------------------------------------------


@dataclass(frozen=True)
class IKSolution:
    """Joint angles reaching a target, with how far off they landed.

    Acceptance is the caller's call — a solve that misses is returned, not raised on, because
    what counts as reachable depends on the use (sampling a pose pool tolerates far less than
    nudging an existing pose).
    """

    joint_angles: np.ndarray  # (n_arm_joints,) radians
    position_error: float  # metres
    orientation_error: float  # degrees

    def reached(self, *, position_tol: float = 0.005,
                orientation_tol: float = 2.0) -> bool:
        return (self.position_error <= position_tol
                and self.orientation_error <= orientation_tol)


@functools.lru_cache(maxsize=None)
def load_arm_chain(arm_model: str) -> tuple[Chain, tuple[int, ...]]:
    """Return (chain ending at `spec.ee_link_name`, indices of arm_joints in chain.links).

    Exposes the ikpy chain in the URDF end-effector frame. Callers perform any
    conversion to the unified gripper frame.

    ikpy walks the URDF down to a leaf, which overshoots the declared end-effector into
    whatever fixed link is bolted onto it (wrist camera, gripper finger). The chain is cut
    right after the joint whose child is `ee_link_name` so FK/IK act on the EE frame.
    """
    spec = get_arm_spec(arm_model)
    robot = URDF.load(str(spec.urdf_path), load_meshes=False, build_scene_graph=False)
    child_of = {name: joint.child for name, joint in robot.joint_map.items()}

    with warnings.catch_warnings():
        # The uncut chain marks every link active, so ikpy warns about each fixed joint past
        # the end-effector. Those links are dropped below.
        warnings.simplefilter("ignore", UserWarning)
        full = Chain.from_urdf_file(str(spec.urdf_path), base_elements=[spec.base_link_name])
    cut = None
    for i, link in enumerate(full.links):
        if child_of.get(link.name) == spec.ee_link_name:
            cut = i + 1
    assert cut is not None, (
        f"{arm_model!r}: no joint in the ikpy chain has child {spec.ee_link_name!r}"
    )

    links = full.links[:cut]
    mask = [link.name in spec.arm_joints for link in links]
    with warnings.catch_warnings():
        # ikpy always warns that the base link is fixed but active; it has to stay in the mask
        # for the index arithmetic below to line up with chain.links.
        warnings.simplefilter("ignore", UserWarning)
        chain = Chain(links, active_links_mask=mask)
    idx_by_name = {link.name: i for i, link in enumerate(chain.links)}
    idx_of_arm = tuple(idx_by_name[j] for j in spec.arm_joints)

    # Applied to the chain rather than to `joint_limits`, which reads it back off here: the
    # batched solver clips against `joint_limits` while ikpy clips against these bounds, so
    # overriding in one place only would let the two solvers disagree.
    for name, (lower, upper) in spec.joint_limit_overrides.items():
        assert name in idx_by_name, (
            f"{arm_model!r}: joint_limit_overrides names {name!r}, which is not in the chain "
            f"down to {spec.ee_link_name!r}; known: {sorted(idx_by_name)}"
        )
        assert lower <= upper, f"{arm_model!r}: {name!r} override bounds are reversed"
        chain.links[idx_by_name[name]].bounds = (float(lower), float(upper))
    return chain, idx_of_arm


def _convention(spec: ArmSpec) -> np.ndarray:
    """(4,4) rotation taking the URDF end-effector frame onto the unified gripper frame."""
    conv = np.eye(4)
    conv[:3, :3] = np.asarray(spec.ee_convention_R, dtype=np.float64)
    return conv


def joint_limits(arm_model: str) -> tuple[np.ndarray, np.ndarray]:
    """(lower, upper) bounds of the arm joints in radians, both (n_arm_joints,).

    Joints the URDF leaves unbounded come back as -pi..pi, and any joint the spec overrides
    comes back at the override, which `load_arm_chain` has already written onto the chain.
    Declared bounds are otherwise passed through as they are; a caller that wants to sample
    inside a narrower range should clip.
    """
    chain, idx_of_arm = load_arm_chain(arm_model)
    lower, upper = [], []
    for i in idx_of_arm:
        bounds = getattr(chain.links[i], "bounds", None) or (None, None)
        lo, hi = bounds
        lower.append(-np.pi if lo is None or not np.isfinite(lo) else float(lo))
        upper.append(np.pi if hi is None or not np.isfinite(hi) else float(hi))
    return np.array(lower), np.array(upper)


def forward_kinematics(arm_model: str, joint_angles: np.ndarray, *,
                       base_pose: Optional[np.ndarray] = None) -> np.ndarray:
    """(4, 4) gripper pose in the unified convention for `joint_angles`.

    Without `base_pose` the result is in the arm base frame; with it, in whatever frame
    `base_pose` is expressed in.
    """
    spec = get_arm_spec(arm_model)
    chain, idx_of_arm = load_arm_chain(arm_model)
    angles = np.asarray(joint_angles, dtype=np.float64).reshape(-1)
    assert angles.shape[0] == spec.n_arm_joints, (
        f"{arm_model!r} expects {spec.n_arm_joints} arm joints, got {angles.shape[0]}"
    )
    q = np.zeros(len(chain.links))
    q[list(idx_of_arm)] = angles

    ee = np.asarray(chain.forward_kinematics(q), dtype=np.float64) @ _convention(spec)
    if base_pose is None:
        return ee
    base_pose = np.asarray(base_pose, dtype=np.float64)
    assert base_pose.shape == (4, 4), f"base_pose must be (4,4), got {base_pose.shape}"
    return base_pose @ ee


def solve_ik(arm_model: str, ee_pose: np.ndarray, *,
             base_pose: Optional[np.ndarray] = None,
             seed_angles: Optional[np.ndarray] = None) -> IKSolution:
    """Joint angles putting `arm_model`'s gripper at `ee_pose`.

    Args:
        arm_model: short name registered in `registry.ARM_SPECS`.
        ee_pose: (4, 4) target gripper pose in the unified convention.
        base_pose: (4, 4) pose of the arm's base link in the same frame as `ee_pose`. None
            means `ee_pose` is already in the arm base frame.
        seed_angles: (n_arm_joints,) starting point. Without one, each joint starts at the
            midpoint of its bounds, so an unbounded solve never leaves the limits behind.
    """
    spec = get_arm_spec(arm_model)
    chain, idx_of_arm = load_arm_chain(arm_model)

    ee_pose = np.asarray(ee_pose, dtype=np.float64)
    assert ee_pose.shape == (4, 4), f"ee_pose must be (4,4), got {ee_pose.shape}"
    if base_pose is not None:
        base_pose = np.asarray(base_pose, dtype=np.float64)
        assert base_pose.shape == (4, 4), f"base_pose must be (4,4), got {base_pose.shape}"
        ee_pose = np.linalg.inv(base_pose) @ ee_pose
    target = ee_pose @ np.linalg.inv(_convention(spec))

    init = np.zeros(len(chain.links))
    for i, link in enumerate(chain.links):
        bounds = getattr(link, "bounds", None)
        if bounds is not None and np.isfinite(bounds[0]) and np.isfinite(bounds[1]):
            init[i] = 0.5 * (bounds[0] + bounds[1])
    if seed_angles is not None:
        seed = np.asarray(seed_angles, dtype=np.float64).reshape(-1)
        assert seed.shape[0] == spec.n_arm_joints, (
            f"{arm_model!r} expects {spec.n_arm_joints} seed angles, got {seed.shape[0]}"
        )
        init[list(idx_of_arm)] = np.clip(seed, *joint_limits(arm_model))

    target_pos, target_rot = target[:3, 3], target[:3, :3]
    q = chain.inverse_kinematics(
        target_position=target_pos,
        target_orientation=target_rot,
        orientation_mode="all",
        initial_position=init,
    )

    # Errors are measured in the URDF frame. The convention rotation is a similarity transform,
    # so both the distance and the rotation angle are identical in the unified frame.
    reached = np.asarray(chain.forward_kinematics(q), dtype=np.float64)
    delta = Rotation.from_matrix(reached[:3, :3] @ target_rot.T)
    return IKSolution(
        joint_angles=np.array([q[i] for i in idx_of_arm], dtype=np.float64),
        position_error=float(np.linalg.norm(reached[:3, 3] - target_pos)),
        orientation_error=float(np.degrees(delta.magnitude())),
    )


# Batched damped-least-squares solver using the chain's analytic geometric Jacobian.

_EYE3 = np.eye(3)

# Longest joint-space step a single iteration may take, radians. Damped least squares is a
# local linearisation, so an unbounded step overshoots and oscillates far from the target.
_MAX_STEP = 0.4


@dataclass(frozen=True)
class IKBatchSolution:
    """`solve_ik_batch`'s answer for a whole batch; the arrays line up with its input."""

    joint_angles: np.ndarray  # (B, n_arm_joints) radians
    position_error: np.ndarray  # (B,) metres
    orientation_error: np.ndarray  # (B,) degrees

    def reached(self, *, position_tol: float = 0.005,
                orientation_tol: float = 2.0) -> np.ndarray:
        """(B,) boolean mask of the targets that were met."""
        return ((self.position_error <= position_tol)
                & (self.orientation_error <= orientation_tol))


@functools.lru_cache(maxsize=8)
def _ee_chain(arm_model: str) -> tuple[ArmSpec, tuple]:
    """The joints from the arm base to `spec.ee_link_name`, reduced to constants.

    Each step is (kind, origin, axis, skew, skew_squared, column, fixed_value). `column` indexes
    the joint's angle in an (B, n_arm_joints) array, or -1 for a joint the caller does not
    actuate. The skew matrices are Rodrigues' constants for the fixed joint axis;
    `_chain_fk` combines them with each joint angle's sine and cosine.
    """
    spec = get_arm_spec(arm_model)
    chains = arm_kinematics(arm_model).chains
    assert spec.ee_link_name in chains, (
        f"{arm_model!r}: {spec.ee_link_name!r} is not under {spec.base_link_name!r}"
    )
    column = {name: i for i, name in enumerate(spec.arm_joints)}
    steps = []
    for joint in chains[spec.ee_link_name]:
        origin = np.asarray(joint.origin if joint.origin is not None else np.eye(4),
                            dtype=np.float64)
        axis = (np.asarray(joint.axis, dtype=np.float64) if joint.axis is not None
                else np.array([0.0, 0.0, 1.0]))
        axis = axis / max(float(np.linalg.norm(axis)), 1e-12)
        skew = np.array([[0.0, -axis[2], axis[1]],
                         [axis[2], 0.0, -axis[0]],
                         [-axis[1], axis[0], 0.0]])
        steps.append((joint.type, origin, axis, skew, skew @ skew,
                      column.get(joint.name, -1),
                      float(spec.extra_fixed_cfg.get(joint.name, 0.0))))
    return spec, tuple(steps)


def _chain_fk(steps: tuple, q: np.ndarray) -> tuple[np.ndarray, np.ndarray, list]:
    """(B,3,3) and (B,3) end-effector pose, plus each actuated joint's world axis and origin.

    A joint's axis and origin are read after its fixed origin transform and before its own
    motion, which neither moves the origin nor turns the axis — so one forward pass yields
    everything the Jacobian needs.
    """
    B = q.shape[0]
    R = np.tile(np.eye(3), (B, 1, 1))
    t = np.zeros((B, 3))
    columns = []
    for kind, origin, axis, skew, skew2, column, fixed in steps:
        t = t + R @ origin[:3, 3]
        R = R @ origin[:3, :3]
        if kind == "fixed":
            continue
        value = q[:, column] if column >= 0 else np.full(B, fixed)
        world_axis = R @ axis
        if kind == "prismatic":
            columns.append(("p", column, world_axis, None))
            t = t + world_axis * value[:, None]
        else:
            columns.append(("r", column, world_axis, t.copy()))
            # Build the joint rotation with Rodrigues' formula, then compose it with the chain.
            joint_rot = (_EYE3 + np.sin(value)[:, None, None] * skew
                         + (1.0 - np.cos(value))[:, None, None] * skew2)
            R = R @ joint_rot
    return R, t, columns


def _jacobian(columns: list, p_ee: np.ndarray, n_joints: int) -> np.ndarray:
    """(B,6,n) geometric Jacobian: a revolute column is z x (p_ee - p), a prismatic one is z."""
    J = np.zeros((p_ee.shape[0], 6, n_joints))
    for kind, column, axis, origin in columns:
        if column < 0:
            continue
        if kind == "r":
            lever = p_ee - origin
            J[:, 0, column] = axis[:, 1] * lever[:, 2] - axis[:, 2] * lever[:, 1]
            J[:, 1, column] = axis[:, 2] * lever[:, 0] - axis[:, 0] * lever[:, 2]
            J[:, 2, column] = axis[:, 0] * lever[:, 1] - axis[:, 1] * lever[:, 0]
            J[:, 3:, column] = axis
        else:
            J[:, :3, column] = axis
    return J


def _pose_error(target_pos: np.ndarray, target_rot: np.ndarray,
                pos: np.ndarray, rot: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(B,6) twist from the current pose to the target, plus its distance and angle.

    The rotational twist is the skew-symmetric half of the error matrix.
    The orientation angle used for the stopping tolerance is computed from its trace.
    """
    error = target_rot @ np.transpose(rot, (0, 2, 1))
    skew = 0.5 * np.stack([error[:, 2, 1] - error[:, 1, 2],
                           error[:, 0, 2] - error[:, 2, 0],
                           error[:, 1, 0] - error[:, 0, 1]], axis=1)
    trace = error[:, 0, 0] + error[:, 1, 1] + error[:, 2, 2]
    angle = np.degrees(np.arccos(np.clip(0.5 * (trace - 1.0), -1.0, 1.0)))
    twist = np.concatenate([target_pos - pos, skew], axis=1)
    return twist, np.linalg.norm(twist[:, :3], axis=1), angle


def _descend(steps: tuple, target_pos: np.ndarray, target_rot: np.ndarray, q: np.ndarray,
             bounds: tuple[np.ndarray, np.ndarray], max_iters: int,
             position_tol: float, orientation_tol: float) -> np.ndarray:
    """Damped least squares from `q`, every target at once, clamped to the joint bounds.

    Targets drop out of the batch as they converge, so the long tail of iterations that a few
    hard targets need is not paid for by the many that finished in a dozen.
    """
    lower, upper = bounds
    answer = q.copy()
    active = np.arange(q.shape[0])
    for _ in range(max_iters):
        rot, pos, columns = _chain_fk(steps, q)
        twist, dist, angle = _pose_error(target_pos, target_rot, pos, rot)
        done = (dist <= position_tol) & (angle <= orientation_tol)
        if done.any():
            answer[active[done]] = q[done]
            live = ~done
            active, q, target_pos, target_rot = (active[live], q[live],
                                                 target_pos[live], target_rot[live])
            if not len(active):
                return answer
            twist, pos = twist[live], pos[live]
            columns = [(kind, col, axis[live], None if origin is None else origin[live])
                       for kind, col, axis, origin in columns]
        J = _jacobian(columns, pos, q.shape[1])
        # Damping grows with the residual: heavy while far away, where the linearisation is
        # worst and singular directions would otherwise blow the step up, and light on
        # approach, where it would otherwise stall short of the tolerance.
        damping = 1e-6 + 1e-2 * (twist ** 2).sum(axis=1)
        A = J @ np.transpose(J, (0, 2, 1)) + damping[:, None, None] * np.eye(6)
        step = (np.transpose(J, (0, 2, 1)) @ np.linalg.solve(A, twist[..., None]))[..., 0]
        size = np.linalg.norm(step, axis=1, keepdims=True)
        step *= np.minimum(1.0, _MAX_STEP / np.maximum(size, 1e-12))
        q = np.clip(q + step, lower, upper)
    answer[active] = q
    return answer


def _final_error(steps: tuple, target_pos: np.ndarray, target_rot: np.ndarray,
                 q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The distance and angle actually reached, the angle taken exactly via scipy."""
    rot, pos, _ = _chain_fk(steps, q)
    delta = Rotation.from_matrix(target_rot @ np.transpose(rot, (0, 2, 1)))
    return np.linalg.norm(target_pos - pos, axis=1), np.degrees(delta.magnitude())


def solve_ik_batch(
    arm_model: str,
    ee_poses: np.ndarray,
    *,
    seed_angles: Optional[np.ndarray] = None,
    position_tol: float = 0.001,
    orientation_tol: float = 0.5,
    max_iters: int = 80,
    restarts: int = 3,
    rng: Optional[np.random.Generator] = None,
) -> IKBatchSolution:
    """Joint angles putting `arm_model`'s gripper at each of `ee_poses`, solved together.

    Args:
        arm_model: short name registered in `registry.ARM_SPECS`.
        ee_poses: (B, 4, 4) target gripper poses in the unified convention, in the arm base
            frame.
        seed_angles: (B, n_arm_joints) starting point. Without one, every target starts at the
            midpoint of the joint bounds, as `solve_ik` does.
        position_tol, orientation_tol: what counts as reached, and when to stop descending.
        max_iters: damped-least-squares steps per attempt.
        restarts: how many times to retry the targets still short of the tolerance, from a
            random point inside the joint bounds. Only the unfinished ones are retried, and a
            retry is kept only if it lands closer than what it replaces.
        rng: source of the restart seeds.
    """
    spec, steps = _ee_chain(arm_model)
    ee_poses = np.asarray(ee_poses, dtype=np.float64)
    assert ee_poses.ndim == 3 and ee_poses.shape[1:] == (4, 4), (
        f"ee_poses must be (B, 4, 4), got {ee_poses.shape}"
    )
    B = ee_poses.shape[0]
    rng = np.random.default_rng() if rng is None else rng

    target = ee_poses @ np.linalg.inv(_convention(spec))
    target_pos, target_rot = target[:, :3, 3], target[:, :3, :3]
    lower, upper = joint_limits(arm_model)

    if seed_angles is None:
        q = np.tile(0.5 * (lower + upper), (B, 1))
    else:
        q = np.asarray(seed_angles, dtype=np.float64).reshape(B, -1)
        assert q.shape[1] == spec.n_arm_joints, (
            f"{arm_model!r} expects {spec.n_arm_joints} seed angles, got {q.shape[1]}"
        )
        q = np.clip(q, lower, upper)

    best = _descend(steps, target_pos, target_rot, q, (lower, upper), max_iters,
                    position_tol, orientation_tol)
    best_dist, best_angle = _final_error(steps, target_pos, target_rot, best)

    for _ in range(restarts):
        short = (best_dist > position_tol) | (best_angle > orientation_tol)
        if not short.any():
            break
        idx = np.flatnonzero(short)
        retry = _descend(steps, target_pos[idx], target_rot[idx],
                         rng.uniform(lower, upper, size=(len(idx), spec.n_arm_joints)),
                         (lower, upper), max_iters, position_tol, orientation_tol)
        dist, angle = _final_error(steps, target_pos[idx], target_rot[idx], retry)
        better = idx[dist < best_dist[idx]]
        keep = dist < best_dist[idx]
        best[better] = retry[keep]
        best_dist[better], best_angle[better] = dist[keep], angle[keep]

    return IKBatchSolution(joint_angles=best, position_error=best_dist,
                           orientation_error=best_angle)
