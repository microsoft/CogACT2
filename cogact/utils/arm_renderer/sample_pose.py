"""Sample end-effector poses an arm can reach, and the joint angles that reach them.

Two methods draw the candidate poses. `"anchor"`, the default, jitters around gripper poses
clustered out of a dataset; see `sample_anchor`. `"box"` draws uniformly from measured reachable
cuboids; see `sample_reach_box`. Whichever draws them, the candidates go through the same loop
here: solve IK, keep what reached, redraw the shortfall.

The two live in different frames. Anchors are stored in the robot's canonical base frame —
+x forward, whichever way the URDF happens to face — because pooling a rig's two arms reflects
them across the plane y = 0. Kinematics works in the URDF's own base frame. `PoseAnchors.
mount_rotation` is the difference, one row per arm since a rig may bolt its two arms on facing
different ways, and everything this module hands out is in the URDF frame, so a caller can pass
it straight to `forward_kinematics` or to a renderer.

`sample_arm_pose` always returns `n` poses, filling any shortfall with a fallback pose and
reporting it in `ArmSample.n_fallback`, which is worth checking. `sample_bimanual_pose` samples
the two arms independently, so it also drops the pairs that run into each other — see
`require_separation` there.
"""
from __future__ import annotations

import functools
import warnings
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
from scipy.spatial.transform import Rotation
from yourdfpy import URDF

from . import sample_anchor, sample_reach_box
from .kinematics import arm_kinematics, forward_kinematics, solve_ik_batch
from .registry import arm_model_of, get_arm_spec
from .sample_anchor import (DEFAULT_ANCHOR_DATASET, DEFAULT_ANCHOR_JITTER_DEG,
                            DEFAULT_ANCHOR_JITTER_M, DEFAULT_ANCHOR_K, load_pose_anchors)
from .sample_reach_box import REACH_BOXES
from .urdf import link_oriented_boxes

# Oversample to reduce repeated IK/separation rejection rounds, padding small requests
# for efficient batches. Any remaining shortfall is redrawn.
_IK_OVERSAMPLE = 1.15
_SEPARATION_OVERSAMPLE = 1.85
_OVERSAMPLE_PAD = 8


@dataclass(frozen=True)
class ArmSample:
    """`n` poses one arm can reach, in its own base frame.

    joint_angles: (n, n_arm_joints) radians.
    ee_in_base: (n, 4, 4) gripper pose in the unified convention, in the arm's URDF base frame.
        This is where `joint_angles` actually puts the gripper, not the target that was drawn:
        the two differ by the IK residual, which is under a millimetre on some arms and
        centimetres on others, and a label has to agree with the pixels either way.
    gripper_value: (n,) in [0, 1].
    box_index: (n,) which source entry each pose came from — the `REACH_BOXES` entry under
        `method="box"`, the anchor index under `method="anchor"`; -1 for a fallback pose.
    ik_pass_rate: candidates whose IK reached the target, over candidates tried. Counts every
        pass, including the surplus that over-drawing produced and the sampler then dropped.
    n_fallback: how many poses are the fallback pose because the retry budget ran out. Worth
        checking — a batch that fills most of itself this way has collapsed onto one pose.
    """

    joint_angles: np.ndarray
    ee_in_base: np.ndarray
    gripper_value: np.ndarray
    box_index: np.ndarray
    ik_pass_rate: float
    n_fallback: int = 0


@dataclass(frozen=True)
class BimanualSample:
    """`n` two-arm configurations in a root frame midway between the shoulders.

    Root axes are +x robot forward, +y robot left, +z up, and its origin is the midpoint of the
    two base links, which is what a camera looking at the robot is framed on.

    Fields are keyed by arm model, matching the `{arm_model: ArmPose}` the renderers take.
    `shoulder_in_root` becomes an `ArmPose.base_in_camera` once the root is placed in a camera
    frame, and `ee_in_root` is the same configuration read as a pair of gripper poses.
    `ee_in_base` is the only frame the reach boxes are expressed in, so it is the only one a
    sampled position can be checked against — the toe-in yaw moves the two apart by a few
    centimetres.
    """

    shoulder_in_root: dict[str, np.ndarray]
    ee_in_root: dict[str, np.ndarray]
    ee_in_base: dict[str, np.ndarray]
    joint_angles: dict[str, np.ndarray]
    gripper_value: dict[str, np.ndarray]
    ik_pass_rate: dict[str, float]
    n_fallback: dict[str, int]
    # configurations a y-plane separated, over configurations drawn; like `ik_pass_rate` it
    # counts every pass, not just the ones that fitted into the request.
    separation_pass_rate: float = 1.0


def _rigid(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    """(n,4,4) from (n,3,3) rotations and (n,3) translations."""
    T = np.tile(np.eye(4), (rotation.shape[0], 1, 1))
    T[:, :3, :3] = rotation
    T[:, :3, 3] = translation
    return T


def _y_span(arm_model: str, joint_angles: np.ndarray, gripper_value: np.ndarray,
            shoulder_in_root: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(min, max) of the arm's extent along the root frame's y axis, per configuration.

    Row 1 of a link's transform is the world y axis written in that link's coordinates, so a
    point's height along y is that row dotted with it. For a box the extreme is analytic: the
    centre, plus the extent taken along whichever corner the direction picks — no vertex to
    enumerate. Boxes contain their links, so the span is an outer bound and the separation test
    built on it stays a proof.
    """
    links, centres, axes, extents = link_oriented_boxes(arm_model)
    link_T = arm_kinematics(arm_model).link_transforms(joint_angles, gripper_value)
    W = shoulder_in_root[:, None] @ np.stack([link_T[link] for link in links], axis=1)
    row = W[:, :, 1, :3]  # (B, K, 3)
    centre = np.einsum("bkj,kj->bk", row, centres) + W[:, :, 1, 3]
    reach = np.einsum("bki,ki->bk", np.abs(np.einsum("bkj,kji->bki", row, axes)), extents)
    return (centre - reach).min(axis=1), (centre + reach).max(axis=1)

@functools.lru_cache(maxsize=8)
def _home_pose(arm_model: str) -> tuple[np.ndarray, np.ndarray]:
    """(joint_angles, ee_in_base) with every joint at zero, the `"box"` method's fallback."""
    angles = np.zeros(get_arm_spec(arm_model).n_arm_joints)
    return angles, forward_kinematics(arm_model, angles)


@functools.lru_cache(maxsize=16)
def _anchor_fallback_pose(arm_model: str, dataset: str, k: int,
                          mirror: bool) -> tuple[np.ndarray, np.ndarray]:
    """(joint_angles, ee_in_base) at the heaviest anchor, the `"anchor"` method's fallback.

    Solved once and cached. The joint angles are whatever the solver converged to and the pose
    is their forward kinematics, so the two agree even if it stopped short of the anchor.
    """
    anchors = load_pose_anchors(arm_model, dataset, k)
    if mirror:
        anchors = sample_anchor.mirrored(anchors)
    i = int(np.argmax(anchors.weight))
    target = np.eye(4)
    target[:3, :3] = anchors.rotation[i]
    target[:3, 3] = anchors.position[i]
    mount = sample_anchor.arm_mount(anchors, arm_model)
    solution = solve_ik_batch(arm_model, _to_urdf_base(target[None], mount),
                              restarts=8, max_iters=200, rng=np.random.default_rng(0))
    angles = solution.joint_angles[0]
    return angles, forward_kinematics(arm_model, angles)


def _to_urdf_base(poses: np.ndarray, mount_rotation: np.ndarray) -> np.ndarray:
    """(n,4,4) poses moved from the canonical base frame into the URDF's own.

    Applies the transpose of this arm's mount_rotation, which maps URDF base
    coordinates into the canonical frame. Translation and rotation share that transform.
    """
    T = np.eye(4)
    T[:3, :3] = np.asarray(mount_rotation, dtype=np.float64).T
    return T @ poses


def _fk_batch(arm_model: str, joint_angles: np.ndarray) -> np.ndarray:
    """(n,4,4) gripper poses in the URDF base frame, batched through `ArmKinematics`."""
    joint_angles = np.asarray(joint_angles, dtype=np.float64)
    if len(joint_angles) == 0:
        return np.zeros((0, 4, 4))
    spec = get_arm_spec(arm_model)
    T = arm_kinematics(arm_model).link_transforms(
        joint_angles, np.zeros(len(joint_angles)))[spec.ee_link_name]
    conv = np.eye(4)
    conv[:3, :3] = np.asarray(spec.ee_convention_R, dtype=np.float64)
    return T @ conv


@functools.lru_cache(maxsize=4)
def nominal_shoulder_gap(left_arm: str, right_arm: str) -> float:
    """Distance between the two arms' base links as the URDF has them, metres.

    Only meaningful for a rig whose URDF holds both arms. Two instances of a single-arm URDF
    share a base link and so measure zero; those take their spacing from the anchors instead.
    """
    left, right = get_arm_spec(left_arm), get_arm_spec(right_arm)
    assert left.urdf_path == right.urdf_path, (
        f"{left_arm!r} and {right_arm!r} come from different URDFs"
    )
    robot = URDF.load(str(left.urdf_path), load_meshes=False, build_scene_graph=True)
    origins = [np.asarray(robot.get_transform(frame_to=spec.base_link_name,
                                              frame_from=robot.base_link))[:3, 3]
               for spec in (left, right)]
    return float(np.linalg.norm(origins[0] - origins[1]))


def default_pose_method(arm_model: str) -> str:
    """`"anchor"` for models registered in ANCHOR_ARMS, otherwise `"box"`."""
    return "anchor" if arm_model_of(arm_model) in sample_anchor.ANCHOR_ARMS else "box"


def sample_arm_pose(
    arm_model: str,
    n: int,
    *,
    method: str = "anchor",
    anchor_dataset: str = DEFAULT_ANCHOR_DATASET,
    anchor_k: int = DEFAULT_ANCHOR_K,
    anchor_jitter_m: float = DEFAULT_ANCHOR_JITTER_M,
    anchor_jitter_deg: float = DEFAULT_ANCHOR_JITTER_DEG,
    box_weights: Optional[Sequence[float]] = None,
    max_tilt_deg: float = 60.0,
    max_roll_deg: float = 180.0,
    mirror: bool = False,
    position_tol: float = 0.001,
    orientation_tol: float = 0.5,
    restarts: int = 3,
    gripper_range: tuple[float, float] = (0.0, 1.0),
    rng: Optional[np.random.Generator] = None,
) -> ArmSample:
    """Sample `n` reachable poses for one arm, in its own URDF base frame.

    Always returns `n` poses. Any the retry budget could not find are the arm's fallback pose,
    marked with `box_index == -1`, counted in `n_fallback` and flagged by a `RuntimeWarning`.

    Args:
        arm_model: a registered arm instance whose robot has anchors or reach boxes.
        n: how many poses to return.
        method: `"anchor"` to jitter around clustered dataset poses, `"box"` to draw uniformly
            from measured reachable boxes.
        anchor_dataset, anchor_k: which anchor asset to load, `"anchor"` only.
        anchor_jitter_m: radius of the ball each anchor's position is jittered in, metres.
        anchor_jitter_deg: radius in degrees of the geodesic ball used for orientation jitter.
        box_weights: draw probability per reach box, `"box"` only, defaulting to each box's own
            `weight`.
        max_tilt_deg: how far the gripper's forward axis may lean off the box's nominal one,
            `"box"` only.
        max_roll_deg: how far it may spin about that axis, `"box"` only. The default half turn
            covers every distinct orientation of a parallel gripper.
        mirror: reflect the poses across the sagittal plane, so the arm reaches the other way.
        position_tol, orientation_tol: metres and degrees an IK solution may miss by.
        restarts: number of IK retries for missed targets, each from a fresh random configuration.
        gripper_range: bounds the gripper opening is drawn from.
    """
    assert n > 0, f"n must be positive, got {n}"
    assert method in ("anchor", "box"), f"unknown method {method!r}, expected 'anchor' or 'box'"
    rng = np.random.default_rng() if rng is None else rng

    if method == "anchor":
        assert anchor_jitter_m >= 0, f"anchor_jitter_m must be non-negative, got {anchor_jitter_m}"
        assert anchor_jitter_deg >= 0, (
            f"anchor_jitter_deg must be non-negative, got {anchor_jitter_deg}"
        )
        anchors = load_pose_anchors(arm_model, anchor_dataset, anchor_k)
        mount = sample_anchor.arm_mount(anchors, arm_model)
        if mirror:
            # in the canonical frame the anchors are stored in, where the sagittal plane is y = 0
            anchors = sample_anchor.mirrored(anchors)

        def draw(count):
            return sample_anchor.draw_candidates(anchors, count, anchor_jitter_m,
                                                 anchor_jitter_deg, rng)
    else:
        model = arm_model_of(arm_model)
        assert model in REACH_BOXES, (
            f"no reach boxes measured for {model!r}; known: {sorted(REACH_BOXES)}. "
            f"Every robot has pose anchors, so use the default method='anchor' instead."
        )
        boxes = REACH_BOXES[model]
        mount = np.eye(3)
        if mirror:
            boxes = tuple(sample_reach_box.mirrored(box) for box in boxes)
        weights = sample_reach_box.draw_weights(boxes, box_weights)

        def draw(count):
            return sample_reach_box.draw_candidates(boxes, weights, count, max_tilt_deg,
                                                    max_roll_deg, rng)

    angles, poses, chosen = [], [], []
    tried = n_sampled = n_passed = 0
    budget = 32 * n + 64  # tolerates an IK pass rate down to ~3%; the rest is filled below
    while n_sampled < n and tried < budget:
        want = n - n_sampled
        n_draw = min(int(np.ceil(want * _IK_OVERSAMPLE)) + _OVERSAMPLE_PAD, budget - tried)
        candidates, source_index = draw(n_draw)
        candidates = _to_urdf_base(candidates, mount)
        tried += n_draw
        solution = solve_ik_batch(arm_model, candidates, position_tol=position_tol,
                                  orientation_tol=orientation_tol, restarts=restarts,
                                  max_iters=40, rng=rng)
        passed = np.flatnonzero(solution.reached(position_tol=position_tol,
                                                 orientation_tol=orientation_tol))
        n_passed += len(passed)
        take = passed[:want]  # the surplus a deliberate over-draw produced is dropped here
        angles.append(solution.joint_angles[take])
        # The solution's own forward kinematics, not the target it was aimed at: what is drawn
        # is the joint angles, so this is the only pose that is guaranteed to match the picture.
        poses.append(_fk_batch(arm_model, solution.joint_angles[take]))
        chosen.append(source_index[take])
        n_sampled += len(take)

    shortfall = n - n_sampled
    if shortfall:
        if method == "anchor":
            fallback_angles, fallback_pose = _anchor_fallback_pose(arm_model, anchor_dataset,
                                                                   anchor_k, mirror)
        else:
            fallback_angles, fallback_pose = _home_pose(arm_model)
        angles.append(np.tile(fallback_angles, (shortfall, 1)))
        poses.append(np.tile(fallback_pose, (shortfall, 1, 1)))
        chosen.append(np.full(shortfall, -1))
        warnings.warn(
            f"{arm_model!r}: only {n_sampled} of {n} candidates reached the target within "
            f"{position_tol} m / {orientation_tol} deg after {tried} tries; the remaining "
            f"{shortfall} are the fallback pose. The {method} draw or the tolerances are "
            f"probably asking for poses this arm cannot make.",
            RuntimeWarning, stacklevel=2,
        )

    return ArmSample(
        joint_angles=np.concatenate(angles),
        ee_in_base=np.concatenate(poses),
        gripper_value=rng.uniform(*gripper_range, n),
        box_index=np.concatenate(chosen),
        ik_pass_rate=n_passed / tried,
        n_fallback=shortfall,
    )


def sample_bimanual_pose(
    n: int,
    *,
    arm_pair: tuple[str, str] = ("aloha_agilex_left", "aloha_agilex_right"),
    gap_range: Optional[tuple[float, float]] = None,
    toe_in_deg_range: tuple[float, float] = (-2.0, 2.0),
    require_separation: bool = True,
    rng: Optional[np.random.Generator] = None,
    **arm_kwargs,
) -> BimanualSample:
    """Sample `n` two-arm configurations, expressed in the root frame between the shoulders.

    Each arm is sampled independently in its own base frame, so the two grippers land wherever
    the draw puts them rather than at any particular separation. The right arm's poses are
    mirrored, which points both arms inward across the midline.

    `require_separation` keeps pairs separated by a plane y = const, with each arm
    wholly on one side. This guarantees non-intersection and also rejects pairs
    that interleave without touching.

    Args:
        n: how many configurations to return.
        arm_pair: (left, right) arm instances of one robot; `registry.arm_instance_pair` builds
            the pair, including for a robot whose URDF holds a single arm.
        gap_range: distance bounds between base links; defaults to 60–140% of the
            shoulder gap from anchors (anchor method) or the URDF (box method).
        toe_in_deg_range: how far the shoulders yaw toward each other; positive is inward, and
            one value is drawn per configuration and applied symmetrically.
        require_separation: keep only configurations whose arms a y-plane separates.
        **arm_kwargs: forwarded to `sample_arm_pose`.
    """
    left_arm, right_arm = arm_pair
    assert arm_model_of(left_arm) == arm_model_of(right_arm), (
        f"{left_arm!r} and {right_arm!r} are arms of different robots"
    )
    rng = np.random.default_rng() if rng is None else rng

    # Per-arm mounts map URDF base coordinates into the canonical root frame (+x forward, +y left).
    # Rendering and IK target conversion use the same mounts.
    if arm_kwargs.get("method", "anchor") == "anchor":
        anchors = load_pose_anchors(left_arm,
                                    arm_kwargs.get("anchor_dataset", DEFAULT_ANCHOR_DATASET),
                                    arm_kwargs.get("anchor_k", DEFAULT_ANCHOR_K))
        mounts = {arm: sample_anchor.arm_mount(anchors, arm) for arm in arm_pair}
        nominal = anchors.shoulder_gap_m
    else:
        mounts = {arm: np.eye(3) for arm in arm_pair}
        nominal = nominal_shoulder_gap(left_arm, right_arm)
    if gap_range is None:
        gap_range = (0.6 * nominal, 1.4 * nominal)
    assert 0 < gap_range[0] <= gap_range[1], f"gap_range must be positive, got {gap_range}"

    rounds: list[tuple[dict, dict, np.ndarray]] = []
    kept = drawn = n_separated = 0
    while kept < n:
        assert drawn < 32 * n + 64, (
            f"only {kept} of {n} configurations had their arms separated by a y-plane after "
            f"{drawn} draws; widen gap_range or pass require_separation=False"
        )
        want = n - kept
        draw = want if not require_separation else (
            int(np.ceil(want * _SEPARATION_OVERSAMPLE)) + _OVERSAMPLE_PAD)
        samples = {left_arm: sample_arm_pose(left_arm, draw, mirror=False, rng=rng, **arm_kwargs),
                   right_arm: sample_arm_pose(right_arm, draw, mirror=True, rng=rng, **arm_kwargs)}
        gap = rng.uniform(*gap_range, draw)
        toe_in = rng.uniform(*toe_in_deg_range, draw)
        zero = np.zeros(draw)
        # The left shoulder sits at +y, so yawing it inward is a negative rotation about +z.
        shoulders = {
            left_arm: _rigid(
                Rotation.from_euler("z", -toe_in, degrees=True).as_matrix() @ mounts[left_arm],
                np.stack([zero, gap / 2, zero], axis=1)),
            right_arm: _rigid(
                Rotation.from_euler("z", toe_in, degrees=True).as_matrix() @ mounts[right_arm],
                np.stack([zero, -gap / 2, zero], axis=1)),
        }
        if require_separation:
            left_lo, _ = _y_span(left_arm, samples[left_arm].joint_angles,
                                 samples[left_arm].gripper_value, shoulders[left_arm])
            _, right_hi = _y_span(right_arm, samples[right_arm].joint_angles,
                                  samples[right_arm].gripper_value, shoulders[right_arm])
            take = left_lo > right_hi
        else:
            take = np.ones(draw, dtype=bool)
        n_separated += int(take.sum())
        take[np.flatnonzero(take)[want:]] = False  # the deliberate over-draw is dropped here
        rounds.append((samples, shoulders, take))
        drawn += draw
        kept += int(take.sum())

    def gather(field):
        return {arm: np.concatenate([getattr(s[arm], field)[t] for s, _, t in rounds])
                for arm in arm_pair}

    shoulder_in_root = {arm: np.concatenate([sh[arm][t] for _, sh, t in rounds])
                        for arm in arm_pair}
    ee_in_base = gather("ee_in_base")
    box_index = gather("box_index")
    # every round drew as many candidates as it still needed, so weight its rate by that
    weight = np.array([len(t) for _, _, t in rounds], dtype=np.float64)
    return BimanualSample(
        shoulder_in_root=shoulder_in_root,
        ee_in_root={arm: shoulder_in_root[arm] @ ee_in_base[arm] for arm in arm_pair},
        ee_in_base=ee_in_base,
        joint_angles=gather("joint_angles"),
        gripper_value=gather("gripper_value"),
        ik_pass_rate={arm: float(np.average([s[arm].ik_pass_rate for s, _, _ in rounds],
                                            weights=weight)) for arm in arm_pair},
        n_fallback={arm: int((box_index[arm] < 0).sum()) for arm in arm_pair},
        separation_pass_rate=n_separated / drawn,
    )
