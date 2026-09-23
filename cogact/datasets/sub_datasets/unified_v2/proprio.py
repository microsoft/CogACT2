"""Reading state / action / gripper / calibration out of one episode's h5."""

import io
import os

import h5py
import numpy as np
from scipy.spatial.transform import Rotation as R

from cogact.overwatch import initialize_overwatch

overwatch = initialize_overwatch(__name__)

# Above this, `h5_read_mode='bytes'` falls back to a normal file-backed open.
# The whole point of `bytes` is that these files are small enough that one
# sequential read beats a handful of seeks; a leaf whose h5 is 100 MB would
# instead put 100 MB per worker into RSS to save nothing. Measured sizes on this
# corpus: aloha 0.2 MB, RoboMIND2.0 ~1 MB, DROID ~15 MB, CALVIN ~20 MB.
BYTES_MODE_MAX_BYTES = 32 << 20

# Tolerances for deciding a stored extrinsic is a usable rigid transform.
_ORTHO_TOL = 1e-3    # ||R R^T - I||_inf
_DET_TOL = 1e-2      # |det(R) - 1|
_COND_MAX = 1e6      # cond(T44)

# Where the supervision target comes from: WHICH array (state vs action) and
# WHICH row (same instant as t, or the next one). The reference row is always
# `state[t]`, for all four.
#
#   state_same / state_next     state[t] / state[t+1]   (the latter is v1's default)
#   action_same / action_next   action[t] / action[t+1]
#
# Which action row is the "next-step target" is a measurement, not a convention.
# On RoboTwin2.0/aloha-agilex v3.0, over 5757 frames of the moving arm (the idle
# arm makes every one of these ~0), |a[i]-s[i]| = 1.96 mm vs |a[i]-s[i+1]| =
# 5.28 mm over a 5.32 mm step: the recorded command at i is the setpoint held AT
# i, so `action_next` is the analogue of `state_next`.
#
# There is deliberately no "auto": which channel carries a leaf's label is a fact
# about that leaf, and guessing per sample is how one dataset ends up with two
# label conventions.
ACTION_SOURCES = ("state_same", "state_next", "action_same", "action_next")


def uses_action_channel(action_source):
    return action_source.startswith("action")


def decode(x):
    """Decode an h5 scalar/bytes/np-bytes into a python str."""
    if isinstance(x, bytes):
        return x.decode("utf-8")
    if isinstance(x, np.ndarray) and x.dtype.kind in ("S", "O"):
        return decode(x.item()) if x.shape == () else [decode(v) for v in x]
    if isinstance(x, np.bytes_):
        return x.decode("utf-8")
    return x


def decode_list(arr):
    """Decode an h5 1-D string dataset into a list[str]."""
    return [decode(v) for v in arr]


def parse_meta(h5_path):
    """Read the self-describing meta groups from one h5."""
    with h5py.File(h5_path, "r") as f:
        m = f["meta"]
        meta = {"attrs": {k: decode(v) for k, v in m.attrs.items()}}

        end_names = decode_list(m["end_space/names"][:])
        meta["end_names"] = end_names
        meta["n_arm"] = len(end_names)
        meta["end_state_fields"] = decode_list(m["end_space/state_fields"][:])
        meta["end_action_fields"] = (
            decode_list(m["end_space/action_fields"][:])
            if m["end_space/action_fields"].size > 0 else []
        )
        meta["end_state_pose_reference"] = (
            decode(m["end_space/state_pose_reference"][()])
            if "end_space/state_pose_reference" in m else "robot"
        )

        if "camera_space" in m:
            meta["cam_names"] = decode_list(m["camera_space/names"][:])
            meta["n_cam"] = len(meta["cam_names"])
            meta["extrinsic_direction"] = (
                decode(m["camera_space/extrinsic_direction"][()])
                if "extrinsic_direction" in m["camera_space"] else "base_T_cam"
            )
            meta["extrinsic_reference"] = (
                decode(m["camera_space/extrinsic_reference"][()])
                if "extrinsic_reference" in m["camera_space"] else "robot"
            )
        else:
            meta["cam_names"], meta["n_cam"] = [], 0
            meta["extrinsic_direction"] = "base_T_cam"

        if "actuator_space" in m:
            meta["act_names"] = decode_list(m["actuator_space/names"][:])
            meta["act_types"] = decode_list(m["actuator_space/types"][:])
        else:
            meta["act_names"], meta["act_types"] = [], []

        meta["has_extrinsic"] = "state/camera_space/extrinsic" in f
        meta["has_intrinsic"] = "state/camera_space/intrinsic" in f
    return meta


def arm_side(end_names, k):
    """Map arm ``k`` to LEFT / RIGHT.

    Single-arm corpora carry no side token and are mapped to LEFT by
    convention -- the same rule ``robotwin_v2.py`` uses.
    """
    name = end_names[k].lower()
    if "left" in name:
        return "LEFT"
    if "right" in name:
        return "RIGHT"
    return "LEFT" if k == 0 else "RIGHT"


def classify_extrinsic(t44):
    """Why this 4x4 is unusable as a rigid transform, or ``None`` if it is fine."""
    if not np.all(np.isfinite(t44)):
        return "nonfinite"
    if np.abs(t44[:3, :4]).max() < 1e-12:
        return "all_zero"
    rot = t44[:3, :3]
    if np.abs(rot.T @ rot - np.eye(3)).max() > _ORTHO_TOL:
        return "not_orthonormal"
    det = float(np.linalg.det(rot))
    if abs(det - 1.0) > _DET_TOL:
        return "reflection" if det < 0 else "det_not_one"
    if np.linalg.cond(t44) > _COND_MAX:
        return "ill_conditioned"
    return None


def validate_extrinsics(ext44, cam_names):
    """``(C,)`` validity mask + per-camera reason for one frame's ``(C, 4, 4)``."""
    n_cam = ext44.shape[0]
    valid = np.ones((n_cam,), dtype=bool)
    reasons = {}
    for c in range(n_cam):
        why = classify_extrinsic(ext44[c])
        if why is not None:
            valid[c] = False
            reasons[cam_names[c] if c < len(cam_names) else f"cam{c}"] = why
    return valid, reasons


class ProprioReader:
    """Opens one h5 at a time and turns the sample's window into arrays.

    The handle is cached because consecutive samples from one worker often land
    in the same episode.
    """

    def __init__(self, *, spec_name, pose_source, action_source, add_state_gripper=False,
                 h5_read_mode="file"):
        if pose_source not in ("unified", "raw"):
            raise ValueError(
                f"[{spec_name}] pose_source must be unified|raw, got {pose_source!r}")
        if action_source not in ACTION_SOURCES:
            raise ValueError(
                f"[{spec_name}] action_source must be one of {list(ACTION_SOURCES)}, "
                f"got {action_source!r}")
        if h5_read_mode not in ("file", "bytes"):
            raise ValueError(
                f"[{spec_name}] h5_read_mode must be file|bytes, got {h5_read_mode!r}")
        self.spec_name = spec_name
        self.pose_source = pose_source
        self.action_source = action_source
        self.add_state_gripper = bool(add_state_gripper)
        self.h5_read_mode = h5_read_mode
        self._handle = None
        self._open_episode = None

    # ------------------------------------------------------------------ #
    def open(self, episode_id, path):
        if self._open_episode != episode_id:
            self.close()
            self._handle = self._open_file(path)
            self._open_episode = episode_id
        return self._handle

    def _open_file(self, path):
        """``h5py.File`` over the path, or over the whole file read into memory."""
        if self.h5_read_mode != "bytes":
            return h5py.File(path, "r")
        try:
            if os.path.getsize(path) > BYTES_MODE_MAX_BYTES:
                return h5py.File(path, "r")
        except OSError:
            return h5py.File(path, "r")
        with open(path, "rb") as fp:
            buf = fp.read()
        return h5py.File(io.BytesIO(buf), "r")

    def close(self):
        if self._handle is not None:
            try:
                self._handle.close()
            except Exception:
                pass
        self._handle, self._open_episode = None, None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    # ------------------------------------------------------------------ #
    @staticmethod
    def n_frames(f):
        return int(f["state/end_space/pose"].shape[0])

    def _pose_path(self, f, group):
        """``<group>/end_space/pose[_unified]``, falling back to raw pose."""
        preferred = f"{group}/end_space/" + (
            "pose_unified" if self.pose_source == "unified" else "pose")
        if preferred in f:
            return preferred
        raw = f"{group}/end_space/pose"
        return raw if raw in f else None

    @staticmethod
    def _quat_to_matrix(pose, n_arm):
        """``(T, K, 7)`` xyzw -> ``(T, K, 3, 3)``."""
        quat = pose[..., 3:7]
        return np.stack(
            [R.from_quat(quat[:, k, :]).as_matrix() for k in range(n_arm)], axis=1)

    def read_window(self, f, meta, src_idx):
        """State (+ optional explicit action) for exactly the rows in ``src_idx``."""
        n_arm = meta["n_arm"]
        lo, hi = int(src_idx[0]), int(src_idx[-1]) + 1
        take = np.asarray(src_idx, dtype=np.int64) - lo

        state = {}
        spath = self._pose_path(f, "state")
        pose = np.asarray(f[spath][lo:hi])[take]          # (T, K, 7) xyzw
        state["xyz"] = pose[..., :3]
        state["rot"] = self._quat_to_matrix(pose, n_arm)
        if "state/actuator_space/value" in f:
            state["grip"] = np.asarray(f["state/actuator_space/value"][lo:hi])[take]

        action = {}
        # The gripper is read whatever `action_source` says: it is a different
        # channel from the pose and a leaf can have one without the other.
        if "action/actuator_space/value" in f:
            action["grip"] = np.asarray(f["action/actuator_space/value"][lo:hi])[take]
        if uses_action_channel(self.action_source):
            apath = self._pose_path(f, "action")
            apose = np.asarray(f[apath][lo:hi])[take] if apath is not None else None
            if apose is None or apose.shape[:2] != pose.shape[:2] or apose.shape[-1] < 7:
                raise ValueError(
                    f"[{self.spec_name}] action_source={self.action_source!r} but this "
                    f"episode has no usable action/end_space/pose[_unified] of shape "
                    f"{pose.shape[:2] + (7,)}. Declare a state_* source for this leaf."
                )
            action["xyz"] = apose[..., :3]
            action["rot"] = self._quat_to_matrix(apose, n_arm)
            action["path"] = apath
        return dict(state=state, action=action, n_arm=n_arm)

    # Action types whose reference row is the *current* row i, so a target that
    # equals the reference cancels to exactly zero. `abs` and the `*_init` types
    # reference the chunk's frame 0 instead and do not cancel.
    _PREV_REFERENCED_TYPES = ("global_prev", "local_prev", "sub_prev",
                              "sub_prev_delta_rot")

    def probe_action_channel(self, path, meta,
                             translation_action_from_state_type=None,
                             rotation_action_from_state_type=None):
        """Validate an ``action_*`` source against a whole episode, once, at build time."""
        if not uses_action_channel(self.action_source):
            return None
        with h5py.File(path, "r") as f:
            apath = self._pose_path(f, "action")
            if apath is None:
                raise ValueError(
                    f"[{self.spec_name}] action_source={self.action_source!r} but {path} "
                    f"has no action/end_space/pose[_unified]. Declare a state_* source."
                )
            apose = np.asarray(f[apath][:])
            spose = np.asarray(f[self._pose_path(f, "state")][:])
            if apose.shape != spose.shape:
                raise ValueError(
                    f"[{self.spec_name}] action {apose.shape} and state {spose.shape} "
                    f"disagree in shape; this leaf does not match the unified format."
                )
            identical = bool(np.array_equal(apose, spose))
            if identical:
                self._report_identical_action(path, apath,
                                              translation_action_from_state_type,
                                              rotation_action_from_state_type)
            return {"action_path": apath,
                    "identical_to_state": identical,
                    "max_abs_diff_vs_state": float(np.abs(apose - spose).max())}

    def _report_identical_action(self, path, apath, trans_type, rot_type):
        """Raise on the all-zero combination, warn on the merely redundant ones."""
        prev_referenced = [
            name for name in (trans_type, rot_type)
            if name is not None and name in self._PREV_REFERENCED_TYPES
        ]
        if self.action_source == "action_same" and prev_referenced:
            raise ValueError(
                f"[{self.spec_name}] action_source='action_same' with "
                f"{'/'.join(prev_referenced)} action type(s), but {apath} is "
                f"bit-identical to the state in {os.path.basename(path)}. Target and "
                f"reference are then the same row, so TRANS is identically 0 and ROT is "
                f"a constant identity for every step -- the pose labels read as 'stay "
                f"put' over the whole dataset (GRIPPER still varies, so the loss would "
                f"go down while the pose head learns nothing). Use 'action_next' "
                f"(equivalent to 'state_next' on this leaf) or a non-prev action type."
            )
        if self.action_source == "action_next":
            detail = ("targets action[i+1] against state[i], which on this leaf is "
                      "numerically identical to action_source='state_next'")
        else:
            detail = ("targets the current pose rather than a next-step one, so the "
                      "labels carry no lookahead")
        overwatch.warning(
            f"[{self.spec_name}] {apath} is bit-identical to the state (the exporter "
            f"copied it). action_source={self.action_source!r} {detail}. Proceeding -- "
            f"this is a property of the leaf, not an error."
        )

    def chunk_gripper(self, window, k, n_rows):
        """The gripper channel the ACTION rows come from.

        Preferring ``action/`` is the v1 behaviour and is kept on purpose: it is
        the commanded gripper, which is the right thing for an action.
        """
        grip = window["action"].get("grip")
        if grip is None:
            grip = window["state"].get("grip")
        if grip is None:
            return np.zeros((n_rows, 1), dtype=np.float64)
        return np.asarray(grip)[:, k][:, None]

    def state_gripper(self, window, k):
        """The gripper at t0 for the STATE row, or ``None`` when not emitted."""
        if not self.add_state_gripper:
            return None
        grip = window["state"].get("grip")
        if grip is None:
            return None
        return np.asarray(grip)[:1, k][:, None]

    # ------------------------------------------------------------------ #
    def read_camera_frame(self, f, meta, file_frame):
        """Intrinsic/cam2world/validity for ONE frame, as ``(C, ...)`` stacks."""
        cam = {}
        if "state/camera_space/intrinsic" in f:
            cam["intrinsic"] = np.asarray(f["state/camera_space/intrinsic"][file_frame])
        if "state/camera_space/extrinsic" not in f:
            return cam

        dset = f["state/camera_space/extrinsic"]
        # Kept rigid on purpose: one storage layout for the whole corpus, and an
        # episode that deviates fails here rather than training on a wrong frame.
        if dset.ndim != 4 or tuple(dset.shape[-2:]) != (3, 4):
            raise ValueError(
                f"[{self.spec_name}] extrinsic has shape {tuple(dset.shape)}; the "
                f"unified format requires (T, C, 3, 4)."
            )
        ext34 = np.asarray(dset[file_frame])                       # (C, 3, 4)
        n_cam = ext34.shape[0]
        ext44 = np.tile(np.eye(4, dtype=ext34.dtype), (n_cam, 1, 1))
        ext44[..., :3, :4] = ext34

        valid, reasons = validate_extrinsics(ext44, meta["cam_names"])
        # Neutralise the bad ones so no inversion can produce inf/NaN; the mask,
        # not the value, is what tells downstream to ignore them.
        ext44[~valid] = np.eye(4, dtype=ext44.dtype)

        if meta.get("extrinsic_direction", "base_T_cam") == "base_T_cam":
            cam["cam2world"] = ext44          # stored is already cam2world
        else:
            cam["cam2world"] = np.linalg.inv(ext44)
        cam["valid"] = valid
        cam["invalid_reasons"] = reasons
        return cam
