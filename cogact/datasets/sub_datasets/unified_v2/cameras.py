"""Which cameras to read, what each one means, and the fixed-width view stacks."""

import os

import numpy as np

from cogact.models.vl_encoder.feature_types import FeatureType
from cogact.utils.camera_utils import compute_fov, normalize_intrinsic, resize_intrinsic
from cogact.overwatch import initialize_overwatch

overwatch = initialize_overwatch(__name__)

# [fov(2), T_cam0_cam_i[:3, :].flatten()(12)]
VIEW_CAMERA_WIDTH = 14


def video_folder(camera_name):
    """Camera name -> video directory. ``video_<name>`` on all leaves."""
    return f"video_{camera_name}"


class CameraResolver:
    """Selection + per-view calibration stacks, at a fixed ``view_number`` width."""

    def __init__(self, *, spec_name, dataset_folder, meta, cameras,
                 camera_feature_types, view_number, action_space):
        self.spec_name = spec_name
        self.action_space = action_space
        self.view_number = int(view_number) if view_number else 0
        self.cameras = self._resolve(dataset_folder, meta, cameras, camera_feature_types)
        if not self.view_number:
            # `view_number=None` keeps v1's meaning: as many slots as this leaf
            # has cameras. Fine for a single-leaf run, unmixable across leaves.
            self.view_number = len(self.cameras)
        self.selected = [v["name"] for v in self.cameras]
        self.feature_types = [v["feature_type"] for v in self.cameras]
        self.reference_camera, self.reference_cam_index = self._declare_reference_camera()

    # ------------------------------------------------------------------ #
    def _declare_reference_camera(self):
        """The one camera whose frame camera-space actions are expressed in."""
        if self.action_space != "camera":
            return None, None
        ref = next((v for v in self.cameras if v["cam_index"] is not None), None)
        return (ref["name"], ref["cam_index"]) if ref else (None, None)

    # ------------------------------------------------------------------ #
    def _resolve(self, dataset_folder, meta, cameras, camera_feature_types):
        """Decide which cameras to read, and what each one means."""
        on_disk = sorted(
            d[len("video_"):] for d in os.listdir(dataset_folder)
            if d.startswith("video_") and os.path.isdir(os.path.join(dataset_folder, d))
        )
        available = list(meta["cam_names"]) + [c for c in on_disk if c not in meta["cam_names"]]

        if not cameras:
            raise ValueError(
                f"[{self.spec_name}] `cameras` is empty. It is a per-leaf fact and must "
                f"come from unified_v2/specs.py; there is no safe default. Available "
                f"here: {available}"
            )
        selected = list(cameras)
        missing = [c for c in selected if c not in available]
        if missing:
            raise ValueError(
                f"[{self.spec_name}] requested camera(s) {missing} are neither in "
                f"meta/camera_space/names {meta['cam_names']} nor on disk as video_* "
                f"{on_disk}."
            )
        if self.view_number and len(selected) > self.view_number:
            overwatch.warning(
                f"[{self.spec_name}] view_number={self.view_number} drops camera(s) "
                f"{selected[self.view_number:]} from {selected}."
            )
            selected = selected[: self.view_number]
        elif self.view_number and len(selected) < self.view_number:
            overwatch.info(
                f"[{self.spec_name}] {len(selected)} camera(s) {selected} < "
                f"view_number={self.view_number}; remaining slot(s) padded and masked out."
            )

        ft_cfg = camera_feature_types or {}
        out = []
        for name in selected:
            ft_name = ft_cfg.get(name)
            if ft_name is None:
                raise ValueError(
                    f"[{self.spec_name}] camera {name!r} has no entry in "
                    f"camera_feature_types. Declare it explicitly -- falling back to "
                    f"IMAGE_EXTRA_0 would erase head/wrist semantics without raising. "
                    f"Configured: {sorted(ft_cfg)}"
                )
            if isinstance(ft_name, FeatureType):
                ft = ft_name
            elif hasattr(FeatureType, str(ft_name)):
                ft = getattr(FeatureType, str(ft_name))
            else:
                raise ValueError(
                    f"[{self.spec_name}] camera {name!r} maps to unknown FeatureType "
                    f"{ft_name!r}."
                )
            out.append({
                "name": name,
                "feature_type": ft,
                # index into the (C, ...) calibration arrays; None on disk-only cams
                "cam_index": meta["cam_names"].index(name) if name in meta["cam_names"] else None,
            })

        if self.action_space == "camera":
            # Explicitly asking for camera-space supervision on an uncalibrated
            # leaf is a configuration error, not something to paper over: a
            # silent robot-space fallback trains on a different frame than the
            # config asked for.
            if not (meta["has_extrinsic"] and meta["has_intrinsic"]):
                raise ValueError(
                    f"[{self.spec_name}] action_space='camera' was requested but the "
                    f"probed episode has extrinsic={meta['has_extrinsic']} "
                    f"intrinsic={meta['has_intrinsic']}. Set action_space='robot' for "
                    f"this leaf or drop it from the mix."
                )
            if not any(v["cam_index"] is not None for v in out):
                raise ValueError(
                    f"[{self.spec_name}] action_space='camera' but none of the selected "
                    f"cameras {selected} appear in meta/camera_space/names, so none has "
                    f"calibration."
                )
        return out

    # ------------------------------------------------------------------ #
    def reference_cam2world(self, cam, episode_id, file_frame):
        """cam2world of this leaf's declared reference camera."""
        if self.action_space != "camera":
            return np.eye(4, dtype=np.float32)
        c2w = cam.get("cam2world")
        valid = cam.get("valid")
        name = self.reference_camera
        ref = self.reference_cam_index
        # `cam_index` comes from `meta/camera_space/names`, which on several
        # RoboTwin2.0 leaves lists 4 names while the calibration arrays carry
        # only 3 rows (`thirdview` is named but uncalibrated). Bound the index
        # against the array actually being read, not against the name list.
        ok = (ref is not None and c2w is not None and ref < len(c2w)
              and (valid is None or bool(valid[ref])))
        if not ok:
            raise ValueError(
                f"[{self.spec_name}] action_space='camera' but the declared reference "
                f"camera {name!r} (cam_index={ref}) has no usable calibration at "
                f"episode {episode_id} file frame {file_frame} "
                f"(rows={0 if c2w is None else len(c2w)}, "
                f"reasons: {cam.get('invalid_reasons')}). Not falling back to another "
                f"camera silently -- that would express the actions in a frame the "
                f"normalization key does not name."
            )
        return np.asarray(c2w[ref], dtype=np.float32)

    def build_stacks(self, cam, src_hw, dst_hw, ref_cam2world):
        """Per-view intrinsic/extrinsic/fov stacks, ``view_number`` rows tall."""
        n_slot = self.view_number
        k_stack = np.tile(np.eye(3, dtype=np.float32), (n_slot, 1, 1))
        kn_stack = np.tile(np.eye(3, dtype=np.float32), (n_slot, 1, 1))
        w2c_stack = np.tile(np.eye(4, dtype=np.float32), (n_slot, 1, 1))
        c2w_stack = np.tile(np.eye(4, dtype=np.float32), (n_slot, 1, 1))
        ref2cam_stack = np.tile(np.eye(4, dtype=np.float32), (n_slot, 1, 1))
        fov_stack = np.zeros((n_slot, 2), dtype=np.float32)
        view_camera = np.zeros((n_slot, VIEW_CAMERA_WIDTH), dtype=np.float32)
        view_camera_mask = np.zeros((n_slot, VIEW_CAMERA_WIDTH), dtype=np.float32)

        intr = cam.get("intrinsic")
        c2w_all = cam.get("cam2world")
        valid_all = cam.get("valid")
        ref_c2w = np.asarray(ref_cam2world, dtype=np.float32)
        w2c_first_valid = None

        for i, v in enumerate(self.cameras[:n_slot]):
            ci = v["cam_index"]
            ok = (ci is not None and c2w_all is not None and intr is not None
                  and ci < len(c2w_all) and ci < len(intr)
                  and (valid_all is None or bool(valid_all[ci])))
            if not ok:
                continue
            k = np.asarray(intr[ci], dtype=np.float32)
            c2w = np.asarray(c2w_all[ci], dtype=np.float32)
            world2cam = np.linalg.inv(c2w).astype(np.float32)
            # T_cam_ref = T_cam_world @ T_world_ref, and T_world_ref IS ref_c2w.
            ref2cam = (world2cam @ ref_c2w).astype(np.float32)

            src_h, src_w = src_hw[i]
            k_stack[i] = resize_intrinsic(k, (src_h, src_w), dst_hw[i])
            kn_stack[i] = normalize_intrinsic(k, src_h, src_w)
            w2c_stack[i] = world2cam
            c2w_stack[i] = c2w
            ref2cam_stack[i] = ref2cam
            fov_stack[i] = compute_fov(k, src_h, src_w).astype(np.float32)

            if w2c_first_valid is None:
                w2c_first_valid = world2cam
                rel = np.eye(4, dtype=np.float32)
            else:
                rel = (world2cam @ np.linalg.inv(w2c_first_valid)).astype(np.float32)
            view_camera[i, :2] = fov_stack[i]
            view_camera[i, 2:VIEW_CAMERA_WIDTH] = rel[:3, :4].flatten()
            view_camera_mask[i, :] = 1.0

        return dict(
            intrinsic=k_stack, intrinsic_normalized=kn_stack,
            extrinsic=w2c_stack, cam2world=c2w_stack,
            ref2cam=ref2cam_stack, fov=fov_stack,
            view_camera=view_camera, view_camera_mask=view_camera_mask,
        )
