"""Build pyrender arm geometry, materials, cameras and lights from URDF assets."""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Iterable, Iterator, Optional

import numpy as np
import trimesh

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import pyrender  # noqa: E402
from yourdfpy import URDF  # noqa: E402

from .appearance import (Appearance, DEFAULT_APPEARANCE, ambient_light,  # noqa: E402
                         make_material_picker, texture_color_lookup)
from .urdf import LinkGeometry, iter_link_geometry, link_subtree  # noqa: E402
from .registry import ArmSpec  # noqa: E402


# OpenCV camera (+x right, +y down, +z forward) -> OpenGL camera (+x right, +y up, +z back).
CV_TO_GL = np.diag([1.0, -1.0, -1.0, 1.0])

# Three-point lighting in the camera frame (+x right, +y up, +z toward the viewer in OpenGL):
# a key light from the upper left front, a softer fill from the lower right, and a rim light
# from behind to separate the silhouette from the background. The key light is first, which is
# the one `appearance.apply_appearance` varies.
LIGHTS = (
    ((0.5, -0.7, -1.0), 2.2),
    ((-0.8, 0.4, -0.7), 0.9),
    ((0.1, -0.3, 1.0), 1.1),
)

# Clipping planes of the arm camera, metres.
Z_NEAR = 0.01
Z_FAR = 10.0


@dataclass
class ArmGeometry(LinkGeometry):
    """A `LinkGeometry` plus the material to draw it with."""

    material: Optional[pyrender.Material] = None
    base_albedo: Optional[np.ndarray] = None


def iter_arm_geometry(robot: URDF, spec: ArmSpec,
                      color: Optional[tuple[float, float, float]] = None
                      ) -> Iterator[ArmGeometry]:
    """Yield the renderable geometry hanging under `spec.base_link_name`.

    `urdf.iter_link_geometry` supplies the meshes. Each receives a material with
    the requested override colour or one recovered from the mesh's appearance.
    """
    arm_links = link_subtree(robot, spec.base_link_name) if spec.base_link_name else None
    pick_material = make_material_picker(
        color, texture_color_lookup(robot, str(spec.urdf_path.parent),
                                    arm_links or set(robot.link_map)))
    for geom in iter_link_geometry(robot, spec):
        material, base_albedo = pick_material(geom.mesh)
        yield ArmGeometry(**vars(geom), material=material, base_albedo=base_albedo)


def merge_link_geometry(geoms: Iterable[ArmGeometry]) -> list[ArmGeometry]:
    """Concatenate the geometry a link carries under one albedo into a single mesh.

    Meshes sharing a link, albedo and alpha are grouped. Their `link_to_geom`
    transforms are applied to the vertices before concatenation, so each merged
    mesh is expressed in its owning link's frame.

    A mesh with no `base_albedo` (it kept its own textured material, or the caller forced a
    colour) has nothing to match on and passes through untouched.
    """
    groups: dict[object, list[ArmGeometry]] = {}
    for i, geom in enumerate(geoms):
        alpha = (None if geom.base_albedo is None
                 else float(np.asarray(geom.material.baseColorFactor)[3]))
        key = i if alpha is None else (geom.owner_link,
                                       tuple(np.round(geom.base_albedo, 6).tolist()),
                                       round(alpha, 6))
        groups.setdefault(key, []).append(geom)

    merged = []
    for group in groups.values():
        head = group[0]
        if len(group) == 1:
            merged.append(head)
            continue
        parts = []
        for geom in group:
            part = geom.mesh.copy()
            part.apply_transform(geom.link_to_geom)
            parts.append(part)
        merged.append(ArmGeometry(
            node_name="+".join(g.node_name for g in group),
            owner_link=head.owner_link,
            mesh=trimesh.util.concatenate(parts),
            # Merged vertices use the link frame; the geometry inherits the link pose.
            root_to_geom=head.root_to_geom @ np.linalg.inv(head.link_to_geom),
            link_to_geom=np.eye(4),
            mesh_scale=np.eye(4),
            material=head.material,
            base_albedo=head.base_albedo,
        ))
    return merged


def new_scene(appearance: Appearance = DEFAULT_APPEARANCE) -> pyrender.Scene:
    """Empty scene with a transparent background, so renders composite cleanly."""
    return pyrender.Scene(bg_color=(0.0, 0.0, 0.0, 0.0), ambient_light=ambient_light(appearance))


def add_camera(scene: pyrender.Scene, intrinsic: np.ndarray, *,
               principal_point: Optional[tuple[float, float]] = None) -> None:
    """Add an OpenGL-frame pinhole camera at the origin matching `intrinsic`.

    `principal_point` overrides (cx, cy), which the tiled renderer needs so the canvas centre
    rather than the intrinsic's own principal point lands at the origin.
    """
    intrinsic = np.asarray(intrinsic, dtype=np.float64)
    assert intrinsic.shape == (3, 3), f"intrinsic must be (3,3), got {intrinsic.shape}"
    cx, cy = principal_point if principal_point is not None else (intrinsic[0, 2],
                                                                 intrinsic[1, 2])
    scene.add(pyrender.IntrinsicsCamera(fx=intrinsic[0, 0], fy=intrinsic[1, 1], cx=cx, cy=cy,
                                        znear=Z_NEAR, zfar=Z_FAR), pose=np.eye(4))


def _directional_light_pose(direction: tuple[float, float, float]) -> np.ndarray:
    """(4,4) pose whose -z axis points along `direction` (a pyrender light shines down -z)."""
    d = np.asarray(direction, dtype=np.float64)
    z = -d / np.linalg.norm(d)
    up = np.array([0.0, 1.0, 0.0]) if abs(z[1]) < 0.95 else np.array([1.0, 0.0, 0.0])
    x = np.cross(up, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2] = x, y, z
    return T


def add_lights(scene: pyrender.Scene) -> list[pyrender.DirectionalLight]:
    """Add the three-point rig and return the lights in `LIGHTS` order (key light first)."""
    lights = []
    for direction, intensity in LIGHTS:
        light = pyrender.DirectionalLight(color=np.ones(3), intensity=intensity)
        scene.add(light, pose=_directional_light_pose(direction))
        lights.append(light)
    return lights


def joint_config(spec: ArmSpec, joint_angles: np.ndarray,
                 gripper_value: Optional[float]) -> dict[str, float]:
    """{joint name: value} for one arm, including its gripper and any fixed extras."""
    angles = np.asarray(joint_angles, dtype=np.float64).reshape(-1)
    assert angles.shape[0] == spec.n_arm_joints, (
        f"expected {spec.n_arm_joints} arm joints, got {angles.shape[0]}"
    )
    cfg: dict[str, float] = dict(zip(spec.arm_joints, angles.tolist()))
    if gripper_value is None:
        cfg.update({name: 0.0 for name in spec.gripper_joints})
    else:
        assert 0.0 <= gripper_value <= 1.0, (
            f"gripper_value must be in [0,1], got {gripper_value}"
        )
        for name, open_v, closed_v in zip(spec.gripper_joints, spec.gripper_open,
                                          spec.gripper_closed):
            cfg[name] = closed_v + (open_v - closed_v) * gripper_value
    cfg.update(spec.extra_fixed_cfg)
    return cfg
