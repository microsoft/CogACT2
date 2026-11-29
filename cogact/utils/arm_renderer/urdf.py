"""Reading a URDF: its link tree, its meshes, and where those meshes sit.

Everything here answers what a robot is made of, in the URDF's own frames, with no graphics
stack involved. `kinematics` builds on it to work out where the parts land for a given joint
configuration, and `scene` to turn them into something pyrender can draw.
"""
from __future__ import annotations

import functools
import os
from dataclasses import dataclass
from typing import Iterator
from xml.etree import ElementTree

import numpy as np
from scipy.spatial import ConvexHull, QhullError
from yourdfpy import URDF

from .registry import ArmSpec, get_arm_spec

# What a sub-mesh has to be to count as part of the arm; see `_is_junk_geometry`.
_MIN_GEOMETRY_FACES = 4
_MIN_GEOMETRY_SPAN_M = 0.005


@functools.lru_cache(maxsize=16)
def load_urdf(path: str) -> URDF:
    """Load a URDF with meshes and scene graph. Cached, so callers must not mutate the result
    if they need isolation from other users of the same file."""
    return URDF.load(path, load_meshes=True, build_scene_graph=True)


def link_subtree(robot: URDF, root_link: str) -> set[str]:
    """Return `root_link` plus every link reachable from it through the joint tree."""
    children: dict[str, list[str]] = {}
    for joint in robot.joint_map.values():
        children.setdefault(joint.parent, []).append(joint.child)
    out: set[str] = set()
    stack = [root_link]
    while stack:
        link = stack.pop()
        if link in out:
            continue
        out.add(link)
        stack.extend(children.get(link, ()))
    return out


def arm_to_root(robot: URDF, arm_base_link: str) -> np.ndarray:
    """(4,4) transform from the arm's base link to the URDF root.

    The URDF scene graph poses every geometry relative to the root, but callers give the pose
    of `arm_base_link`, so this is the correction that makes multi-arm URDFs like aloha work.
    """
    urdf_root = robot.base_link
    if not arm_base_link or arm_base_link == urdf_root:
        return np.eye(4)
    T_root_to_arm = np.asarray(
        robot.get_transform(frame_to=arm_base_link, frame_from=urdf_root), dtype=np.float64)
    return np.linalg.inv(T_root_to_arm)


@functools.lru_cache(maxsize=64)
def _collada_unit(path: str) -> float:
    """Metres per unit declared by a COLLADA file's `<asset><unit>`; 1.0 for other formats.

    trimesh does not apply this element, so a `.dae` authored in millimetres — as the RealSense
    meshes shipped with several arms are — comes back a thousand times too large.
    """
    if not path.lower().endswith(".dae") or not os.path.exists(path):
        return 1.0
    for _, elem in ElementTree.iterparse(path, events=("start",)):
        tag = elem.tag.rsplit("}", 1)[-1]
        if tag == "unit":
            return float(elem.get("meter", 1.0))
        if tag.startswith("library"):  # past the <asset> block, so nothing was declared
            break
    return 1.0


def _link_mesh_units(robot: URDF, urdf_dir: str) -> dict[str, float]:
    """{link: metres per unit of the visual meshes hanging off it}, skipping the 1.0 links."""
    out: dict[str, float] = {}
    for name, link in robot.link_map.items():
        units = set()
        for visual in link.visuals:
            mesh = getattr(visual.geometry, "mesh", None)
            if mesh is not None and mesh.filename:
                units.add(_collada_unit(os.path.join(urdf_dir, mesh.filename)))
        assert len(units) <= 1, f"link {name!r} mixes mesh units {sorted(units)}"
        if units and (unit := units.pop()) != 1.0:
            out[name] = unit
    return out


@dataclass
class LinkGeometry:
    """One mesh hanging off a URDF link, with the transforms that place it.

    node_name: trimesh scene-graph node, used to re-read the geometry's pose after a pose change.
    owner_link: the URDF link the geometry hangs off, i.e. what forward kinematics moves.
    root_to_geom: the geometry's pose in the URDF root frame at the robot's current config.
    link_to_geom: constant transform from `owner_link` to the geometry, independent of config.
    mesh_scale: (4,4) correction for the mesh file's own units, already folded into the two
        transforms above. A caller that re-reads a pose from the scene graph must post-multiply
        it back on, which scales the geometry and leaves its origin alone.
    """

    node_name: str
    owner_link: str
    mesh: object
    root_to_geom: np.ndarray
    link_to_geom: np.ndarray
    mesh_scale: np.ndarray


def _is_junk_geometry(mesh, unit: float) -> bool:
    """Whether a sub-mesh is a stray sliver rather than part of the arm.

    Reject meshes below the face-count or metre-scale span threshold, including
    empty meshes. Stray geometry must not contribute to fingertip or link-bound measurements.
    """
    faces = getattr(mesh, "faces", None)
    if faces is not None and len(faces) < _MIN_GEOMETRY_FACES:
        return True
    v = np.asarray(mesh.vertices, dtype=np.float64)
    if len(v) == 0:
        return True
    return bool(np.linalg.norm(v.max(axis=0) - v.min(axis=0)) * unit < _MIN_GEOMETRY_SPAN_M)


def iter_link_geometry(robot: URDF, spec: ArmSpec) -> Iterator[LinkGeometry]:
    """Yield the meshes hanging under `spec.base_link_name`.

    A multi-arm URDF (aloha) holds both arms plus the mobile base in one scene graph, so
    geometry outside the requested arm's subtree is skipped. Geometry nodes are not links
    themselves, so each one is walked up to its nearest link ancestor to find its owner.

    Degenerate sub-meshes are skipped, see `_is_junk_geometry`.

    `root_to_geom` is read at the robot's current configuration; `link_to_geom` is not, being
    the rigid attachment of a mesh to its link.
    """
    arm_links = link_subtree(robot, spec.base_link_name) if spec.base_link_name else None
    mesh_units = _link_mesh_units(robot, str(spec.urdf_path.parent))
    graph = robot.scene.graph
    parents = graph.transforms.parents
    root = robot.base_link
    root_to_link = {link: np.asarray(robot.get_transform(frame_to=link, frame_from=root),
                                     dtype=np.float64)
                    for link in (arm_links or robot.link_map)}

    for node_name in graph.nodes_geometry:
        T_geom, geom_name = graph.get(node_name)
        if geom_name is None:
            continue
        owner = node_name
        while owner in parents and owner not in robot.link_map:
            owner = parents[owner]
        if arm_links is not None and owner not in arm_links:
            continue
        mesh_tm = robot.scene.geometry.get(geom_name)
        if mesh_tm is None or not hasattr(mesh_tm, "vertices"):
            continue
        unit = mesh_units.get(owner, 1.0)
        if _is_junk_geometry(mesh_tm, unit):
            continue
        mesh_scale = np.diag([unit, unit, unit, 1.0])
        root_to_geom = np.asarray(T_geom, dtype=np.float64) @ mesh_scale
        yield LinkGeometry(
            node_name=node_name,
            owner_link=owner,
            mesh=mesh_tm,
            root_to_geom=root_to_geom,
            link_to_geom=np.linalg.inv(root_to_link[owner]) @ root_to_geom,
            mesh_scale=mesh_scale,
        )


def _link_hulls(arm_model: str) -> dict[str, np.ndarray]:
    """{link: (H, 3) convex hull vertices in that link's own frame}."""
    spec = get_arm_spec(arm_model)
    robot = load_urdf(str(spec.urdf_path))
    bags: dict[str, list[np.ndarray]] = {}
    for geom in iter_link_geometry(robot, spec):
        T = geom.link_to_geom
        bags.setdefault(geom.owner_link, []).append(
            np.asarray(geom.mesh.vertices, dtype=np.float64) @ T[:3, :3].T + T[:3, 3])
    out = {}
    for link, chunks in bags.items():
        points = np.concatenate(chunks)
        try:
            out[link] = points[ConvexHull(points).vertices]
        except QhullError:  # degenerate, e.g. a flat or near-empty mesh
            out[link] = points
    return out


@functools.lru_cache(maxsize=8)
def link_oriented_boxes(arm_model: str) -> tuple[tuple, np.ndarray, np.ndarray, np.ndarray]:
    """A box per link that contains it, as (links, centres, axes, half extents).

    Fitted to the link's convex hull along the hull's principal axes, so an elongated link gets
    a box aligned with it rather than with the link frame. A box is all a support query needs:
    how far the link reaches along any direction follows from the centre, the box's own axes and
    its extent, with no vertex to enumerate — which matters because one aloha link's hull alone
    carries five thousand of them. It is an outer bound, so a test built on it is conservative:
    it can call two links closer than they are, never further.
    """
    hulls = _link_hulls(arm_model)
    links = tuple(hulls)
    centres = np.zeros((len(links), 3))
    axes = np.zeros((len(links), 3, 3))
    extents = np.zeros((len(links), 3))
    for i, link in enumerate(links):
        points = hulls[link]
        mean = points.mean(axis=0)
        basis = np.linalg.svd(points - mean, full_matrices=False)[2].T
        local = (points - mean) @ basis
        lo, hi = local.min(axis=0), local.max(axis=0)
        centres[i] = mean + basis @ (0.5 * (lo + hi))
        axes[i] = basis
        extents[i] = 0.5 * (hi - lo)
    return links, centres, axes, extents
