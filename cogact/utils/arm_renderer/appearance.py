"""Material and lighting parameters, and how a URDF part colour turns into a pyrender material.

The URDF meshes only carry a flat base colour per part, so the look is fully determined by how
that colour is mapped to a PBR response. `Appearance` holds the knobs of that mapping plus the
scene lighting; `APPEARANCE_RANGES` bounds them for domain randomisation.
"""
from __future__ import annotations

import functools
import os
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pyrender
from yourdfpy import URDF

from .registry import RobotModel, arm_model_of

# The ambient term is slightly blue, standing in for the cool bounce of a lit room. Kept as a
# ratio so `Appearance.ambient` stays scalar; the value is what the (0.28, 0.28, 0.30) rig
# works out to.
_AMBIENT_BLUE_TINT = 0.30 / 0.28

# Albedo below this reads as anodized black and above it as a painted shell. Trimesh quantises a
# declared 0.7 albedo to 0.698, so the shell threshold stays below every registered painted part.
_DARK_LUMA = 0.15
_SHELL_LUMA = 0.65

# Dark parts keep their relative shading but are compressed into the lifted range.
_DARK_ALBEDO_SCALE = 0.3

# Mid-luma parts (the red logo backing) are too small to be worth randomising.
_MID_METALLIC = 0.15
_MID_ROUGHNESS = 0.5

# Used where a mesh declares no usable material at all.
FALLBACK_ALBEDO = (0.75, 0.75, 0.78)


@dataclass(frozen=True)
class Appearance:
    """Material and lighting knobs that may vary between renders.

    Defaults are the shipped look; `APPEARANCE_RANGES` bounds each one for randomisation.
    """

    dark_albedo_offset: float = 0.07
    dark_metallic: float = 0.25
    dark_roughness: float = 0.42
    shell_metallic: float = 0.04
    shell_roughness: float = 0.45
    ambient: float = 0.28
    key_light: float = 2.2


DEFAULT_APPEARANCE = Appearance()

# Sampling bounds for domain randomisation. Each interval brackets the shipped value and stops
# short of where the look breaks down: metallic stays low because pyrender has no image-based
# lighting, so a metal surface has no environment to reflect and just goes grey.
APPEARANCE_RANGES = {
    "dark_albedo_offset": (0.04, 0.11),
    "dark_metallic": (0.05, 0.45),
    "dark_roughness": (0.30, 0.60),
    "shell_metallic": (0.00, 0.12),
    "shell_roughness": (0.30, 0.65),
    "ambient": (0.15, 0.42),
    "key_light": (1.4, 3.2),
}


# Per-robot replacements for individual `APPEARANCE_RANGES` entries. Unitree G1's darker shell
# needs low ambient light so the directional light, rather than a flat ambient term, shapes it.
ROBOT_APPEARANCE_RANGES: dict[RobotModel, dict[str, tuple[float, float]]] = {
    RobotModel.UNITREE_G1_GLORIA: {"ambient": (0.02, 0.02)},
}


def sample_appearance(rng: np.random.Generator,
                      arm_model: Optional[str | RobotModel] = None) -> Appearance:
    """Draw an Appearance uniformly from `APPEARANCE_RANGES`.

    `arm_model` -- a robot model or one of its arm instances -- swaps in whatever
    `ROBOT_APPEARANCE_RANGES` holds for it. Passing None, or a robot with no entry, draws from
    the shipped bounds.
    """
    ranges = dict(APPEARANCE_RANGES)
    if arm_model is not None:
        ranges.update(ROBOT_APPEARANCE_RANGES.get(arm_model_of(arm_model), {}))
    return Appearance(**{name: float(rng.uniform(lo, hi))
                         for name, (lo, hi) in ranges.items()})


def ambient_light(appearance: Appearance) -> np.ndarray:
    """(3,) ambient colour for a scene under `appearance`."""
    a = appearance.ambient
    return np.array([a, a, a * _AMBIENT_BLUE_TINT], dtype=np.float32)


def surface_response(rgb: np.ndarray,
                     appearance: Appearance = DEFAULT_APPEARANCE
                     ) -> tuple[np.ndarray, float, float]:
    """Albedo plus metallic/roughness for a URDF part colour.

    The aloha meshes store the anodized black parts at ~0.01 albedo, which renders as a flat
    silhouette with no readable shape; photographed anodized aluminium sits nearer 0.05-0.09.
    Dark parts are lifted into that range and given a tighter specular lobe than the painted
    plastic shells, which are the brightest parts and behave as near-dielectric.
    """
    rgb = np.clip(np.asarray(rgb, dtype=np.float64), 0.0, 1.0)
    luma = float(rgb.mean())
    if luma < _DARK_LUMA:
        return (rgb * _DARK_ALBEDO_SCALE + appearance.dark_albedo_offset,
                appearance.dark_metallic, appearance.dark_roughness)
    if luma > _SHELL_LUMA:
        return rgb, appearance.shell_metallic, appearance.shell_roughness
    return rgb, _MID_METALLIC, _MID_ROUGHNESS


def material_from_rgb(rgb, alpha: float = 1.0,
                      appearance: Appearance = DEFAULT_APPEARANCE
                      ) -> pyrender.MetallicRoughnessMaterial:
    """A pyrender material for a URDF part colour, shaded by `surface_response`."""
    rgb, metallic, roughness = surface_response(rgb, appearance)
    return pyrender.MetallicRoughnessMaterial(
        baseColorFactor=(*rgb.tolist(), alpha),
        metallicFactor=metallic, roughnessFactor=roughness,
    )


@functools.lru_cache(maxsize=128)
def _dae_texture_colors(dae_path: str) -> tuple[tuple[int, tuple[float, float, float]], ...]:
    """Diffuse colors of the primitives in a COLLADA file that shade with a texture map.

    These meshes carry no UVs, so trimesh drops the texture and leaves the primitive white.
    The textures in the aloha assets are single-color images, so the image's mean color is an
    exact stand-in. Returned as (triangle_count, rgb) pairs; the triangle count identifies
    which trimesh geometry the color belongs to.
    """
    import collada

    doc = collada.Collada(dae_path)
    out = []
    for obj in doc.scene.objects("geometry"):
        for prim in obj.primitives():
            material = getattr(prim, "material", None)
            effect = getattr(material, "effect", None)
            diffuse = getattr(effect, "diffuse", None)
            if not isinstance(diffuse, collada.material.Map):
                continue
            image = diffuse.sampler.surface.image
            pixels = np.asarray(image.pilimage.convert("RGB"), dtype=np.float64) / 255.0
            rgb = pixels.reshape(-1, 3).mean(axis=0)
            out.append((len(prim), (float(rgb[0]), float(rgb[1]), float(rgb[2]))))
    return tuple(out)


def texture_color_lookup(robot: URDF, urdf_dir: str, links: set[str]) -> dict[int, tuple]:
    """{triangle_count: rgb} over every COLLADA visual mesh of `links`."""
    lookup: dict[int, tuple] = {}
    clashes: set[int] = set()
    for name in links:
        link = robot.link_map.get(name)
        if link is None:
            continue
        for visual in link.visuals:
            mesh = getattr(getattr(visual, "geometry", None), "mesh", None)
            filename = getattr(mesh, "filename", None)
            if filename is None or not str(filename).lower().endswith(".dae"):
                continue
            path = os.path.join(urdf_dir, str(filename))
            if not os.path.exists(path):
                continue
            for n_tris, rgb in _dae_texture_colors(path):
                if n_tris in lookup and lookup[n_tris] != rgb:
                    clashes.add(n_tris)
                lookup[n_tris] = rgb
    for n_tris in clashes:
        lookup.pop(n_tris, None)
    return lookup


def _mesh_own_color(vis, kind: str) -> Optional[np.ndarray]:
    """The colour a mesh carries per face or per vertex, averaged into one albedo.

    A URDF `<material><color>` on an STL reaches trimesh as a face colour rather than as a
    material, since STL files carry no material of their own. Averaging is exact for those,
    every face being the one declared colour; a mesh that really does vary gets the mean, which
    is still nearer the truth than a fixed grey.
    """
    colors = getattr(vis, f"{kind}_colors", None)
    if colors is None:
        return None
    colors = np.asarray(colors, dtype=np.float64).reshape(-1, 4)
    if len(colors) == 0:
        return None
    return colors[:, :3].mean(axis=0) / 255.0


def make_material_picker(
    color: Optional[tuple[float, float, float]],
    texture_colors: Optional[dict[int, tuple]] = None,
):
    """Return a callable mapping a trimesh visual to `(material, base_albedo)`.

    pyrender's shader requires UVs when a mesh declares a texture. Many URDF meshes
    declare kind='texture' without UVs (they only carry a baseColorFactor), and STL
    meshes carry no material at all. We rebuild materials to avoid shader failures.

    A mesh with no material of its own still has a colour when the URDF gives its link one --
    arx_x5 declares eight of its links black and one white, and ur5's gripper guides grey --
    which arrives as face colours and is used in preference to the fallback. Only geometry that
    names no colour anywhere gets `FALLBACK_ALBEDO`.

    `base_albedo` is the part's original URDF colour, which renderers keep so that
    `apply_appearance` can re-derive the material without rebuilding the scene. It is None for
    a mesh that keeps its own textured material, and for an explicit `color` override, which
    pins the albedo but still takes its specular response from `surface_response`.
    """
    forced = None
    if color is not None:
        _, metallic, roughness = surface_response(np.asarray(color, dtype=np.float64))
        forced = pyrender.MetallicRoughnessMaterial(
            baseColorFactor=(*color, 1.0), metallicFactor=metallic, roughnessFactor=roughness,
        )
    fallback = material_from_rgb(FALLBACK_ALBEDO)

    def pick(mesh_tm):
        if forced is not None:
            return forced, None
        vis = getattr(mesh_tm, "visual", None)
        kind = getattr(vis, "kind", None)
        if kind in ("face", "vertex"):
            rgb = _mesh_own_color(vis, kind)
            if rgb is not None:
                return material_from_rgb(rgb), rgb
        if kind != "texture":
            return fallback, np.asarray(FALLBACK_ALBEDO)
        if getattr(vis, "uv", None) is not None:
            return None, None
        if texture_colors:
            rgb = texture_colors.get(len(mesh_tm.faces))
            if rgb is not None:
                return material_from_rgb(rgb), np.asarray(rgb, dtype=np.float64)
        mat = getattr(vis, "material", None)
        base = getattr(mat, "baseColorFactor", None) if mat is not None else None
        if base is None and mat is not None:
            # SimpleMaterial stores its diffuse colour in main_color.
            base = getattr(mat, "main_color", None)
        if base is None and mat is not None:
            base = getattr(mat, "diffuse", None)
        if base is None:
            return fallback, np.asarray(FALLBACK_ALBEDO)
        arr = np.asarray(base, dtype=np.float64)
        if arr.max() > 1.5:
            arr = arr / 255.0
        alpha = float(arr[3]) if arr.shape[0] == 4 else 1.0
        return material_from_rgb(arr[:3], alpha), arr[:3].copy()

    return pick


def apply_appearance(targets, scene, lights, appearance: Appearance) -> None:
    """Rewrite the materials in `targets` and the scene lighting for `appearance`.

    `targets` is a sequence of (primitive, base_albedo) recorded when the scene was built;
    `lights` is the scene's directional lights in `scene.LIGHTS` order, so `lights[0]` is the
    key light.
    """
    for prim, albedo in targets:
        rgb, metallic, roughness = surface_response(albedo, appearance)
        prim.material.baseColorFactor = np.array(
            [*np.clip(rgb, 0.0, 1.0), float(np.asarray(prim.material.baseColorFactor)[3])],
            dtype=np.float32)
        prim.material.metallicFactor = float(metallic)
        prim.material.roughnessFactor = float(roughness)
    scene.ambient_light = ambient_light(appearance)
    lights[0].intensity = float(appearance.key_light)
