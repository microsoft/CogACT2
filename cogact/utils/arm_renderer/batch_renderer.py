"""Render a batch of arm configurations with one instanced draw per geometry.

Instances occupy independent tiles read back from one canvas. `tile_intrinsic()` gives
an off-center pinhole calibration for each tile; clip planes prevent geometry leaking
into neighboring tiles.

Construction fixes the widest field, largest image size, projection and framebuffer.
`render` crops about the principal point and rescales to the requested intrinsic and size
within those limits. Reuse the renderer to avoid reloading URDF meshes.

`set_appearance` applies to the whole batch because instances share material uniforms.
"""
from __future__ import annotations

import ctypes
import os
import shutil
import tempfile
import types
from typing import Optional, Sequence

import numpy as np

import cv2

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import pyrender  # noqa: E402
from OpenGL import contextdata  # noqa: E402
from OpenGL.GL import (GL_ARRAY_BUFFER, GL_CLIP_DISTANCE0, GL_COLOR_BUFFER_BIT,  # noqa: E402
                       GL_DRAW_FRAMEBUFFER, GL_LINEAR, GL_READ_FRAMEBUFFER, GL_RGBA,
                       GL_UNSIGNED_BYTE, glBindBuffer, glBindFramebuffer, glBlitFramebuffer,
                       glBufferSubData, glEnable, glReadPixels)
from pyrender.shader_program import ShaderProgramCache  # noqa: E402
import pyrender.shader_program as _pyrender_shader_program  # noqa: E402
from yourdfpy import URDF  # noqa: E402

from .appearance import Appearance, apply_appearance  # noqa: E402
from .kinematics import ArmKinematics  # noqa: E402
from .pose import ArmPose  # noqa: E402
from .registry import get_arm_spec  # noqa: E402
from .scene import (CV_TO_GL, add_camera, add_lights, iter_arm_geometry,  # noqa: E402
                    joint_config, merge_link_geometry, new_scene)


# Cache immutable shader-uniform locations by process, EGL context and program ID.
# Forked workers and independent contexts may reuse the same integer program ID.
_RAW_GET_UNIFORM_LOCATION = _pyrender_shader_program.glGetUniformLocation
_UNIFORM_LOCATION_CACHE = {}


def _cached_uniform_location(program, name):
    key = (os.getpid(), contextdata.getContext(), int(program), name)
    location = _UNIFORM_LOCATION_CACHE.get(key)
    if location is None:
        location = _RAW_GET_UNIFORM_LOCATION(program, name)
        _UNIFORM_LOCATION_CACHE[key] = location
    return location


_pyrender_shader_program.glGetUniformLocation = _cached_uniform_location


# Apply tile offsets in clip space after V, keeping model transforms and lighting rigid.
# Four clip planes confine each instance to its tile before rasterization:
# `x >= a` becomes `x - a*w >= 0`, including under perspective and behind the camera.
_TILE_SHEAR_GLSL = """
    mat4 MI = M * inst_m;
    vec4 world = MI * vec4(position, 1.0);
    frag_position = vec3(world);
    vec4 cam = V * world;
    float tile = float(gl_InstanceID);
    float col = mod(tile, TILE_COLS);
    float row = floor(tile / TILE_COLS);
    float du = col * TILE_W + TILE_W * 0.5 - CANVAS_W * 0.5;
    float dv = row * TILE_H + TILE_H * 0.5 - CANVAS_H * 0.5;
    cam.x -= (du / TILE_FX) * cam.z;
    cam.y += (dv / TILE_FY) * cam.z;
    gl_Position = P * cam;

    float half_x = TILE_W / CANVAS_W;
    float half_y = TILE_H / CANVAS_H;
    float mid_x = 2.0 * du / CANVAS_W;
    float mid_y = -2.0 * dv / CANVAS_H;  // dv counts down the canvas, NDC y counts up
    gl_ClipDistance[0] = gl_Position.x - (mid_x - half_x) * gl_Position.w;
    gl_ClipDistance[1] = (mid_x + half_x) * gl_Position.w - gl_Position.x;
    gl_ClipDistance[2] = gl_Position.y - (mid_y - half_y) * gl_Position.w;
    gl_ClipDistance[3] = (mid_y + half_y) * gl_Position.w - gl_Position.y;

    mat4 N = transpose(inverse(MI));
"""


def _make_shader_dir(cols: int, tile_h: int, tile_w: int, canvas_h: int, canvas_w: int,
                     fx: float, fy: float) -> str:
    """Copy pyrender's shaders and patch mesh.vert with this layout's tile offsets."""
    src = os.path.join(os.path.dirname(pyrender.__file__), "shaders")
    dst = tempfile.mkdtemp(prefix="arm_renderer_shaders_")
    shutil.copytree(src, dst, dirs_exist_ok=True)

    vert_path = os.path.join(dst, "mesh.vert")
    with open(vert_path) as f:
        text = f.read()
    original = ("    gl_Position = P * V * M * inst_m * vec4(position, 1);\n"
                "    frag_position = vec3(M * inst_m * vec4(position, 1.0));\n"
                "\n"
                "    mat4 N = transpose(inverse(M * inst_m));\n")
    assert original in text, "pyrender mesh.vert does not have the expected transform block"
    consts = (f"const float TILE_COLS = {float(cols)};\n"
              f"const float TILE_W = {float(tile_w)};\n"
              f"const float TILE_H = {float(tile_h)};\n"
              f"const float CANVAS_W = {float(canvas_w)};\n"
              f"const float CANVAS_H = {float(canvas_h)};\n"
              f"const float TILE_FX = {float(fx)};\n"
              f"const float TILE_FY = {float(fy)};\n")
    text = text.replace(original, _TILE_SHEAR_GLSL)
    text = text.replace("void main()", consts + "\nvoid main()", 1)
    with open(vert_path, "w") as f:
        f.write(text)
    return dst


def _color_only_read(self, scene, flags):
    """Read color into a reusable framebuffer buffer, skipping depth readback.

    The returned view is valid until the next render. `BatchArmRenderer.render`
    copies each output tile before returning.
    """
    width, height = self._main_fb_dims[0], self._main_fb_dims[1]
    if self._color_buf is None or self._color_buf.shape != (height, width, 4):
        self._color_buf = np.empty((height, width, 4), dtype=np.uint8)
    glBindFramebuffer(GL_READ_FRAMEBUFFER, self._main_fb_ms)
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, self._main_fb)
    glBlitFramebuffer(0, 0, width, height, 0, 0, width, height, GL_COLOR_BUFFER_BIT, GL_LINEAR)
    glBindFramebuffer(GL_READ_FRAMEBUFFER, self._main_fb)
    glReadPixels(0, 0, width, height, GL_RGBA, GL_UNSIGNED_BYTE, self._color_buf)
    return np.flip(self._color_buf, axis=0), None


def _bind_static_lighting_once(self, scene, program, node, flags):
    """Upload scene lighting once per shader program and appearance epoch."""
    max_lights = self._compute_max_n_lights(flags)
    counts = (
        len(scene.directional_light_nodes),
        len(scene.spot_light_nodes),
        len(scene.point_light_nodes),
    )
    # Delegate node-dependent light selection by distance to pyrender.
    if any(count > limit for count, limit in zip(counts, max_lights)):
        return self._original_bind_lighting(scene, program, node, flags)
    key = (id(program), self._lighting_epoch)
    if key in self._lighting_bind_cache:
        return None
    self._original_bind_lighting(scene, program, node, flags)
    self._lighting_bind_cache.add(key)
    return None


class BatchArmRenderer:
    """Renders `batch_size` independent arm configurations into one tiled canvas.

    Built once at the largest image and widest field it will be asked for; `render` crops and
    scales each call down to the intrinsic and size wanted.
    """

    def __init__(
        self,
        arm_models: Sequence[str],
        batch_size: int,
        *,
        max_image_hw: tuple[int, int] = (480, 640),
        max_fov_deg: float = 60.0,
        max_intrinsic: Optional[np.ndarray] = None,
        cols: Optional[int] = None,
        color: Optional[tuple[float, float, float]] = None,
    ):
        """
        Args:
            arm_models: which arms every configuration in a batch supplies a pose for.
            batch_size: how many configurations one `render` call draws.
            max_image_hw: (height, width) of one tile on the canvas. `render` delivers whatever
                size it is asked for, so this is not a bound on the output: with `max_fov_deg`
                it only sets how finely the field is sampled. A tile of
                `w * tan(max_fov_deg/2) / tan(fov/2)` makes the crop for a `w`-wide frame land
                exactly on `w`, which is the one size that costs no resampling.
            max_fov_deg: the field one whole tile spans, which with `max_image_hw` fixes the
                focal length every crop inherits. Ignored if `max_intrinsic` is given.
            max_intrinsic: (3,3) to set the widest view by focal length instead of by field.
            cols: tiles per row on the canvas; defaults to a roughly square layout.
            color: overrides every link's albedo.
        """
        assert batch_size > 0, "batch_size must be positive"
        th, tw = int(max_image_hw[0]), int(max_image_hw[1])
        assert th > 0 and tw > 0, f"max_image_hw must be positive, got {max_image_hw}"
        if max_intrinsic is None:
            assert 0 < max_fov_deg < 180, f"max_fov_deg must be in (0,180), got {max_fov_deg}"
            f = 0.5 * tw / np.tan(np.radians(0.5 * max_fov_deg))
            intrinsic = np.array([[f, 0.0, tw / 2], [0.0, f, th / 2], [0.0, 0.0, 1.0]])
        else:
            intrinsic = np.asarray(max_intrinsic, dtype=np.float64)
            assert intrinsic.shape == (3, 3), f"intrinsic must be (3,3), got {intrinsic.shape}"
        self.arm_models = tuple(arm_models)
        self.batch_size = int(batch_size)
        self.tile_size = (th, tw)
        self.cols = int(cols) if cols else int(np.ceil(np.sqrt(self.batch_size)))
        self.rows = int(np.ceil(self.batch_size / self.cols))
        H, W = th * self.rows, tw * self.cols
        self.canvas_size = (H, W)
        self._K = intrinsic.copy()

        self._scene = new_scene()
        self._specs = {a: get_arm_spec(a) for a in self.arm_models}
        self._robots: dict[str, URDF] = {}
        for spec in self._specs.values():
            path = str(spec.urdf_path)
            if path not in self._robots:
                self._robots[path] = URDF.load(path, load_meshes=True, build_scene_graph=True)

        identity_poses = np.tile(np.eye(4), (self.batch_size, 1, 1))
        self._kin: dict[str, ArmKinematics] = {}
        self._geoms: dict[str, list] = {}
        self._appearance_targets: list[tuple[pyrender.Primitive, np.ndarray]] = []
        for arm, spec in self._specs.items():
            robot = self._robots[str(spec.urdf_path)]
            robot.update_cfg(joint_config(spec, np.zeros(spec.n_arm_joints), None))
            self._kin[arm] = ArmKinematics(robot, spec)

            entries = []
            for geom in merge_link_geometry(iter_arm_geometry(robot, spec, color)):
                mesh = pyrender.Mesh.from_trimesh(geom.mesh, material=geom.material,
                                                  smooth=False, poses=identity_poses.copy())
                if geom.base_albedo is not None:
                    self._appearance_targets.append((mesh.primitives[0], geom.base_albedo))
                self._scene.add(mesh, pose=np.eye(4))
                entries.append((geom.owner_link, geom.link_to_geom, mesh.primitives[0]))
            assert entries, f"{arm!r}: no renderable geometry under {spec.base_link_name!r}"
            self._geoms[arm] = entries

        fx, fy = self._K[0, 0], self._K[1, 1]
        add_camera(self._scene, self._K, principal_point=(W / 2, H / 2))
        self._lights = add_lights(self._scene)

        self._offscreen = pyrender.OffscreenRenderer(viewport_width=W, viewport_height=H)
        inner = self._offscreen._renderer
        inner._read_main_framebuffer = types.MethodType(_color_only_read, inner)
        inner._color_buf = None
        inner._original_bind_lighting = inner._bind_lighting
        inner._lighting_epoch = 0
        inner._lighting_bind_cache = set()
        inner._bind_lighting = types.MethodType(_bind_static_lighting_once, inner)
        self._shader_dir = _make_shader_dir(self.cols, th, tw, H, W, fx, fy)
        inner._program_cache = ShaderProgramCache(shader_dir=self._shader_dir)
        # The clip planes the patched shader writes are only obeyed once enabled, and they stay
        # enabled: this context draws nothing but the patched shader, and every instance it
        # draws belongs to a tile.
        self._offscreen._platform.make_current()
        for i in range(4):
            glEnable(GL_CLIP_DISTANCE0 + i)
        # one dummy pass so every primitive is uploaded and owns a model-matrix buffer
        self._offscreen.render(self._scene, flags=pyrender.RenderFlags.RGBA)
        for entries in self._geoms.values():
            for _, _, prim in entries:
                assert len(prim._buffers) >= 2, "primitive has no model-matrix buffer"

    def set_appearance(self, appearance: Appearance) -> None:
        """Rewrite materials and lighting for the whole batch.

        Every tile is drawn from one instanced draw call per geometry, so the material is a
        uniform shared by all instances: an appearance applies to the entire batch, not to
        individual tiles. Resample between batches, not within one.
        """
        self._offscreen._platform.make_current()
        apply_appearance(self._appearance_targets, self._scene, self._lights, appearance)
        self._offscreen._renderer._lighting_epoch += 1

    def tile_intrinsic(self) -> np.ndarray:
        """(3,3) intrinsic of an uncropped tile, in that tile's own pixel coordinates."""
        th, tw = self.tile_size
        K = self._K.copy()
        K[0, 2], K[1, 2] = tw / 2, th / 2
        return K

    def _crop_box(self, intrinsic: np.ndarray, image_hw: tuple[int, int]) -> tuple[int, int]:
        """(crop_h, crop_w) of the tile that carries the field `intrinsic` asks for.

        A crop about the principal point keeps the focal length and narrows the field, so the
        wanted half-angle `0.5 * w / fx` is `0.5 * crop_w / tile_fx` pixels wide on the tile.
        """
        intrinsic = np.asarray(intrinsic, dtype=np.float64)
        assert intrinsic.shape == (3, 3), f"intrinsic must be (3,3), got {intrinsic.shape}"
        h, w = int(image_hw[0]), int(image_hw[1])
        assert h > 0 and w > 0, f"image_hw must be positive, got {image_hw}"
        fx, fy = float(intrinsic[0, 0]), float(intrinsic[1, 1])
        assert fx > 0 and fy > 0, f"intrinsic must have positive focals, got fx={fx}, fy={fy}"
        th, tw = self.tile_size
        crop_w = int(round(w * self._K[0, 0] / fx))
        crop_h = int(round(h * self._K[1, 1] / fy))
        assert 0 < crop_w <= tw and 0 < crop_h <= th, (
            f"a {w}x{h} image at fx={fx:.1f}, fy={fy:.1f} needs a {crop_w}x{crop_h} crop of a "
            f"{tw}x{th} tile: the field asked for is wider than the renderer was built for. "
            f"Rebuild with a wider max_fov_deg — a larger max_image_hw does not help, since it "
            f"scales the crop and the tile together (unless max_intrinsic pins the focal)."
        )
        return crop_h, crop_w

    def _crop_and_resize(self, color: np.ndarray, tile_index: int,
                         intrinsic: np.ndarray,
                         image_hw: tuple[int, int]) -> np.ndarray:
        """Extract one canvas tile at its requested intrinsic and output size."""
        h, w = map(int, image_hw)
        crop_h, crop_w = self._crop_box(intrinsic, (h, w))
        th, tw = self.tile_size
        row, col = divmod(tile_index, self.cols)
        y0 = row * th + (th - crop_h) // 2
        x0 = col * tw + (tw - crop_w) // 2
        crop = color[y0:y0 + crop_h, x0:x0 + crop_w]
        if (crop_h, crop_w) == (h, w):
            return np.array(crop, copy=True)
        interp = cv2.INTER_AREA if crop_w >= w else cv2.INTER_LINEAR
        return cv2.resize(crop, (w, h), interpolation=interp)

    def _render_canvas(self, batch: Sequence[dict[str, ArmPose]]) -> np.ndarray:
        """Upload one pose batch and return the rendered tiled canvas."""
        assert len(batch) == self.batch_size, (
            f"expected {self.batch_size} configurations, got {len(batch)}"
        )
        self._offscreen._platform.make_current()

        for arm in self.arm_models:
            spec = self._specs[arm]
            angles = np.stack([np.asarray(item[arm].joint_angles, dtype=np.float64).reshape(-1)
                               for item in batch])
            assert angles.shape[1] == spec.n_arm_joints, (
                f"{arm!r} expects {spec.n_arm_joints} arm joints, got {angles.shape[1]}"
            )
            grip = np.array([0.0 if item[arm].gripper_value is None
                             else float(item[arm].gripper_value) for item in batch])
            assert np.all((grip >= 0.0) & (grip <= 1.0)), "gripper_value must be in [0,1]"
            base = np.stack([np.asarray(item[arm].base_in_camera, dtype=np.float64)
                             for item in batch])
            assert base.shape[1:] == (4, 4), f"{arm!r} base_in_camera must be (4,4)"

            link_T = self._kin[arm].link_transforms(angles, grip)
            view = CV_TO_GL @ base
            for owner, link_to_geom, prim in self._geoms[arm]:
                poses = view @ link_T[owner] @ link_to_geom
                data = np.ascontiguousarray(
                    np.transpose(poses, (0, 2, 1)).ravel().astype(np.float32))
                glBindBuffer(GL_ARRAY_BUFFER, prim._buffers[1])
                glBufferSubData(GL_ARRAY_BUFFER, 0, data.nbytes,
                                data.ctypes.data_as(ctypes.c_void_p))

        color, _ = self._offscreen.render(self._scene, flags=pyrender.RenderFlags.RGBA)
        return color

    def render(self, batch: Sequence[dict[str, ArmPose]], *,
               intrinsic: Optional[np.ndarray] = None,
               image_hw: Optional[tuple[int, int]] = None) -> np.ndarray:
        """batch: sequence of {arm_model: ArmPose}; returns (B, h, w, 4) uint8 RGBA.

        Without `intrinsic` and `image_hw` the tiles come back whole, at `tile_size` and
        `tile_intrinsic()`. With them each tile is cropped about its principal point to the
        field they ask for and scaled to `image_hw`, which is the same image the renderer would
        have produced had it been built with that intrinsic. `intrinsic` may be (3,3) for the
        whole batch or (B,3,3) per configuration; `image_hw` is shared, since the result is one
        array.

        Alpha is premultiplied into RGB, so a tile composites as `rgb + background * (1 - a)`
        (`compositing.composite_over` does this) and scaling in this form stays correct.
        """
        assert (intrinsic is None) == (image_hw is None), (
            "pass both intrinsic and image_hw, or neither"
        )
        color = self._render_canvas(batch)
        th, tw = self.tile_size
        if intrinsic is None:
            tiles = np.empty((self.batch_size, th, tw, 4), dtype=np.uint8)
            for i in range(self.batch_size):
                r_i, c_i = divmod(i, self.cols)
                tiles[i] = color[r_i * th:(r_i + 1) * th, c_i * tw:(c_i + 1) * tw]
            return tiles

        intrinsic = np.asarray(intrinsic, dtype=np.float64)
        if intrinsic.ndim == 2:
            intrinsic = np.broadcast_to(intrinsic, (self.batch_size, 3, 3))
        assert intrinsic.shape == (self.batch_size, 3, 3), (
            f"intrinsic must be (3,3) or ({self.batch_size},3,3), got {intrinsic.shape}"
        )
        h, w = int(image_hw[0]), int(image_hw[1])
        out = np.empty((self.batch_size, h, w, 4), dtype=np.uint8)
        for i in range(self.batch_size):
            out[i] = self._crop_and_resize(color, i, intrinsic[i], (h, w))
        return out

    def render_varied(self, batch: Sequence[dict[str, ArmPose]], *,
                      intrinsic: np.ndarray,
                      image_hws: Sequence[tuple[int, int]]) -> list[np.ndarray]:
        """Render one batch whose tiles have different output sizes.

        The scene render and framebuffer readback are shared exactly as in
        :meth:`render`; only the final crop/resize is performed per tile.  This
        is useful for independently augmented views, whose sampled aspect
        ratios usually make every output size different.
        """
        assert len(batch) == self.batch_size, (
            f"expected {self.batch_size} configurations, got {len(batch)}"
        )
        assert len(image_hws) == self.batch_size, (
            f"expected {self.batch_size} image sizes, got {len(image_hws)}"
        )
        intrinsic = np.asarray(intrinsic, dtype=np.float64)
        assert intrinsic.shape == (self.batch_size, 3, 3), (
            f"intrinsic must be ({self.batch_size},3,3), got {intrinsic.shape}"
        )

        color = self._render_canvas(batch)
        return [
            self._crop_and_resize(color, i, intrinsic[i], image_hw)
            for i, image_hw in enumerate(image_hws)
        ]

    def close(self) -> None:
        self._offscreen.delete()
        shutil.rmtree(self._shader_dir, ignore_errors=True)

    def __enter__(self) -> "BatchArmRenderer":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
