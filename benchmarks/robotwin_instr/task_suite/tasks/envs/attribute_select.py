from ._base_task import Base_Task
from ._if_eval import apply_if_eval_step_limit
from ._if_grounding import AttributePickMonitor
from .utils import *
from ._GLOBAL_CONFIGS import *
import sapien
import sapien.render as R
import numpy as np
from PIL import Image, ImageDraw


class attribute_select(Base_Task):
    """Select the target object by a single visual feature in RoboTwin-Instr.

    Four feature axes, one env, all built from primitives (self-contained, no
    external assets -- decals are drawn + built in memory, see _attach_decal):
      - color : two same-shape/size cubes, different body color   (red vs blue)
      - decal : two same-color/size cubes, different TOP image     (cat vs dog)
      - shape : two graspable boxes, different shape               (block vs bar)
      - size  : two same-color cubes, different scale              (big vs small)

    Each feature axis uses its own scenes. The seed selects the axis,
    the instructed value and the scene layout.
        axis  = MODES[(seed // 2) % 4]     # which feature axis
        value = seed % 2                   # which feature-value is the target
        scene_seed = seed // 2             # object layout (fixed across the pair)
    So the pair (2k, 2k+1) is the SAME scene + axis, and only the commanded
    target flips -> the policy can only get it right by reading the instruction,
    not by a fixed prior. Report per-axis success + the value-0/value-1 gap.
    """

    TABLE_TOP = 0.741
    LIFT_THRESH = AttributePickMonitor.LIFT_THRESH
    MODES = ["color", "decal", "shape", "size"]

    # two table slots; scene_seed decides which feature-value sits in which slot
    SLOTS = [(-0.13, -0.05), (0.13, -0.05)]
    # scene diversity: per-object xy + yaw jitter, drawn from the SCENE_SEED RNG
    # so the (2k,2k+1) pair still gets identical placement (same-scene preserved),
    # but different scene_seeds vary the layout (guards against a fixed-position
    # shortcut / overfitting). Kept small so both arms + the slim-bar grip stay
    # inside the reachable/graspable envelope.
    JIT_X = 0.025
    JIT_Y = 0.035
    JIT_YAW = np.pi / 7

    CUBE_HALF = 0.03
    BIG_HALF = 0.03                  # 6 cm edge: native blocks_ranking_size range
    SMALL_HALF = 0.02
    BAR_HALF = (0.06, 0.014, 0.025)    # slim, clearly-long bar (long axis 0.12)
    # The bar's long axis exceeds the gripper span, so it must be grasped across
    # its SHORT axis. grasp_actor picks the best-reachable of the given contact
    # ids; restricting the bar to the short-axis pair forces the 90-degree grip.
    BAR_GRASP_IDS = [1, 3]
    DECAL_BODY = (0.42, 0.44, 0.5)     # neutral body for decal cubes (no color cue)
    COLORS = {"red": (0.85, 0.1, 0.1), "blue": (0.1, 0.3, 0.85)}

    PRE_GRASP_DIS = 0.08
    LIFT_Z = 0.12
    TOP_IDS = [0, 1, 2, 3]             # default box top-down grasps

    # per-axis (value0, value1) feature labels; value = seed % 2 picks the target
    AXIS_VALUES = {
        "color": ("red", "blue"),
        "decal": ("cat", "dog"),
        "shape": ("block", "bar"),
        "size": ("big", "small"),
    }

    # Full referring phrase the instruction names for each value. One {ADJ} slot
    # carries the whole phrase so a single template pool works across all axes
    # (the shape axis has no separate adjective -- its feature IS the noun -- so
    # baking attribute+noun into {ADJ} is what keeps the pool uniform).
    AXIS_PHRASES = {
        "color": {"red": "red block", "blue": "blue block"},
        "decal": {"cat": "block with a cat on it", "dog": "block with a dog on it"},
        "shape": {"block": "cube", "bar": "long bar"},
        "size": {"big": "big block", "small": "small block"},
    }

    # ---- lifecycle -------------------------------------------------------
    def setup_demo(self, is_test=False, **kwags):
        self._detach_pick_observer()
        self._pick_monitor = None
        self._seed = kwags.get("seed", 0)
        self._demo_kwargs = dict(kwags)
        super()._init_task_env_(**kwags)
        apply_if_eval_step_limit(self)
        # Policy control starts after setup, without running the oracle.
        self._init_z = {name: float(actor.get_pose().p[2]) for name, actor in
                        (("target", self.target), ("distractor", self.distractor))}
        self._pick_monitor = AttributePickMonitor(self._init_z, self.LIFT_THRESH)
        self._attach_pick_observer()

    def _observe_pick(self):
        if self._pick_monitor is not None:
            self._pick_monitor.observe(self.target.get_pose().p[2], self.distractor.get_pose().p[2],
                                       getattr(self, "take_action_cnt", 0))

    def _attach_pick_observer(self):
        # Observe real physics, even if a wrong object is dropped before the next
        # action-boundary check. Collection and policy actions share this hook.
        scene = self.scene
        original_step = scene.step
        def observed_step():
            result = original_step()
            self._observe_pick()
            return result
        self._pick_observer = (scene, original_step, observed_step)
        scene.step = observed_step

    def _detach_pick_observer(self):
        observer = getattr(self, "_pick_observer", None)
        if observer is not None:
            scene, original_step, observed_step = observer
            if scene.step is observed_step:
                scene.step = original_step
            self._pick_observer = None

    def close_env(self, clear_cache=False):
        self._detach_pick_observer()
        return super().close_env(clear_cache=clear_cache)

    def load_actors(self):
        scene_seed = self._seed // 2
        self.axis = self.MODES[scene_seed % len(self.MODES)]
        self.value = self._seed % 2
        self._load_objects(scene_seed)

    def _load_objects(self, scene_seed):
        np.random.seed(scene_seed)
        v0, v1 = self.AXIS_VALUES[self.axis]
        # scene_seed fixes the PHYSICAL scene: which feature-value sits in which
        # slot -- IDENTICAL across the (2k, 2k+1) pair. Only `value` (which value
        # is NAMED as the target) flips, so the policy can win only by reading the
        # instruction, never by object position (laptop_verb same-scene contrast).
        # (Placing the target at a value-independent slot would let a policy score
        # 100% by grabbing a fixed position without reading anything -- the bug
        # this structure avoids.)
        flip = int(np.random.rand() < 0.5)

        def jit(base):
            return (base[0] + np.random.uniform(-self.JIT_X, self.JIT_X),
                    base[1] + np.random.uniform(-self.JIT_Y, self.JIT_Y),
                    np.random.uniform(-self.JIT_YAW, self.JIT_YAW))

        obj0 = self._make_object(self.axis, v0, jit(self.SLOTS[flip]), "obj0")
        obj1 = self._make_object(self.axis, v1, jit(self.SLOTS[1 - flip]), "obj1")
        self.target, self.distractor = (obj0, obj1) if self.value == 0 else (obj1, obj0)
        # the slim bar (shape value1) needs the short-axis grip; remember it
        self._bar_actor = obj1 if self.axis == "shape" else None

        for a in (self.target, self.distractor):
            self.add_prohibit_area(a, padding=0.05)
        self._init_z = {}

    # ---- object construction --------------------------------------------
    def _make_object(self, axis, val, pose3, name):
        x, y, yaw = pose3
        if axis == "color":
            obj = self._box(x, y, yaw, self.CUBE_HALF, color=self.COLORS[val], name=name)
        elif axis == "size":
            half = self.BIG_HALF if val == "big" else self.SMALL_HALF
            obj = self._box(x, y, yaw, half, color=self.DECAL_BODY, name=name)
        elif axis == "shape":
            half = self.CUBE_HALF if val == "block" else self.BAR_HALF
            obj = self._box(x, y, yaw, half, color=self.DECAL_BODY, name=name)
        elif axis == "decal":
            obj = self._decal_cube(x, y, yaw, self.CUBE_HALF,
                                   _cat_arr() if val == "cat" else _dog_arr(), name)
        else:
            raise ValueError(axis)
        return obj

    @staticmethod
    def _yaw_q(yaw):
        return [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]

    def _box(self, x, y, yaw, half, color, name):
        h = half if isinstance(half, tuple) else (half, half, half)
        z = self.TABLE_TOP + h[2]
        obj = create_box(scene=self, pose=sapien.Pose([x, y, z], self._yaw_q(yaw)),
                         half_size=h, color=color, name=name)
        obj.set_mass(0.01)
        return obj

    def _decal_cube(self, x, y, yaw, half, arr, name):
        """Build a gray cube with an in-memory decal welded on its top face, as
        ONE rigid entity. Built manually (not create_box) because the decal mesh
        must be attached to the render body BEFORE the entity joins the scene --
        SAPIEN forbids attaching shapes to an already-parented render body. The
        returned Actor carries the default box top-down contact points so
        grasp_actor works exactly like a create_box cube.
        """
        ent = sapien.Entity(); ent.set_name(name)
        rc = sapien.physx.PhysxRigidDynamicComponent()
        rc.attach(sapien.physx.PhysxCollisionShapeBox(
            half_size=[half] * 3, material=self.scene.default_physical_material))
        rb = R.RenderBodyComponent()
        rb.attach(R.RenderShapeBox([half] * 3, R.RenderMaterial(base_color=[*self.DECAL_BODY, 1])))
        # decal: texture from array + quad mesh with explicit [0,1] UV (no files)
        tex = R.RenderTexture2D(arr, "R8G8B8A8Unorm", srgb=True)
        mat = R.RenderMaterial(); mat.set_base_color_texture(tex)
        mat.base_color = [1, 1, 1, 1]; mat.roughness = 0.7
        q = half * 0.9
        verts = np.array([[-q, -q, 0], [q, -q, 0], [q, q, 0], [-q, q, 0]], dtype=np.float32)
        tris = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.uint32)
        norms = np.tile([0, 0, 1], (4, 1)).astype(np.float32)
        uvs = np.array([[0, 1], [1, 1], [1, 0], [0, 0]], dtype=np.float32)
        mesh = R.RenderShapeTriangleMesh(verts, tris, norms, uvs, mat)
        mesh.set_local_pose(sapien.Pose([0, 0, half + 0.002]))
        rb.attach(mesh)
        ent.add_component(rc); ent.add_component(rb)
        z = self.TABLE_TOP + half + self.table_z_bias
        ent.set_pose(sapien.Pose([x, y, z], self._yaw_q(yaw)))
        self.scene.add_entity(ent)
        obj = Actor(ent, self._box_data(half))
        obj.set_mass(0.01)
        return obj

    @staticmethod
    def _box_data(half):
        """Minimal actor-data dict = default create_box top-down contact set."""
        return {
            "center": [0, 0, 0],
            "extents": [half, half, half],
            "scale": [half, half, half],
            "target_pose": [[[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 1], [0, 0, 0, 1]]],
            "contact_points_pose": [
                [[0, 0, 1, 0], [1, 0, 0, 0], [0, 1, 0, 0.0], [0, 0, 0, 1]],
                [[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0.0], [0, 0, 0, 1]],
                [[-1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0.0], [0, 0, 0, 1]],
                [[0, 0, -1, 0], [-1, 0, 0, 0], [0, 1, 0, 0.0], [0, 0, 0, 1]],
            ],
            "transform_matrix": np.eye(4).tolist(),
            "functional_matrix": [
                [[1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 0, 0.0], [0.0, 0, -1.0, -1], [0.0, 0.0, 0.0, 1.0]],
                [[1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 0, 0.0], [0.0, 0, -1.0, 1], [0.0, 0.0, 0.0, 1.0]],
            ],
            "contact_points_description": [],
            "contact_points_group": [[0, 1, 2, 3]],
            "contact_points_mask": [True],
            "target_point_description": ["The center point on the bottom of the box."],
        }

    # ---- oracle ----------------------------------------------------------
    def _lift_object(self, obj):
        arm_tag = ArmTag("left" if obj.get_pose().p[0] < 0 else "right")
        self.arm_tag = arm_tag

        ids = self.BAR_GRASP_IDS if (self._bar_actor is not None and obj is self._bar_actor) else self.TOP_IDS
        self.move(self.grasp_actor(obj, arm_tag=arm_tag,
                                   pre_grasp_dis=self.PRE_GRASP_DIS, grasp_dis=0.0,
                                   contact_point_id=ids))
        self.move(self.move_by_displacement(arm_tag, z=self.LIFT_Z))

    def play_once(self):
        self._lift_object(self.target)
        sig = self.eval_signals()
        self.info["mode"] = self.axis
        self.info["info"] = {"{ADJ}": self._adj_phrase()}
        self.info["signals"] = sig
        return self.info

    def _adj_phrase(self):
        v = self.AXIS_VALUES[self.axis][self.value]
        return self.AXIS_PHRASES[self.axis][v]

    # ---- success ---------------------------------------------------------
    def _lifted(self):
        self._observe_pick()
        return self._pick_monitor.lifted if self._pick_monitor is not None else None

    def eval_signals(self):
        self._observe_pick()
        return dict(self._pick_monitor.signals(), axis=self.axis, value=self.value)

    def _raw_success(self):
        """Target is lifted and the distractor has never crossed the lift
        threshold in this episode. Used by the pair-gate trial-run,
        and eval -- NEVER call check_success from a trial-run (recursion)."""
        if self._pick_monitor is None:
            return False
        self._observe_pick()
        return bool(self._pick_monitor.success)

    # Pair-gate cache (class-level, survives across episodes in one process):
    # scene_seed -> "is the OTHER value of this scene also oracle-doable?".
    _pair_ok = {}

    def check_success(self):
        """A correct pick counts if the expert can also pick the other target.

        Both episodes share the completed expert verdict. An execution error
        propagates to the evaluator and leaves the scene uncached.
        """
        if not self._raw_success():
            return False
        scene_seed = self._seed // 2
        task_class = type(self)
        if scene_seed not in task_class._pair_ok:
            partner_seed = scene_seed * 2 + (1 - self._seed % 2)
            buddy = task_class()
            try:
                buddy.setup_demo(**dict(self._demo_kwargs, seed=partner_seed))
                buddy.play_once()
                ok = bool(buddy._raw_success())
            finally:
                buddy.close_env()
            task_class._pair_ok[scene_seed] = ok
        return self._raw_success() and task_class._pair_ok[scene_seed]


# --- procedural decals (drawn to RGBA arrays, never written to disk) -------
def _cat_arr(S=256):
    img = Image.new("RGBA", (S, S), (248, 240, 229, 255)); d = ImageDraw.Draw(img)
    cx, cy = S * 0.5, S * 0.52; fur = (238, 150, 60, 255)
    d.polygon([(cx - 0.34 * S, cy - 0.06 * S), (cx - 0.46 * S, cy - 0.48 * S),
               (cx - 0.02 * S, cy - 0.24 * S)], fill=fur)
    d.polygon([(cx + 0.34 * S, cy - 0.06 * S), (cx + 0.46 * S, cy - 0.48 * S),
               (cx + 0.02 * S, cy - 0.24 * S)], fill=fur)
    d.ellipse([cx - 0.40 * S, cy - 0.28 * S, cx + 0.40 * S, cy + 0.44 * S], fill=fur)
    for sx in (-1, 1):
        d.ellipse([cx + sx * 0.18 * S - 0.07 * S, cy - 0.02 * S,
                   cx + sx * 0.18 * S + 0.07 * S, cy + 0.12 * S], fill=(30, 30, 30, 255))
    return np.asarray(img, dtype=np.uint8)


def _dog_arr(S=256):
    img = Image.new("RGBA", (S, S), (247, 240, 230, 255)); d = ImageDraw.Draw(img)
    cx, cy = S * 0.5, S * 0.5; fur = (150, 100, 60, 255); ear = (105, 68, 40, 255)
    d.ellipse([cx - 0.50 * S, cy - 0.22 * S, cx - 0.14 * S, cy + 0.42 * S], fill=ear)
    d.ellipse([cx + 0.14 * S, cy - 0.22 * S, cx + 0.50 * S, cy + 0.42 * S], fill=ear)
    d.ellipse([cx - 0.36 * S, cy - 0.34 * S, cx + 0.36 * S, cy + 0.38 * S], fill=fur)
    d.ellipse([cx - 0.18 * S, cy + 0.06 * S, cx + 0.18 * S, cy + 0.38 * S], fill=(210, 180, 145, 255))
    for sx in (-1, 1):
        d.ellipse([cx + sx * 0.15 * S - 0.06 * S, cy - 0.10 * S,
                   cx + sx * 0.15 * S + 0.06 * S, cy + 0.03 * S], fill=(30, 30, 30, 255))
    return np.asarray(img, dtype=np.uint8)
