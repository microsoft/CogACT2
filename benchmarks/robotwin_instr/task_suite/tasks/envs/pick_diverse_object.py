import numpy as np
import sapien.core as sapien
import transforms3d as t3d

from ._base_task import Base_Task
from ._if_eval import apply_if_eval_step_limit
from ._if_grounding import named_object_lifted_and_held
from ._pick_diverse_object_pool import (
    SEEN_POOL,
    UNSEEN_POOL,
    _apple_top_down_actor_config,
    familiarity_for_seed,
    target_for_seed,
)
from .utils import *
from ._GLOBAL_CONFIGS import *


class pick_diverse_object(Base_Task):
    """Pick one noun-named object from a familiarity-homogeneous scene.

    Even raw seeds create four-object all-Seen scenes; odd raw seeds create
    four-object all-Unseen scenes. Every scene contains four distinct nouns, so the
    noun-only instruction uniquely identifies the target. This is a scene-level
    object-familiarity split, not a same-scene target-only causal contrast.
    """

    def setup_demo(self, **kwags):
        # Eval calls setup_demo twice with the same seed (expert check + rollout).
        self._seed = int(kwags.get("seed", 0))
        super()._init_task_env_(**kwags)
        apply_if_eval_step_limit(self)

    def _active_pool(self):
        familiarity = familiarity_for_seed(self._seed)
        pool = SEEN_POOL if familiarity == "seen" else UNSEEN_POOL
        if len(pool) < 4:
            raise RuntimeError(f"The {familiarity} pool requires four distinct nouns")
        return familiarity, pool

    def _target_variant(self, pool):
        return target_for_seed(self._seed, pool)

    @staticmethod
    def _sample_pose(occupied, radius, xlim, ylim, qpos, rotate_rand=False,
                     rotate_lim=(0, 0, 0)):
        """Sample a collision-aware center using manifest placement radii."""
        for _ in range(120):
            cand = rand_pose(
                xlim=list(xlim),
                ylim=list(ylim),
                qpos=list(qpos),
                rotate_rand=rotate_rand,
                rotate_lim=list(rotate_lim),
            )
            if all(
                np.hypot(cand.p[0] - xy[0], cand.p[1] - xy[1])
                > radius + other_radius + 0.025
                for xy, other_radius in occupied
            ):
                return cand
        return None

    def _distractor_nouns(self, pool, target_noun, rng):
        candidates = [noun for noun in pool if noun != target_noun]
        order = rng.permutation(len(candidates))
        return [candidates[int(i)] for i in order[:3]]

    def _placement_indices(self, variants, pool, rng):
        self.placement_policy = "radius-first"
        tie_breakers = rng.random(len(variants))
        return sorted(
            range(len(variants)),
            key=lambda i: (-pool[variants[i][0]]["placement_radius"], tie_breakers[i]),
        )

    def _spawn_pose(self, occupied, entry, is_target, rng, xlim=(-0.27, 0.27)):
        pose = self._sample_pose(
            occupied,
            entry["placement_radius"],
            xlim=xlim,
            ylim=(-0.22, 0.06),
            qpos=entry["rest_qpos"],
            rotate_rand=entry["rotate_rand"],
            rotate_lim=entry["rotate_lim"],
        )
        if pose is None:
            raise UnStableError(
                f"pick_diverse_object: no free spot for {entry['asset']} "
                f"(placement radius {entry['placement_radius']:.3f})"
            )

        # Sample an upright or side pose for each bottle.
        if entry["grasp_strategy"] == "bottle":
            upright = rng.random() < 0.5
            if upright:
                base = [0.66, 0.66, -0.25, -0.25]
                jitter = t3d.euler.euler2quat(0, rng.uniform(-1, 1), 0)
            else:
                base = (
                    [0.707, 0.0, 0.0, 0.707]
                    if pose.p[0] > 0
                    else [0.707, 0.0, 0.0, -0.707]
                )
                jitter = t3d.euler.euler2quat(0, 0, rng.uniform(-0.4, 0.4))
            quat = t3d.quaternions.qmult(base, jitter)
            pose = sapien.Pose(
                [float(pose.p[0]), float(pose.p[1]), float(pose.p[2])],
                quat,
            )
            if is_target:
                self._target_bottle_upright = upright
        return pose

    def load_actors(self):
        rng = np.random.default_rng(self._seed)
        familiarity, pool = self._active_pool()
        target_noun, target_asset, target_model_id = self._target_variant(pool)
        distractor_nouns = self._distractor_nouns(pool, target_noun, rng)

        variants = [(target_noun, target_asset, target_model_id, True)]
        for noun in distractor_nouns:
            entry = pool[noun]
            model_ids = entry["model_ids"]
            model_id = int(model_ids[int(rng.integers(len(model_ids)))])
            variants.append((noun, entry["asset"], model_id, False))
        # Place larger objects first, using a seeded draw to break ties.
        order = self._placement_indices(variants, pool, rng)

        self.target_familiarity = familiarity
        self.scene_familiarity = familiarity
        self.target_noun = target_noun
        self.target = None
        self.distractors = []
        self.distractor_info = []
        self.scene_objects = []
        self._target_bottle_upright = False
        self._approach_axis_z = None

        occupied = []
        for idx in order:
            noun, asset, model_id, is_target = variants[idx]
            entry = pool[noun]
            radius = entry["placement_radius"]
            pose = self._spawn_pose(occupied, entry, is_target, rng)
            actor = create_actor(
                self,
                pose=pose,
                modelname=asset,
                convex=True,
                model_id=model_id,
                is_static=False,
            )
            if actor is None:
                raise UnStableError(f"pick_diverse_object: failed to place {asset}")
            if entry["grasp_strategy"] == "apple_top_down":
                if asset != "035_apple" or model_id != 1:
                    raise ValueError(
                        "apple_top_down is restricted to native 035_apple/base1 metadata"
                    )
                actor.config = _apple_top_down_actor_config(actor.config)
            occupied.append((np.asarray(pose.p[:2], dtype=float), radius))
            self.add_prohibit_area(
                actor if actor.config is not None else actor.get_pose(),
                padding=max(0.04, radius),
            )

            spawn_pose = actor.get_pose()
            record = {
                "actor": actor,
                "noun": noun,
                "modelname": asset,
                "model_id": model_id,
                "role": "target" if is_target else "distractor",
                "familiarity": familiarity,
                "placement_index": len(self.scene_objects),
                "spawn_position": tuple(float(value) for value in spawn_pose.p),
                "spawn_quaternion": tuple(float(value) for value in spawn_pose.q),
            }
            self.scene_objects.append(record)
            tag = f"{noun}/{asset}base{model_id}"
            if is_target:
                self.target = actor
                self.target_modelname = asset
                self.target_id = model_id
                self.target_entry = entry
            else:
                self.distractors.append(record)
                self.distractor_info.append(tag)

        self.delay(2)
        self.target_origin_z = float(self.target.get_pose().p[2])

    def play_once(self):
        self.info["target"] = (
            f"{self.target_noun}/{self.target_modelname}base{self.target_id}"
        )
        self.info["target_noun"] = self.target_noun
        self.info["target_asset"] = self.target_modelname
        self.info["target_model_id"] = int(self.target_id)
        self.info["target_familiarity"] = self.target_familiarity
        self.info["scene_familiarity"] = self.scene_familiarity
        self.info["scene_objects"] = [
            {
                "noun": item["noun"],
                "asset": item["modelname"],
                "model_id": int(item["model_id"]),
                "role": item["role"],
                "familiarity": item["familiarity"],
                "placement_index": int(item["placement_index"]),
            }
            for item in self.scene_objects
        ]
        self.info["placement_policy"] = self.placement_policy
        self.info["placement_sequence"] = [
            item["noun"] for item in self.scene_objects
        ]
        self.info["distractors"] = list(self.distractor_info)

        arm_tag = ArmTag("right" if self.target.get_pose().p[0] > 0 else "left")
        strategy = self.target_entry["grasp_strategy"]
        kwargs = dict(self.target_entry["grasp_kwargs"])
        if strategy == "cup":
            kwargs["contact_point_id"] = [0, 2][int(arm_tag == "left")]
        elif strategy == "shoe":
            kwargs["gripper_pos"] = 0
        elif strategy == "bottle":
            kwargs["pre_grasp_dis"] = 0.08 if self._target_bottle_upright else 0.1
        grasp = self.grasp_actor(self.target, arm_tag=arm_tag, **kwargs)
        self.move(grasp)
        ee = np.asarray(self.get_arm_pose(arm_tag), dtype=np.float64)
        ee_rotation = t3d.quaternions.quat2mat(ee[3:7])
        self._approach_axis_z = float(ee_rotation[:, 0][2])
        # World-z works for both top and side grasps; arm-axis lift does not.
        self.move(self.move_by_displacement(arm_tag, z=0.12))

        # Literal noun phrase (no '/') is substituted verbatim by RoboTwin.
        self.info["info"] = {"{A}": f"the {self.target_noun}", "{a}": str(arm_tag)}
        self.info["oracle_signals"] = {
            "approach_axis_z": round(self._approach_axis_z, 3),
        }
        return self.info

    def check_success(self):
        return named_object_lifted_and_held(
            self,
            self.target,
            self.target_modelname,
            self.target_origin_z,
        )
