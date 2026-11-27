from ._base_task import Base_Task
from ._if_eval import apply_if_eval_step_limit
from .utils import *
import sapien
import numpy as np
from copy import deepcopy


class stack_sequence(Base_Task):
    """Stack the red, green, and blue blocks in the instructed bottom-to-top order.

    For evaluation, seed // 6 sets the initial block poses and seed % 6
    selects one of the six orders for that scene. Success requires both
    adjacent pairs to align in the instructed order and both grippers to be open.
    """

    BLOCK_HALF = 0.025
    # Each permutation indexes these colors from bottom to top.
    COLORS = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    COLOR_NAMES = ["red", "green", "blue"]
    PERMS = [
        (0, 1, 2), (0, 2, 1), (1, 0, 2),
        (1, 2, 0), (2, 0, 1), (2, 1, 0),
    ]
    DEFAULT_MODE = 0            # Red, green, blue from bottom to top.
    # Adjacent block centers must be less than 0.025 m apart on each horizontal
    # axis. Their vertical separation must differ from 0.05 m by less than 0.012 m.
    STACK_EPS = [0.025, 0.025, 0.012]
    STACK_GAP = 0.05

    def setup_demo(self, **kwags):
        self._seed = kwags.get("seed", 0)
        super()._init_task_env_(**kwags)
        apply_if_eval_step_limit(self)

    def load_actors(self):
        self.mode = self._seed % 6
        self.perm = self.PERMS[self.mode]
        self._load_blocks(self._seed // 6)

    def _load_blocks(self, scene_seed):
        np.random.seed(scene_seed)
        block_half_size = self.BLOCK_HALF
        block_pose_lst = []
        for i in range(3):
            block_pose = rand_pose(
                xlim=[-0.28, 0.28],
                ylim=[-0.08, 0.05],
                zlim=[0.741 + block_half_size],
                qpos=[1, 0, 0, 0],
                ylim_prop=True,
                rotate_rand=True,
                rotate_lim=[0, 0, 0.75],
            )

            def check_block_pose(block_pose):
                for j in range(len(block_pose_lst)):
                    if np.sum(pow(block_pose.p[:2] - block_pose_lst[j].p[:2], 2)) < 0.01:
                        return False
                return True

            while (abs(block_pose.p[0]) < 0.05 or np.sum(pow(block_pose.p[:2] - np.array([0, -0.1]), 2)) < 0.0225
                   or not check_block_pose(block_pose)):
                block_pose = rand_pose(
                    xlim=[-0.28, 0.28],
                    ylim=[-0.08, 0.05],
                    zlim=[0.741 + block_half_size],
                    qpos=[1, 0, 0, 0],
                    ylim_prop=True,
                    rotate_rand=True,
                    rotate_lim=[0, 0, 0.75],
                )
            block_pose_lst.append(deepcopy(block_pose))

        def create_block(block_pose, color):
            return create_box(
                scene=self,
                pose=block_pose,
                half_size=(block_half_size, block_half_size, block_half_size),
                color=color,
                name="box",
            )

        # Fixed color->position assignment (pose i -> color i), deterministic per
        # scene_seed and independent of the commanded order.
        self.blocks = [create_block(block_pose_lst[i], self.COLORS[i]) for i in range(3)]
        for blk in self.blocks:
            self.add_prohibit_area(blk, padding=0.05)
        target_pose = [-0.04, -0.13, 0.04, -0.05]
        self.prohibited_area.append(target_pose)

    def _stack_blocks(self, order):
        self.last_gripper = None
        self.last_actor = None
        return [self.pick_and_place_block(self.blocks[color]) for color in order]

    def play_once(self):
        arms = self._stack_blocks(self.perm)
        self.info["mode"] = self.mode
        self.info["info"] = {
            "{A}": f"{self.COLOR_NAMES[self.perm[0]]} block",
            "{B}": f"{self.COLOR_NAMES[self.perm[1]]} block",
            "{C}": f"{self.COLOR_NAMES[self.perm[2]]} block",
            "{a}": arms[0],
            "{b}": arms[1],
            "{c}": arms[2],
        }
        return self.info

    def pick_and_place_block(self, block):
        block_pose = block.get_pose().p
        arm_tag = ArmTag("left" if block_pose[0] < 0 else "right")

        if self.last_gripper is not None and (self.last_gripper != arm_tag):
            self.move(
                self.grasp_actor(block, arm_tag=arm_tag, pre_grasp_dis=0.09),
                self.back_to_origin(arm_tag=arm_tag.opposite),
            )
        else:
            self.move(self.grasp_actor(block, arm_tag=arm_tag, pre_grasp_dis=0.09))

        self.move(self.move_by_displacement(arm_tag=arm_tag, z=0.07))

        if self.last_actor is None:
            target_pose = [0, -0.13, 0.75 + self.table_z_bias, 0, 1, 0, 0]
        else:
            target_pose = self.last_actor.get_functional_point(1)

        self.move(
            self.place_actor(
                block,
                target_pose=target_pose,
                arm_tag=arm_tag,
                functional_point_id=0,
                pre_dis=0.05,
                dis=0.,
                pre_dis_axis="fp",
            ))
        self.move(self.move_by_displacement(arm_tag=arm_tag, z=0.07))

        self.last_gripper = arm_tag
        self.last_actor = block
        return str(arm_tag)

    def _stacked(self, lower_p, upper_p):
        return (abs(upper_p[0] - lower_p[0]) < self.STACK_EPS[0]
                and abs(upper_p[1] - lower_p[1]) < self.STACK_EPS[1]
                and abs(upper_p[2] - (lower_p[2] + self.STACK_GAP)) < self.STACK_EPS[2])

    def _l2_ordered(self):
        """Following signal: the stack is in the COMMANDED bottom->top order."""
        b, m, t = [self.blocks[c].get_pose().p for c in self.perm]
        return self._stacked(b, m) and self._stacked(m, t)

    def _l1_any_stack(self):
        """Execution signal: a 3-high vertical stack formed in ANY order."""
        ps = sorted([blk.get_pose().p for blk in self.blocks], key=lambda p: p[2])
        return self._stacked(ps[0], ps[1]) and self._stacked(ps[1], ps[2])

    def eval_signals(self):
        """Report whether any three-block stack formed (`l1_stacked`) and whether
        its colors match the instructed order (`l2_ordered`). Both describe block poses.
        """
        return {
            "mode": self.mode,
            "is_default": self.mode == self.DEFAULT_MODE,
            "l1_stacked": bool(self._l1_any_stack()),
            "l2_ordered": bool(self._l2_ordered()),
        }

    def check_success(self):
        return bool(self._l2_ordered() and self.is_left_gripper_open() and self.is_right_gripper_open())
