"""Calibration reads usable geometry and closes its environment without stepping."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from benchmarks.libero_common.geometry import calibration


class CalibrationEnv:
    def __init__(self):
        self.offset = Rotation.from_euler('z', 90, degrees=True).as_matrix()
        self.controller = SimpleNamespace(ee_pos=np.array([.1, .2, .3]), ee_ori_mat=self.offset.copy())
        self.env = SimpleNamespace(robots=[SimpleNamespace(controller=self.controller)], sim=object())
        self.steps = 0
        self.closed = False
        self.bad_goal = False

    def reset(self):
        return self.observation()

    def observation(self):
        return {'robot0_eef_pos': self.controller.ee_pos.copy(),
                'robot0_eef_quat': Rotation.from_matrix(self.controller.ee_ori_mat @ self.offset.T).as_quat(),
                'agentview_image': np.zeros((64, 64, 3), dtype=np.uint8)}

    def step(self, action):
        self.steps += 1
        self.controller.goal_pos = action[:3].copy() + (1 if self.bad_goal else 0)
        self.controller.goal_ori = Rotation.from_rotvec(action[3:6]).as_matrix()
        self.controller.ee_pos = action[:3].copy()
        self.controller.ee_ori_mat = self.controller.goal_ori.copy()
        return self.observation(), 0, False, {}

    def close(self):
        self.closed = True


TASK = SimpleNamespace(problem_folder='suite', bddl_file='task.bddl')


def camera_matrix(*args):
    return np.array([[64., 0., 32.], [0., 64., 32.], [0., 0., 1.]])


class GeometryTests(unittest.TestCase):
    def test_geometry_has_controller_transform_and_normalized_intrinsics_without_actions(self):
        env = CalibrationEnv()
        with patch('libero.libero.envs.OffScreenRenderEnv', return_value=env), \
                patch('robosuite.utils.camera_utils.get_camera_intrinsic_matrix', side_effect=camera_matrix):
            result = calibration(TASK, '/bddl', 64, 'absolute')
        np.testing.assert_allclose(result['eef_to_controller'], env.offset)
        np.testing.assert_allclose(result['intrinsics'], [[[1., 0., .5], [0., 1., .5], [0., 0., 1.]]] * 2)
        self.assertEqual(set(result), {'eef_to_controller', 'intrinsics', 'image_shape'})
        self.assertEqual(env.steps, 0)
        self.assertFalse(env.controller.use_delta)
        self.assertTrue(env.closed)

    def test_reset_failure_closes_the_environment(self):
        env = CalibrationEnv()
        with patch('libero.libero.envs.OffScreenRenderEnv', return_value=env), \
                patch.object(env, 'reset', side_effect=RuntimeError('reset failed')):
            with self.assertRaisesRegex(RuntimeError, 'reset failed'):
                calibration(TASK, '/bddl', 64, 'absolute')
        self.assertTrue(env.closed)
