"""One native RoboDojo policy connection, with dense history in control frames."""
from collections import deque
from hashlib import sha256
import json
from uuid import uuid4

import numpy as np

from benchmarks.inference.inference import encode_image
from benchmarks.xpl_common.arx_x5 import absolute_ee_actions, canonical_state, finite
from . import protocol


def camera_input(camera, origin):
    rgb = np.asarray(camera["color"])
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] not in (3, 4) or 0 in rgb.shape:
        raise ValueError("Expected uint8 RGB or RGBA")
    h, w = rgb.shape[:2]
    intrinsic = finite(camera["intrinsic_matrix"], (3, 3), "intrinsics").astype(float)
    if min(intrinsic[0, 0], intrinsic[1, 1]) <= 0:
        raise ValueError("Expected positive camera focal lengths")
    intrinsic[0] /= w
    intrinsic[1] /= h
    # Isaac supplies a USD camera-to-world pose. EE poses use the environment origin.
    camera_to_world = finite(camera["extrinsic_matrix"], (4, 4), "camera-to-world")
    local_to_world = np.eye(4)
    local_to_world[:3, 3] = finite(origin, (3,), "env_origin")
    local_to_cv = np.diag([1, -1, -1, 1]) @ np.linalg.solve(camera_to_world, local_to_world)
    return rgb[..., :3], intrinsic.tolist(), local_to_cv.tolist()


class Model:
    def __init__(self, client, execute_steps):
        self.client = client
        self.execute_steps = execute_steps
        self.history = deque(maxlen=1 - protocol.HISTORY_OFFSET)
        self.session = None
        self.reset()

    def reset(self):
        if self.session is not None:
            self.client.reset_session(self.session)
        self.session = self.identity = self.frame = self.obs = None
        self.history.clear()

    def update_obs(self, obs):
        identity = obs["episode_identity"]
        key = (identity["task"], identity["eval_seed"], identity["layout_id"])
        frame = obs["control_step"]
        if type(frame) is not int or frame < 0:
            raise ValueError("Expected a nonnegative native control step")
        if self.frame is None:
            if frame != 0:
                raise ValueError("The first observation must be the episode start")
            self.identity = key
        elif key != self.identity or frame != self.frame + 1:
            raise ValueError("Expected consecutive native observations within one episode")
        camera = camera_input(obs["vision"][protocol.CAMERAS[0]], obs["env_origin"])
        self.history.append((camera[0].copy(), camera[1], camera[2]))
        self.obs = obs
        self.frame = frame

    def get_action(self):
        if self.frame is None or (self.session is None and self.frame != 0):
            raise ValueError("First inference must consume the episode-start observation")
        if self.session is None:
            self.session = uuid4().hex
        obs = self.obs
        views = [self.history[0], self.history[-1]]
        views.extend(camera_input(obs["vision"][name], obs["env_origin"]) for name in protocol.CAMERAS[1:])
        instruction = obs["instruction"]
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("Missing RoboDojo task instruction")
        seed_key = json.dumps([protocol.SEED_SCHEME, protocol.POLICY_SEED, *self.identity, self.frame],
                              separators=(",", ":")).encode()
        seed = int.from_bytes(sha256(seed_key).digest()[:8], "big") % 2**63
        result = self.client.predict(dict(
            images=[encode_image(rgb) for rgb, _, _ in views], image_types=list(protocol.IMAGE_TYPES),
            intrinsics=[k for _, k, _ in views], extrinsics=[e for _, _, e in views],
            instruction=instruction, state=canonical_state(obs), seed=seed,
            session_id=self.session, observation_frame_id=self.frame))
        actions = absolute_ee_actions(result, self.execute_steps, protocol.ROBOT_CHUNK)
        for action in actions:
            for side in ("left", "right"):
                name = side + "_ee_joint_state"
                action[name] = np.clip(action[name], 0, 1).tolist()
        return actions
