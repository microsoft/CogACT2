"""External XPL policy: history, HTTP model input and absolute EE output."""
from collections import deque
import copy
import hashlib

import numpy as np

from benchmarks.inference.inference import encode_image
from benchmarks.xpl_common.arx_x5 import absolute_ee_actions, canonical_state, finite
from . import protocol

def sampling_seed(episode_seed, chunk_index):
    """Derive request-owned RNG seeds independently of worker assignment."""
    digest = hashlib.sha256(f"{episode_seed}:{chunk_index}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % 2**63


def model_input(obs, history_camera, seed):
    images, intrinsics, extrinsics = [], [], []
    for camera in [history_camera] + [obs["vision"][name] for name in protocol.CAMERAS]:
        rgb = np.asarray(camera["color"])
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3 or 0 in rgb.shape:
            raise ValueError("Expected nonempty uint8 RGB camera image")
        height, width = rgb.shape[:2]
        intrinsic = finite(camera["intrinsic_matrix"], (3, 3), "intrinsics").astype(np.float32)
        intrinsic[0] /= width
        intrinsic[1] /= height
        extrinsic = np.asarray(camera["extrinsics_matrix"], dtype=np.float32)
        if extrinsic.shape == (3, 4):
            extrinsic = np.vstack([extrinsic, [0, 0, 0, 1]]).astype(np.float32)
        images.append(encode_image(rgb))
        intrinsics.append(intrinsic.tolist())
        extrinsics.append(finite(extrinsic, (4, 4), "world2cam").tolist())
    state = canonical_state(obs)
    instruction = obs["instruction"]
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("Missing benchmark instruction")
    # Lowercase/prefix, resizing, normalization and camera->world are owned by
    # CogACTService using the verified checkpoint; do not repeat them here.
    return dict(images=images, image_types=list(protocol.IMAGE_TYPES), state=state,
                intrinsics=intrinsics, extrinsics=extrinsics, instruction=instruction, seed=seed)


def model_actions(response, execute_steps):
    return [dict(action_type="ee", **action)
            for action in absolute_ee_actions(response, execute_steps, protocol.ROBOT_CHUNK_SIZE)]


class Model:
    """One policy session per sim; a common HTTP server performs B1 inference."""
    def __init__(self, client, execute_steps=protocol.EXECUTE_STEPS):
        self.client = client
        self.execute_steps = execute_steps
        self.seed = None
        self.history = deque(maxlen=1 - protocol.HISTORY_OFFSET)
        self.chunk_index = 0
        self.observation = None

    def prepare_case(self, case_meta):
        seed = case_meta["seed"]
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("Episode seed must be uint32")
        self.seed = seed

    def reset(self):
        if self.seed is None:
            raise RuntimeError("prepare_case must precede reset")
        self.chunk_index = 0
        self.history.clear()
        self.observation = None

    def update_obs(self, obs):
        self.observation = obs
        # Called by the official loop between EVERY executed target action.
        self.history.append(copy.deepcopy(obs["vision"]["cam_head"]))

    def get_action(self):
        payload = model_input(self.observation, self.history[0], sampling_seed(self.seed, self.chunk_index))
        result = model_actions(self.client.predict(payload), self.execute_steps)
        self.chunk_index += 1
        return {"actions": result}

    def episode_fields(self):
        return {"model_queries": self.chunk_index}
