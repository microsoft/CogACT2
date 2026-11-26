"""Shared LIBERO-family observation, history and action adapter.

CogACTPolicy maps simulator observations to model requests and absolute actions.
Environment reset, settling and stepping live in rollout.py. The lightweight
model contract is in model_settings.py; importing it does not load this adapter.
"""
from collections import deque
from dataclasses import dataclass
from itertools import islice

import numpy as np
from scipy.spatial.transform import Rotation

from benchmarks.libero_common import model_settings
from benchmarks.inference.inference import encode_image


@dataclass
class Observation:
    """Images and controller-frame state from one simulator step."""

    images: list
    state: dict


def absolute_action(position, rotation, gripper):
    """Pack a world-frame target for native OSC_POSE absolute control."""
    rotation_vector = Rotation.from_matrix(rotation).as_rotvec()
    gripper_command = 1.0 if gripper > 0.5 else -1.0
    return np.concatenate((position, rotation_vector, [gripper_command])).astype(np.float32)


def decode_observation(obs, calibration, transport_size=None):
    """Read raw simulator images and map the observed pose to the controller."""
    images = []
    for key in model_settings.RGB_OBS_KEYS.values():
        pixels = obs[key]
        if pixels.ndim != 3 or pixels.shape[-1] != 3:
            raise ValueError(f"Expected an HWC RGB image for {key}, got {pixels.shape}")
        if pixels.dtype != np.uint8:
            # Preserve upstream float32 normalization and byte rounding for other dtypes.
            normalized = np.clip(pixels.astype(np.float32) / 255, 0, 1)
            pixels = np.rint(normalized * 255).astype(np.uint8)
        if transport_size is not None:
            from PIL import Image
            pixels = np.asarray(Image.fromarray(pixels).resize(
                (transport_size, transport_size), Image.Resampling.LANCZOS
            ))
        # Match the checkpoint's vertically flipped camera convention.
        images.append(np.flip(pixels, axis=0).copy())

    # The checkpoint receives state at the upstream float32 precision.
    state_obs = {name: np.asarray(obs[key], dtype=np.float32)
                 for name, key in model_settings.STATE_OBS_KEYS.items()}
    rotation = (
        Rotation.from_quat(state_obs["eef_quat"]).as_matrix()
        @ np.asarray(calibration["eef_to_controller"])
    )
    state = {
        "ROBOT_RIGHT_TRANS": state_obs["eef_pos"].tolist(),
        "ROBOT_RIGHT_ROT_MAT": rotation.tolist(),
        "FRANKA_GRIPPER": state_obs["gripper_qpos"].tolist(),
    }
    return Observation(images, state)


def decode_action_chunk(result, chunk_size):
    """Reject relative, malformed or non-finite targets before simulation."""
    if result["action_type_info"].get("needs_step_by_step", False):
        raise ValueError("Server must return absolute action targets")

    action = result["action"]
    positions = np.asarray(action["ROBOT_RIGHT_TRANS"])
    rotations = np.asarray(action["ROBOT_RIGHT_ROT_MAT"])
    grippers = np.asarray(action["ROBOT_RIGHT_GRIPPER"])
    if (
        positions.shape != (chunk_size, 3)
        or rotations.shape != (chunk_size, 3, 3)
        or grippers.shape != (chunk_size, 1)
    ):
        raise ValueError("Invalid action shapes")
    if not all(np.isfinite(array).all() for array in (positions, rotations, grippers)):
        raise ValueError("Non-finite model action")
    return zip(positions, rotations, grippers)


class CogACTPolicy:
    """Maintain episode history and emit one absolute action per control step."""

    def __init__(self, client, instruction, calibration, seed, transport_size=None,
                 exec_steps=model_settings.ROBOT_CHUNK_SIZE):
        if type(exec_steps) is not int or not 1 <= exec_steps <= model_settings.ROBOT_CHUNK_SIZE:
            raise ValueError("exec_steps must be an integer in 1..16")
        self.exec_steps = exec_steps
        self.transport_size = transport_size
        self.client = client
        self.instruction = instruction
        self.calibration = calibration
        self.seed = seed

        # These counters span every episode in this task.
        self.episodes = 0
        self.calls = 0
        self.steps = 0

    def reset(self):
        """Clear episode-local history and actions; retain task-wide counters."""
        self.history = deque(maxlen=1 - model_settings.HISTORY_OFFSET)
        self.actions = deque()
        self.request_index = 0
        self.episodes += 1

    def _request_action_chunk(self, observation):
        past_images, past_state = self.history[0]
        payload = {
            "images": [
                encode_image(image)
                for image in past_images + observation.images
            ],
            "image_types": list(model_settings.IMAGE_TYPES),
            "state": observation.state,
            "history_state": past_state,
            "instruction": self.instruction,
            "intrinsics": self.calibration["intrinsics"] * 2,
            # Keep each request's sampling noise stable regardless of concurrent scheduling order.
            "seed": self.seed * 1000000000 + (self.episodes - 1) * 100000 + self.request_index,
        }
        result = self.client.predict(payload)
        # Validate the full prediction, then keep only the prefix to execute.
        # Discard the tail so the next request uses a fresh observation.
        chunk = decode_action_chunk(result, model_settings.ROBOT_CHUNK_SIZE)
        self.actions.extend(islice(chunk, self.exec_steps))
        self.calls += 1
        self.request_index += 1

    def get_action(self, obs):
        observation = decode_observation(obs, self.calibration, self.transport_size)
        # Record every step, including steps consuming cached actions. Until
        # 31 frames exist, history[0] repeats the episode's first observation.
        self.history.append((observation.images, observation.state))
        if not self.actions:
            self._request_action_chunk(observation)

        target_pos, target_rot, gripper = self.actions.popleft()
        self.steps += 1
        return absolute_action(target_pos, target_rot, gripper[0])
