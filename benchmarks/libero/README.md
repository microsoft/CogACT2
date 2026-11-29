# LIBERO

LIBERO evaluates 40 manipulation tasks across the Spatial, Object, Goal and
LIBERO-10 suites. The full evaluation runs 50 episodes per task (2,000 total).

## Setup

LIBERO requires an NVIDIA GPU with EGL support. With the shared model
environment active, install the simulator and task assets from the repository root.
[Model setup](../README.md#install-the-shared-model-environment) · [Pinned LIBERO source](https://github.com/Lifelong-Robot-Learning/LIBERO/tree/8f1084e3132a39270c3a13ebe37270a43ece2a01)

```bash
bash benchmarks/libero/setup/install.sh
```

## Run

Run one episode of Spatial task 0.

```bash
bash benchmarks/run.sh libero smoke \
  --checkpoint microsoft/CogACT2-LIBERO --output outputs/libero-smoke
```

Run all four suites.

```bash
bash benchmarks/run.sh libero evaluate \
  --checkpoint microsoft/CogACT2-LIBERO --output outputs/libero-full
```

For ten episodes on two LIBERO-10 tasks, append `--suites libero_10 --tasks 0 1 --episodes 5`.

## Protocol and scoring

- **Initialization.** The simulator and model use base seed 42. Each task cycles
  through its official initial states in file order. The robot settles for 10
  steps with zero arm motion and an open gripper. The upstream reference uses
  five all-zero actions. [Reference loop](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/8f1084e3132a39270c3a13ebe37270a43ece2a01/libero/lifelong/metric.py#L120)
- **Actions.** CogACT2 uses the instruction, current and historical scene and
  wrist images, and robot states to predict 16 absolute pose and gripper targets. The
  `OSC_POSE` controller executes the first 8 before replanning. Set
  `--exec-steps N` to choose 1–16. Inference uses EMA weights, visual-only
  guidance at scale 1.5, 10 sampling steps and BF16 autocast. [Model settings](protocol.py)
- **Episode limit.** The default is 600 policy actions, excluding settling.
  For openpi's suite limits, use
  `--max-steps libero_spatial=220 libero_object=280 libero_goal=300 libero_10=520`.
  Supply one limit per selected suite. [LIBERO default](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/8f1084e3132a39270c3a13ebe37270a43ece2a01/libero/configs/eval/default.yaml#L7) · [openpi settings](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/examples/libero/main.py#L60)
- **Score.** `summary.json` reports successes and `success_rate_percent` per
  suite and overall. In `manifest.json`, `success_steps` records the first
  successful policy step (counting from 1), or `null` for a timeout.

## Predict a LIBERO action chunk in Python

<details>
<summary>Run the model directly on a recorded LIBERO-Spatial observation</summary>

Run this example from the repository root in the shared model environment.

```bash
python - microsoft/CogACT2-LIBERO <<'PY'
import gzip
import json
import sys

import numpy as np
import torch

from cogact.inference.serve import decode_request, load_model, verify_checkpoint
from benchmarks.libero import protocol
from benchmarks.libero_common.adapter import absolute_action, decode_action_chunk

settings = protocol.model_settings
checkpoint = verify_checkpoint(sys.argv[1])
settings.validate_checkpoint(checkpoint)

with gzip.open("benchmarks/libero/sample_observation.json.gz", "rt") as f:
    observation = json.load(f)
inputs = decode_request(observation, settings.IMAGE_TYPES)

with load_model(checkpoint, settings.BACKBONE_PIN, protocol.MODEL_OPTIONS) as model, torch.inference_mode():
    result, = model.step(**inputs, return_dict=True, verbose=False)

chunk = decode_action_chunk(result, settings.ROBOT_CHUNK_SIZE)
actions = np.stack([absolute_action(pos, rot, grip[0]) for pos, rot, grip in chunk])
print(observation["instruction"])
print("Action chunk shape", actions.shape)
print("First action", actions[0].round(4))
PY
```

The `(16, 7)` array gives position in metres, axis-angle rotation in radians
and a gripper command (`-1` opens, `+1` closes). [Sample observation](sample_observation.json.gz)

</details>
