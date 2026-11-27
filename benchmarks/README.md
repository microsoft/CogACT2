# CogACT inference and benchmark evaluation

The six benchmarks share one model environment and launcher. Choose a guide for
simulator setup, compatible checkpoints and scoring. Run commands from the
repository root.

| Benchmark guide | Launcher argument | What it evaluates |
| --- | --- | --- |
| [LIBERO](libero/README.md) | `libero` | 40 tasks across the Spatial, Object, Goal and LIBERO-10 suites |
| [LIBERO-plus](libero_plus/README.md) | `libero_plus` | Robustness to seven kinds of perturbations |
| [LIBERO-Pro](libero_pro/README.md) | `libero_pro` | Object, position, semantic and task perturbations |
| [RoboDojo](robodojo/README.md) | `robodojo` | Dual-arm ARX X5 manipulation across 54 Isaac Sim task configurations |
| [RoboTwin](robotwin/README.md) | `robotwin` | 50 dual-arm tasks in clean and randomized scenes |
| [RoboTwin-Instr](robotwin_instr/README.md) | `robotwin-instr` | Instruction following under matched scene conditions across six dimensions |

## Quick Start

Use the bundled LIBERO observation to check that CogACT can load your checkpoint
and predict a sequence of robot actions. You can run the example on a single
NVIDIA GPU before setting up a simulator.

### Install the shared model environment

From the repository root on Linux, run the installer with a runtime directory.
It creates a Python 3.10 Conda environment at `env-model/` inside that directory.
All six benchmarks can share it.

```bash
bash benchmarks/inference/setup-model.sh outputs/model-runtime
conda activate "$PWD/outputs/model-runtime/env-model"
```

Activate this environment again in each new shell. For a standalone bundle,
copy `benchmarks/`, `LICENCE.txt`, `NOTICE` and `THIRD_PARTY_NOTICES.md` into one
directory and run the commands from there.

### Choose a checkpoint

Pass a model ID or its Hugging Face URL to `--checkpoint`.

| Hugging Face model ID | Benchmarks |
| --- | --- |
| [microsoft/CogACT2-LIBERO](https://huggingface.co/microsoft/CogACT2-LIBERO) | LIBERO, LIBERO-Pro, LIBERO-plus |
| [microsoft/CogACT2-RoboTwin-CleanRandom](https://huggingface.co/microsoft/CogACT2-RoboTwin-CleanRandom) | RoboTwin, RoboTwin-Instr |
| [microsoft/CogACT2-RoboTwin-Clean](https://huggingface.co/microsoft/CogACT2-RoboTwin-Clean) | RoboTwin |
| [microsoft/CogACT2-RoboDojo](https://huggingface.co/microsoft/CogACT2-RoboDojo) | RoboDojo |

On first use, the loader downloads the checkpoint and its backbone. For private
or gated models, run `hf auth login` with an account that has read access. You
can also pass a local checkpoint directory containing `config.yaml`, `weights_ema.pt`,
`norm_config.json` and `action_feature.json`.

### Predict a LIBERO action chunk

This optional check uses a recorded LIBERO-Spatial observation and requires only
the model environment. [Sample observation](libero/sample_observation.json.gz)

<details>
<summary>Run inference on the sample observation</summary>

```bash
python - microsoft/CogACT2-LIBERO <<'PY'
import gzip
import json
import sys

import numpy as np
import torch

from benchmarks.inference.inference import decode_request, load_model, verify_checkpoint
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

Look for `Action chunk shape (16, 7)` and seven finite values for the first action.
They give the target position in metres, axis-angle rotation in radians and
gripper command (`-1` opens and `+1` closes).

</details>

## Run one evaluation

With the shared model environment active, install the LIBERO simulator and run
one episode of LIBERO-Spatial task 0. Use a new output directory for each run.

```bash
bash benchmarks/libero/setup/install.sh
bash benchmarks/run.sh libero smoke \
  --checkpoint microsoft/CogACT2-LIBERO --output outputs/libero-smoke
```

To evaluate all 40 tasks with the default 50 episodes per task, run

```bash
bash benchmarks/run.sh libero evaluate \
  --checkpoint microsoft/CogACT2-LIBERO --output outputs/libero-full
```

The launcher runs on GPU 0 by default. Use `--gpu ID` to select another GPU.
For a custom installation, use `--runtime DIR` for the simulator and
`--model-runtime DIR` for the directory containing `env-model/`.

## Results and verification

After the smoke test, open `outputs/libero-smoke/summary.json` for the episode
count and success rate. The adjacent `manifest.json` records the checkpoint,
tasks, seeds and evaluation settings. Keep both files when sharing a score.

If a run fails, check `outputs/libero-smoke.server.log` for model startup errors
and `outputs/libero-smoke.eval.log` for simulator or rollout errors. To recompute
the score from the saved records, run

```bash
python benchmarks/libero/summarize.py outputs/libero-smoke/manifest.json
```
