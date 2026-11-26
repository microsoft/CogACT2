# CogACT inference and benchmark evaluation

The six benchmark adapters share a model server and launcher. Each guide covers
simulator setup, evaluation and scoring. Run the commands from the repository root.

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

Activate this prefix again when opening a new shell.

### Predict a LIBERO action chunk

Set `checkpoint` to a LIBERO-compatible export. All six benchmarks accept a local
directory, a Hugging Face model ID such as `microsoft/CogACT2-LIBERO`, or a model page
URL such as `https://huggingface.co/microsoft/CogACT2-LIBERO`. An existing local
directory takes precedence over a model ID with the same name.

The directory or model repository must contain `weights_ema.pt`, `config.yaml`,
`norm_config.json` and `action_feature.json` at its root. For a Hub repository,
the loader caches these files and `meta.json` if present. The required backbone
is also downloaded from Hugging Face on first use. For private or gated
repositories, use `hf auth login` with an account that has read access.

```bash
checkpoint=microsoft/CogACT2-LIBERO
```

The sample comes from a LIBERO-Spatial rollout. It contains the task instruction,
current and historical images from the scene and wrist cameras, the corresponding
robot states, camera intrinsics and the sampling seed. [Sample observation](libero/sample_observation.json.gz)

```bash
python - "$checkpoint" <<'PY'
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

Look for `Action chunk shape (16, 7)` followed by `First action` and seven
finite numbers. The first three give the target position in metres, the next
three give the axis-angle rotation in radians, and the last controls the
gripper (`-1` opens, `+1` closes). The values depend on your checkpoint.

To execute predictions in the simulator, continue with the one-episode LIBERO
smoke test below. [Run one evaluation](#run-one-evaluation)

## Directory layout

To run from a standalone directory, copy `benchmarks/` and the licenses there.

```bash
mkdir -p bundle
cp -R benchmarks LICENCE.txt licenses bundle/
cd bundle
```

```text
benchmarks/
├── run.sh                     # One server + simulators; owns process cleanup
├── inference/
│   ├── inference.py           # Checkpoint loader, HTTP server and ModelClient
│   ├── cogact/                # Bundled inference service, model builders and action utilities
│   ├── batching.py            # Optional FIFO batching of real requests
│   ├── provenance.py          # Model/source/runtime identity and upstream pins
│   ├── setup-model.sh
│   └── model-requirements.txt
├── xpl_common/                # Shared XPolicyLab adapter code
│   └── arx_x5.py              # Tool pose and gripper conversions for RoboDojo and RoboTwin
├── libero_common/             # Model contract, observation/action adapter, rollout, scores
├── libero/
├── libero_plus/
├── libero_pro/
├── robodojo/
├── robotwin/
├── robotwin_if/
└── tests/                     # Public runtime and evaluator contracts
```

Each benchmark has `protocol.py`, `evaluate.py`, `summarize.py`, a guide and
`setup/` with installation scripts and pinned source/assets. The HTTP server loads
`inference/cogact/inference/model_inference_batch.py` for all benchmarks.
That service uses `state_utils.py` for robot state and `extra_params.py` for
auxiliary model inputs. Its model builders, encoders, action heads and
normalization code are in the same bundled package. For RoboDojo, the service
retains the first head-camera frame of each episode.

| Benchmark | Setup, protocol and usage |
|---|---|
| LIBERO | [Guide](libero/README.md) |
| LIBERO-plus | [Guide](libero_plus/README.md) |
| LIBERO-Pro | [Guide](libero_pro/README.md) |
| RoboDojo | [Guide](robodojo/README.md) |
| RoboTwin XPL | [Guide](robotwin/README.md) |
| RoboTwin-Instr | [Guide](robotwin_if/README.md) |

## Run one evaluation

With the inference environment active, install the simulator for the benchmark
you want to run. The bundled model loader supports DiT action heads.
The selected checkpoint must include
`weights_ema.pt`, `config.yaml`,
`norm_config.json` and `action_feature.json`. Startup validates the input/model
contract, strictly loads EMA and records actual file hashes. Training metadata
from `meta.json` is optional.
All public adapters accept compatible checkpoint exports; no internal experiment
name, training step or reference-model hash is required by the public loader.
Use a benchmark-compatible EMA export with `vla_name: CogACT2`. For v4.5
LIBERO and RoboTwin release exports, the loader applies the fixed DiT, VLM
and state settings in memory. LIBERO uses the old dataset layout. The file
hashes recorded for each run identify the original checkpoint files.

```bash
bash benchmarks/libero/setup/install.sh

bash benchmarks/run.sh libero smoke \
  --checkpoint https://huggingface.co/microsoft/CogACT2-LIBERO --output outputs/libero-smoke

bash benchmarks/run.sh libero evaluate \
  --checkpoint /path/to/checkpoint --output outputs/libero-full
```

The full LIBERO run covers 40 tasks with 50 episodes per task by default.
Pass `--episodes N` to choose a different episode count per task. The launcher
uses GPU 0 by default. Pass `--gpu ID` to select another GPU.

Inference uses FP32 weights, BF16 autocast and SDPA by default. Pass `--fp32`
for full FP32 inference with autocast and TF32 disabled.

The launcher manages its own server and simulator processes and stops them on
completion or failure. `--runtime` selects the benchmark's simulator installation.
The model runs in the active environment. For directory-based installations,
`--model-runtime DIR` selects `DIR/env-model` explicitly, and an existing
`env-model` in the simulator runtime takes precedence over the active environment.
Output directories must be new. Every benchmark defaults to one simulator
worker per GPU and one request per model call (`--sim-workers 1 --max-batch-size 1`). Workers take whole work
units in the supplied order, or in the benchmark's default order when the
selection is omitted. Concurrent workers can finish in a different order. Tasks retain
their original identities and episode ordering; the CLI does not automatically
repeat runs, retry failed trajectories or substitute seeds.

## Results and verification

`manifest.json` records actual scope, checkpoint identity, protocol, seeds,
settings and completed results. `summary.json` contains observed scores after
validating coverage and episode records. Subsets are identified as subsets;
engineering failures do not silently become scored model failures.

```bash
python benchmarks/libero/summarize.py \
  outputs/libero-full/manifest.json
```

The public summarizer reads actual results without changing the budget or
trajectory. Use the evaluator's explicit options for a new protocol evaluation.
There is no release-approval flag in public results. Current LIBERO-family scores
require explicit task budgets and per-episode success steps. Plus requires its
explicit instruction/aggregation protocol; Pro requires explicit dispatch scope.
RoboTwin-Instr scores require initialization-only admission and explicit block IDs.
Historical formats or protocols require their corresponding archive reader; missing evidence
is not inferred by the public scorer.

LIBERO-family calibration reads camera intrinsics and the observed-to-controller
rotation from a separate reset environment. It takes no control steps. Active
controller probes and their error reports are separate diagnostics and do not run
as part of public evaluation.

The launcher saves logs in `.server.log` / `.eval.log`. Manifests retain key
model/simulator dependency versions, model identity and effective evaluation settings.
Public setup and evaluation do not export complete installed-package inventories.
GPU hardware metadata is optional: if the five-second `nvidia-smi` query fails or
returns no information, `hardware` is `null` and a warning is written to the
server/evaluator log. This does not prevent inference or score generation.
Source commit/dirty state is recorded when
Git metadata is available; archives without Git record null values. Model identity
validation remains enforced; benchmark setup uses fixed source refs. Keep the source
version or archive alongside results when citing a run.

RoboTwin and RoboTwin-Instr check required imports, runtime paths, assets and
configuration files at startup. RoboTwin-Instr also checks its task bridge.
Exact package versions, clean Git state and equality with setup receipts are
separate reproducibility checks. Public startup does not
require `installation.json`. Runtime source/import paths and asset/config identities
are retained in the manifest. Benchmark source archives without Git metadata record a null revision.
Both setup scripts finish with a readiness check. Experiment baselines and full
asset audits are outside the public installation flow. RoboTwin retains a
lightweight asset receipt for installation reuse.

LIBERO, Plus and Pro also check the selected runtime's import/data paths and
required files without requiring a clean Git checkout or setup receipts. Their
`benchmark.commit`, `benchmark.dirty` and `benchmark.path` record the actual source
at startup; archives without Git metadata record null commit/dirty values.
Setup still installs the listed reference versions and verifies downloads.
Pro checks each selected task's BDDL/init-state hashes before loading; a subset
does not require every unselected perturbation file. Other source versions are
not guaranteed compatible, and successful execution alone does not establish
comparability with scores from the reference environment.

Tests use standard-library `unittest`: model/HTTP/batching tests run in the model
environment; benchmark adapter/rollout tests use the environment named in each
benchmark guide. Public tests and runtime have no dependency on experimental or
cloud orchestration tools.
