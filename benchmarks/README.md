# CogACT2 benchmarks

All six benchmarks share a model server and launcher. Choose a guide for
simulator setup, evaluation commands and scoring. Run commands from the repository root.

| Benchmark guide | Launcher argument | What it evaluates |
| --- | --- | --- |
| [LIBERO](libero/README.md) | `libero` | 40 tasks across the Spatial, Object, Goal and LIBERO-10 suites |
| [LIBERO-plus](libero_plus/README.md) | `libero_plus` | Robustness to seven kinds of perturbations |
| [LIBERO-Pro](libero_pro/README.md) | `libero_pro` | Object, position, semantic and task perturbations |
| [RoboDojo](robodojo/README.md) | `robodojo` | Dual-arm ARX X5 manipulation across 54 Isaac Sim task configurations |
| [RoboTwin](robotwin/README.md) | `robotwin` | 50 dual-arm tasks in clean and randomized scenes |
| [RoboTwin-Instr](robotwin_instr/README.md) | `robotwin-instr` | Instruction following across six tasks with matched scenes |

## Quick Start

### Install the shared model environment

The benchmarks use the JSON inference server in the top-level `cogact/` package.
On Linux with Conda, Git, curl and an NVIDIA GPU, install and activate the
shared Python 3.10 environment.

```bash
bash benchmarks/inference/setup-model.sh outputs/model-runtime
conda activate "$PWD/outputs/model-runtime/env-model"
```

For a standalone source bundle, keep `benchmarks/` and `cogact/` side by side
with `LICENCE.txt`, `NOTICE` and `THIRD_PARTY_NOTICES.md`.

### Run a smoke episode

With the model environment active, install the simulator for your benchmark.
For example, these commands run one episode of LIBERO-Spatial task 0.

```bash
bash benchmarks/libero/setup/install.sh
bash benchmarks/run.sh libero smoke \
  --checkpoint microsoft/CogACT2-LIBERO --output outputs/libero-smoke
```

The launcher starts and stops the server. Use a new `--output` directory for
each run. `--checkpoint` accepts a Hugging Face model ID, its model page URL or
a local directory. For restricted models, use `hf auth login` with an account
that has access. [Released checkpoints](../README.md#benchmark-evaluation)

Use `--gpu ID` to select a GPU (default `0`), `--runtime DIR` for a custom
simulator installation and `--model-runtime DIR` for the directory containing
`env-model/`.

To check a prediction before installing a simulator, activate the model
environment and run `cogact-infer` on the recorded LIBERO observation.
[Server and sample request](../README.md#inference) · [LIBERO Python example](libero/README.md#predict-a-libero-action-chunk-in-python)

## Results

The output directory contains the score in `summary.json` and the run settings
in `manifest.json`. Model and simulator logs are alongside the directory as
`<output>.server.log` and `<output>.eval.log`. To rescore the LIBERO smoke
episode from its saved manifest, run

```bash
python benchmarks/libero/summarize.py outputs/libero-smoke/manifest.json
```
