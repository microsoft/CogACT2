# Evaluate CogACT on LIBERO-Pro

This release evaluates object (`Obj`), position (`Pos`), semantic (`Sem`) and
task (`Task`) perturbations. Each of these four dimensions covers LIBERO-Spatial,
LIBERO-Object, LIBERO-Goal and LIBERO-10, with ten tasks per suite and 50
initial states per task.

## Setup

Run the commands from the repository root on Linux with Conda, Git, curl,
Python 3.11 with `venv`, and an NVIDIA GPU with EGL support. Follow the shared
[Quick Start](../README.md#quick-start) to install CogACT and check a prediction
with a LIBERO-compatible checkpoint. Then install the simulator.

```bash
conda activate "$PWD/outputs/model-runtime/env-model"
bash benchmarks/libero_pro/setup/install.sh
```

The installer clones LIBERO-Pro, creates a separate Python 3.11 simulator
environment under `outputs/libero-pro-release/runtime/`, and downloads and
verifies the 320 task-definition and initial-state files for these four
dimensions. It uses `python3.11` by default. [LIBERO-Pro repository](https://github.com/Zxy-MLlab/LIBERO-PRO) · [Perturbation data](https://huggingface.co/datasets/zhouxueyang/LIBERO-Pro) · [Pinned revisions](setup/versions.json)

## Run an evaluation

The smoke test runs one episode of Spatial task 0 with the Obj perturbation.
Use the same checkpoint as LIBERO and a new output directory for each run. [LIBERO checkpoint on Hugging Face](https://huggingface.co/microsoft/CogACT2-LIBERO)

```bash
checkpoint=microsoft/CogACT2-LIBERO
bash benchmarks/run.sh libero_pro smoke \
  --checkpoint "$checkpoint" --output outputs/libero-pro-smoke
```

The full run evaluates all 160 perturbed tasks with 50 episodes each (8,000
episodes total).

```bash
bash benchmarks/run.sh libero_pro evaluate \
  --checkpoint "$checkpoint" --output outputs/libero-pro-full
```

For four episodes, append `--suites libero_spatial --dimensions Sem --tasks 0 1 --episodes 2`
to `evaluate`. To select individual tasks across dimensions, use exact keys such
as `--task-keys libero_10_object:2 libero_spatial_lan:4`.

## Evaluation protocol

- **Initialization.** The simulator defaults to seed 7. It uses each task's
  initial states in file order, starting at row 0. Shorter runs use the first
  requested rows, up to 50. CogACT receives the language instruction from the
  task definition, including semantic paraphrases.
- **Actions and limits.** The simulator takes 10 open-gripper settling steps.
  CogACT uses EMA weights and visual-only guidance at scale 1.5 to predict 16
  absolute end-effector targets. It executes the first 8 before replanning.
  Spatial, Object, Goal and LIBERO-10 allow 220, 280, 300 and 520 policy
  actions respectively. An episode stops on upstream success or at its limit.
  [CogACT protocol](protocol.py)
- **Comparing runs.** This adapter sends lossless PNG images at 256 × 256 and
  derives a sampling seed for each model request. The reference CogACT evaluator
  uses JPEG and a different sampling seed convention. [Reference evaluator](https://github.com/v-xchen-v/libero-pro-eval/tree/334386ff0098a56fe302ddc8bbe506a9ee240966)

## Results

Open `outputs/libero-pro-full/summary.json` for the 16 suite–dimension success
rates. Each dimension score is the mean success rate across its four suites.
The full `macro_success_rate_percent` is `(Obj + Pos + Sem + Task) / 4`,
excluding the environment (`Env`) dimension.

Shorter selections report `full_coverage: false`. Each task's manifest record
lists its initial-state rows and the first successful policy step per episode,
with `null` for a timeout.

```bash
python benchmarks/libero_pro/summarize.py outputs/libero-pro-full/manifest.json
```
