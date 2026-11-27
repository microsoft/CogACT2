# Evaluate CogACT on LIBERO-plus

LIBERO-plus tests robustness to seven kinds of perturbations across LIBERO-Spatial,
LIBERO-Object, LIBERO-Goal and LIBERO-10. A full run evaluates all 10,030
perturbed tasks once.

## Setup

Run the commands from the repository root on Linux with Conda, Git, curl and an
NVIDIA GPU with EGL support. Allow about 25 GB for the simulator and assets,
in addition to your checkpoint and model environment. Follow the shared
[Quick Start](../README.md#quick-start) to install CogACT and check a prediction
with a LIBERO-compatible checkpoint. Then install the simulator.

```bash
conda activate "$PWD/outputs/model-runtime/env-model"
bash benchmarks/libero_plus/setup/install.sh
```

The installer clones the benchmark, downloads and verifies its asset archive,
and creates a separate Python 3.8.13 environment under
`outputs/libero-plus-release/runtime/`. It installs ImageMagick there if the
host lacks MagickWand. [LIBERO-plus repository](https://github.com/sylvestf/LIBERO-plus) · [Pinned source and assets](setup/versions.json)

## Run an evaluation

Start with one episode on the first perturbed Spatial task. Use the same
checkpoint as LIBERO and a new output directory for each run. [LIBERO checkpoint on Hugging Face](https://huggingface.co/microsoft/CogACT2-LIBERO)

```bash
checkpoint=microsoft/CogACT2-LIBERO
bash benchmarks/run.sh libero_plus smoke \
  --checkpoint "$checkpoint" --output outputs/libero-plus-smoke
```

Run all 10,030 episodes across the four suites with the same checkpoint.

```bash
bash benchmarks/run.sh libero_plus evaluate \
  --checkpoint "$checkpoint" --output outputs/libero-plus-full
```

For a two-episode run, append `--suites libero_spatial --tasks 0 1` to
`evaluate`. Task IDs start at 0 within each suite. To evaluate a perturbation
category across suites, use a filter such as `--categories "Sensor Noise"`.

## Evaluation protocol

- **Episodes.** Each task uses its first official initial state. The simulator
  defaults to seed 42. After 10 open-gripper settling steps, the policy has up to
  600 actions to reach LIBERO's success condition. [Upstream evaluation instructions](https://github.com/sylvestf/LIBERO-plus/blob/4976dc30028e805ff8094b55501d532c48fec182/README.md#-evaluation)
- **Observations.** For language perturbations, CogACT receives the official
  perturbed instruction verbatim. For other perturbations, it receives the base
  instruction with scene and perturbation labels removed. Visual perturbations
  are applied at 256 × 256. The adapter resizes to 512 × 512 before the model's
  own 256 × 256 resize.
- **Actions.** CogACT uses EMA weights and visual-only guidance at scale 1.5.
  It predicts 16 absolute end-effector poses and gripper commands, executes the
  first 8 and replans. [CogACT protocol](protocol.py)

## Results

Open `outputs/libero-plus-full/summary.json` for success counts and rates by suite
and perturbation category. The overall `success_rate_percent` gives every
episode equal weight. A full run divides total successes by 10,030 and converts
the fraction to a percentage. Subsets report their own denominator and
`full_coverage: false`.

`tasks.json` lists the selected IDs, perturbations and model instructions.
To print the summary again, run the scorer on the saved manifest.

```bash
python benchmarks/libero_plus/summarize.py outputs/libero-plus-full/manifest.json
```
