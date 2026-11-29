# LIBERO-plus

LIBERO-plus tests robustness to seven types of perturbation across the four
LIBERO suites. A full run evaluates each of the 10,030 perturbed tasks once.

## Setup

Use an NVIDIA GPU with EGL and allow about 25 GB for the simulator and assets.
Activate the shared model environment and run the installer from the repository
root. It installs ImageMagick if the host lacks MagickWand.
[Model setup](../README.md#install-the-shared-model-environment) · [Pinned source and assets](setup/versions.json)

```bash
bash benchmarks/libero_plus/setup/install.sh
```

## Run

Run one episode on the first perturbed Spatial task.

```bash
bash benchmarks/run.sh libero_plus smoke \
  --checkpoint microsoft/CogACT2-LIBERO --output outputs/libero-plus-smoke
```

Run all four suites.

```bash
bash benchmarks/run.sh libero_plus evaluate \
  --checkpoint microsoft/CogACT2-LIBERO --output outputs/libero-plus-full
```

Append `--suites libero_spatial --tasks 0 1` to select two tasks by zero-based
ID, or `--categories "Sensor Noise"` to select a perturbation across suites.

## Protocol and scoring

- **Episodes.** Each task uses its first official initial state. The simulator
  defaults to seed 42, takes 10 open-gripper settling steps and allows 600
  policy actions. [Upstream evaluation](https://github.com/sylvestf/LIBERO-plus/blob/4976dc30028e805ff8094b55501d532c48fec182/README.md#-evaluation)
- **Perturbations.** Language tasks use the official perturbed instruction verbatim.
  Other tasks use the base instruction with scene and perturbation labels removed.
  Visual perturbations are applied at 256 × 256, resized to 512 × 512 for
  transport, then resized to 256 × 256 by the model.
- **Actions.** The policy executes 8 of 16 predicted absolute pose and gripper
  targets before replanning, using EMA weights and visual-only guidance at scale 1.5.
  [Model settings](protocol.py)
- **Score.** `success_rate_percent` weights each evaluated episode equally.
  `summary.json` also reports rates by suite and perturbation category.
  Subsets use their own denominator and set `full_coverage` to `false`.
  `tasks.json` records task IDs, perturbations and model instructions.
