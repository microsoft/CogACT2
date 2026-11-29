# LIBERO-Pro

LIBERO-Pro evaluates object (`Obj`), position (`Pos`), semantic (`Sem`) and
task (`Task`) perturbations across the four LIBERO suites. The full run covers
160 perturbed tasks with 50 initial states each (8,000 episodes).

## Setup

The simulator requires Python 3.11 with `venv` and an NVIDIA GPU with EGL.
Activate the shared model environment and run the installer from the repository
root. [Model setup](../README.md#install-the-shared-model-environment) · [LIBERO-Pro](https://github.com/Zxy-MLlab/LIBERO-PRO) · [Perturbation data](https://huggingface.co/datasets/zhouxueyang/LIBERO-Pro)

```bash
bash benchmarks/libero_pro/setup/install.sh
```

## Run

Run one episode of Spatial task 0 with the object perturbation.

```bash
bash benchmarks/run.sh libero_pro smoke \
  --checkpoint microsoft/CogACT2-LIBERO --output outputs/libero-pro-smoke
```

Run all four dimensions.

```bash
bash benchmarks/run.sh libero_pro evaluate \
  --checkpoint microsoft/CogACT2-LIBERO --output outputs/libero-pro-full
```

For four semantic-perturbation episodes, append
`--suites libero_spatial --dimensions Sem --tasks 0 1 --episodes 2`. To select
tasks across dimensions, use `--task-keys libero_10_object:2 libero_spatial_lan:4`.

## Protocol and scoring

- **Initialization.** The simulator defaults to seed 7. Each task uses initial
  states in file order from row 0. CogACT2 receives the instruction from the
  task definition, including semantic paraphrases.
- **Actions and limits.** After 10 open-gripper settling steps, the policy
  executes 8 of 16 predicted absolute targets before replanning, using EMA
  weights and visual-only guidance at scale 1.5. Spatial, Object, Goal and
  LIBERO-10 allow 220, 280, 300 and 520 policy actions respectively. [Model settings](protocol.py)
- **Reproduction.** This adapter uses lossless 256 × 256 PNGs and a seed per
  model request. The reference CogACT evaluator uses JPEG and a different
  sampling seed convention. [Reference revision](setup/versions.json) · [Observation adapter](../libero_common/adapter.py)
- **Score.** Each dimension averages its four suite success rates. The full
  `macro_success_rate_percent` averages Obj, Pos, Sem and Task, excluding the
  environment dimension (Env). Subsets report `full_coverage: false`. The
  manifest records initial-state rows and the first successful step per episode,
  or `null` for a timeout.
