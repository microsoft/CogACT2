# Evaluate CogACT on LIBERO

The launcher evaluates a CogACT checkpoint on LIBERO-Spatial, LIBERO-Object,
LIBERO-Goal and LIBERO-10. Each suite contains ten tasks. One command starts
the model server, runs the simulator and reports the success rate.

## Setup

Run the commands below from the repository root on Linux with Conda, Git, curl
and an NVIDIA GPU with EGL support. To install the shared CogACT inference
environment and check a prediction on the bundled observation, follow the
[Quick Start](../README.md#quick-start).

With the inference environment ready, run the installer. You can skip
`git submodule update --init --recursive` for this benchmark because the script
clones the [official LIBERO repository](https://github.com/Lifelong-Robot-Learning/LIBERO).

```bash
conda activate "$PWD/outputs/model-runtime/env-model"
bash benchmarks/libero/setup/install.sh
```

The setup script checks out the simulator, task assets and initial states at the
[pinned LIBERO revision](https://github.com/Lifelong-Robot-Learning/LIBERO/tree/8f1084e3132a39270c3a13ebe37270a43ece2a01).
It creates a separate Python 3.8.13 simulator environment under
`outputs/libero-release/runtime/`. To install elsewhere, pass the directory to
`setup/install.sh` and use `--runtime DIR` when launching.

## Run an evaluation

Run one episode of LIBERO-Spatial task 0 to check your checkpoint and simulator
together. Choose a new output directory for each run. The launcher writes
`summary.json` there. [LIBERO checkpoint on Hugging Face](https://huggingface.co/microsoft/CogACT2-LIBERO)

```bash
checkpoint=microsoft/CogACT2-LIBERO
bash benchmarks/run.sh libero smoke \
  --checkpoint "$checkpoint" --output outputs/libero-smoke
```

For the full benchmark, `evaluate` runs all 40 tasks with 50 episodes each
(2,000 episodes total).

```bash
bash benchmarks/run.sh libero evaluate \
  --checkpoint "$checkpoint" --output outputs/libero-full
```

For a 10-episode run on two LIBERO-10 tasks, append
`--suites libero_10 --tasks 0 1 --episodes 5` to `evaluate`. Both modes use
GPU 0 by default. Pass `--gpu ID` to select another GPU.

## Evaluation protocol

- **Initialization.** The simulator and CogACT action sampling use a fixed base
  seed of 42. Each task uses its official initial states in episode order,
  starting again at the first state once all have been used. The simulator takes
  10 settling steps with zero arm motion and an open gripper. The upstream LIBERO
  reference evaluator uses five all-zero actions. [Upstream evaluation loop](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/8f1084e3132a39270c3a13ebe37270a43ece2a01/libero/lifelong/metric.py#L120)
- **Actions.** CogACT uses the task instruction, current and historical scene
  and wrist images, and robot states to predict 16 actions. Each action specifies
  an absolute end-effector pose and a gripper command. LIBERO executes the first
  8 actions with its native `OSC_POSE` controller, then CogACT replans. Use
  `--exec-steps N` to execute 1–16 actions per prediction. Inference defaults
  to EMA weights, CFG 1.5 (`visual_only`), 10 sampling steps and BF16 autocast.
  [CogACT protocol](protocol.py)
- **Episode length.** The pinned LIBERO configuration allows 600 policy actions
  per episode in each suite, excluding settling. An episode ends as soon as
  LIBERO signals success or the action budget runs out. [LIBERO evaluation config](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/8f1084e3132a39270c3a13ebe37270a43ece2a01/libero/configs/eval/default.yaml#L7)

To use openpi's per-suite action budgets, append
`--max-steps libero_spatial=220 libero_object=280 libero_goal=300 libero_10=520`
to the full evaluation command. For a subset, supply one limit for each selected
suite. [openpi LIBERO settings](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/examples/libero/main.py#L60)

## Results

Open `outputs/libero-full/summary.json` for the success count, episode count and
success rate per suite and overall. The overall `success_rate_percent` is the
percentage of evaluated episodes that succeeded. The model and simulator logs
are alongside the output directory in `outputs/libero-full.server.log` and
`outputs/libero-full.eval.log`.

The run's `manifest.json` records the checkpoint hashes, seeds and step limits.
Each task's `success_steps` lists the step at which each episode first succeeded
(counting from 1), or `null` for a timeout. To print the summary again after a
run, use the saved manifest.

```bash
python benchmarks/libero/summarize.py outputs/libero-full/manifest.json
```
