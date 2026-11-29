# RoboTwin

RoboTwin evaluates 50 dual-arm tasks with XPolicyLab. `demo_clean` uses seen
instructions and `demo_randomized` uses unseen instructions. A full run tests
100 expert-admitted episodes per task in each configuration (10,000 total).

## Setup

With the shared model environment active, run the installer from the repository
root. Allow at least 80 GB for environments, checkpoints and assets. The
simulator requires an NVIDIA GPU with Vulkan, a CUDA toolkit with `nvcc`, a
C++ compiler, Vulkan/EGL/OpenGL libraries, GLib and FFmpeg. The installer
builds the pinned simulator and cuRobo in a separate Python 3.10 environment.
[Model setup](../README.md#install-the-shared-model-environment) · [RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin) · [XPolicyLab](https://github.com/XPolicyLab/XPolicyLab) · [Dependency pins](setup/versions.json)

```bash
bash benchmarks/robotwin/setup/install.sh
```

## Run

Run one `adjust_bottle` episode in `demo_clean`. Both released RoboTwin
checkpoints are supported. [CleanRandom](https://huggingface.co/microsoft/CogACT2-RoboTwin-CleanRandom) · [Clean](https://huggingface.co/microsoft/CogACT2-RoboTwin-Clean)

```bash
bash benchmarks/run.sh robotwin smoke \
  --checkpoint microsoft/CogACT2-RoboTwin-CleanRandom --output outputs/robotwin-smoke
```

Run both configurations.

```bash
bash benchmarks/run.sh robotwin evaluate \
  --checkpoint microsoft/CogACT2-RoboTwin-CleanRandom --output outputs/robotwin-full
```

For four clean episodes, append `--tasks adjust_bottle lift_pot --task-configs demo_clean --episodes 2`.
Use `--sim-workers N` to run multiple task/configuration pairs on one GPU.

## Protocol and scoring

- **Episode selection.** The expert checks seeds in order from 100000 for each
  task/configuration pair. Rejected seeds are logged and skipped. Both modes use
  100 instruction candidates.
- **Actions.** CogACT2 uses three current camera views and the head-camera
  frame from 30 actions earlier. With EMA weights and visual-only guidance at
  scale 1.5, it executes 20 of 30 predicted absolute dual-arm targets before
  replanning. Each `take_action` call counts as one step toward the task's
  native limit. [Model settings](protocol.py)
- **Score.** Each configuration reports the fraction of admitted episodes that
  succeeded. `mean_success_rate` averages the selected configurations equally.
  Each `<config>-<task>.jsonl` records skipped seeds and the instruction,
  step count and outcome of each admitted episode.
