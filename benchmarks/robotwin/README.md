# Evaluate CogACT on RoboTwin with XPolicyLab

This evaluation runs 50 dual-arm manipulation tasks in two configurations.
`demo_clean` uses seen instructions and `demo_randomized` uses unseen instructions.

## Setup

Run the commands from the repository root on Linux with Conda, Git, curl, an
NVIDIA GPU with Vulkan support, and a CUDA toolkit with `nvcc` and a C++
compiler. Allow at least 80 GB for the environments, checkpoint, archives and
assets. First install the [shared CogACT inference environment](../README.md#install-the-shared-model-environment).

```bash
conda activate "$PWD/outputs/model-runtime/env-model"
bash benchmarks/robotwin/setup/install.sh
```

The installer checks out RoboTwin, XPolicyLab, cuRobo and PyTorch3D, builds the
simulator in its own Python 3.10 environment and downloads the official assets.
The default location is `outputs/robotwin-release/runtime/`. On Ubuntu the
simulator also needs Vulkan, EGL and OpenGL libraries, GLib and FFmpeg.
[RoboTwin repository](https://github.com/RoboTwin-Platform/RoboTwin) · [XPolicyLab repository](https://github.com/XPolicyLab/XPolicyLab) · [Pinned sources and assets](setup/versions.json)

## Run an evaluation

The smoke test runs one expert-admitted episode of `adjust_bottle` under
`demo_clean`. Use a new output directory for each run. Choose either RoboTwin
checkpoint on Hugging Face. [CleanRandom](https://huggingface.co/microsoft/CogACT2-RoboTwin-CleanRandom) · [Clean](https://huggingface.co/microsoft/CogACT2-RoboTwin-Clean)

```bash
checkpoint=microsoft/CogACT2-RoboTwin-CleanRandom
bash benchmarks/run.sh robotwin smoke \
  --checkpoint "$checkpoint" --output outputs/robotwin-smoke
```

A full run evaluates 100 admitted episodes for each task in each configuration
(50 tasks × 2 configurations × 100 episodes = 10,000 episodes).

```bash
bash benchmarks/run.sh robotwin evaluate \
  --checkpoint "$checkpoint" --output outputs/robotwin-full
```

For a four-episode run, append `--tasks adjust_bottle lift_pot --task-configs demo_clean --episodes 2`
to `evaluate`. To run multiple task/configuration pairs on one GPU, use
`--sim-workers N`.

## Evaluation protocol

- **Episode selection.** Each task/configuration starts at seed 100000. The
  official evaluator checks each candidate with its expert. A rejected seed is
  logged and the next seed is tried. Only admitted episodes count toward the
  requested number. Both smoke and full runs use 100 instruction candidates.
- **Actions.** CogACT receives the three current camera views and the head-camera
  frame from 30 target actions earlier. It predicts 30 absolute dual-arm
  end-effector targets with continuous gripper commands and executes the first
  20 before replanning. Inference uses EMA weights and visual-only guidance at
  scale 1.5. [CogACT protocol](protocol.py)
- **Episode length.** RoboTwin defines the action limit and success condition
  for each task. Each call to `take_action` counts as one step, including when
  the simulator uses several physics steps to reach the target.

## Results

Open `outputs/robotwin-full/summary.json` for success counts and rates by task
configuration. Each configuration's `success_rate` is the fraction of admitted
episodes that succeeded. `mean_success_rate` weights the selected configurations
equally. Each `<config>-<task>.jsonl` records rejected seeds and the instruction,
step count and outcome of each admitted episode.

```bash
python benchmarks/robotwin/summarize.py outputs/robotwin-full/manifest.json
```
