# Evaluate CogACT on RoboDojo

Run CogACT on RoboDojo's Isaac Sim benchmark with the dual-arm ARX X5. The 54
task configurations cover generalization, precision, long-horizon manipulation,
memory and open tasks. RoboDojo reports both success and partial task credit.

## Setup

Run the commands from the repository root on Linux with Conda, Git, curl, a
C/C++ toolchain, CMake, FFmpeg and Vulkan tools (`vulkaninfo`). Check your
NVIDIA workstation against the [Isaac Sim 5.1 requirements](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/requirements.html).
For unattended startup after accepting the Isaac Sim EULA, export `OMNI_KIT_ACCEPT_EULA=YES`.

Install the [shared CogACT inference environment](../README.md#install-the-shared-model-environment).
Then pass the launcher's default simulator directory to the RoboDojo installer.

```bash
conda activate "$PWD/outputs/model-runtime/env-model"
bash benchmarks/robodojo/setup/install.sh outputs/robodojo-release/runtime
```

The installer checks out RoboDojo, initializes its IsaacLab and cuRobo
submodules recursively, installs the XPolicyLab deployment code and downloads
the pinned `Assets/` collection. To reuse local assets, pass
`--assets /path/to/Assets` to setup. That directory must contain `Robots/`,
`Object/`, `Material/` and `Eval_Layout/`. To reuse a prepared Python 3.11
simulator environment, pass `--sim-python /path/to/RoboDojo/bin/python`.
[RoboDojo repository](https://github.com/robodojo-benchmark/RoboDojo) · [Pinned sources and assets](setup/versions.json)

## Run an evaluation

Use a local RoboDojo-compatible CogACT checkpoint and a new output directory
for each run. The checkpoint directory must contain `weights_ema.pt`,
`config.yaml`, `norm_config.json` and `action_feature.json`.

Start with one `stack_bowls` layout at evaluation seed 0.

```bash
checkpoint=/path/to/robodojo-checkpoint
bash benchmarks/run.sh robodojo smoke \
  --checkpoint "$checkpoint" --output outputs/robodojo-smoke
```

The full run evaluates all 54 configurations at layout seeds 0, 1 and 2
(6,300 episodes).

```bash
bash benchmarks/run.sh robodojo evaluate \
  --checkpoint "$checkpoint" --output outputs/robodojo-full
```

For a two-episode run, use `--tasks stack_bowls --seeds 0 --episodes 2`.
The episode cap applies separately to each selected task and layout seed.

## Evaluation protocol

- **Observations.** CogACT receives the task instruction and the current head
  and wrist camera views. It also uses the episode's first head-camera frame
  and the head-camera frame from 25 control steps (one second) earlier.
- **Actions.** CogACT uses EMA weights with guidance disabled (CFG 1.0). It
  predicts 30 absolute dual-arm end-effector targets and executes the first 20
  before replanning. `--exec-steps N` sets the execution length from 1 to 30.
  RoboDojo controls layout selection, episode limits and rewards. [CogACT protocol](protocol.py)
- **Layouts.** Each of the 12 generalization tasks has 25 standard and 25
  randomized layouts per seed. The other tasks use 50 layouts per seed.

## Results

Open `outputs/robodojo-full/summary.json` for the observed success rate
(fraction of episodes that succeeded) and observed score (mean episode credit
on a 0–100 scale). Full runs also report an overall score and success rate,
each giving the five dimensions equal weight. The output directory contains
per-task/seed logs under `logs/` and native episode records and videos under
`eval_result/RoboDojo/`.

```bash
python benchmarks/robodojo/summarize.py outputs/robodojo-full/manifest.json
```
