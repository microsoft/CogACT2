# RoboDojo

RoboDojo evaluates the dual-arm ARX X5 in Isaac Sim on generalization, precision,
long-horizon manipulation, memory and open tasks. A full run covers 54 task
configurations and 6,300 episodes at layout seeds 0, 1 and 2.
[RoboDojo](https://github.com/robodojo-benchmark/RoboDojo)

## Setup

Activate the shared model environment on an Isaac Sim 5.1 workstation with
Vulkan tools (`vulkaninfo`), a C++ toolchain, CMake and FFmpeg. From the
repository root, install the simulator and assets. Allow about 41.3 GB for
assets and 12.2 GB for the checkpoint, plus space for environments, the
backbone, caches and videos. [Model setup](../README.md#install-the-shared-model-environment) · [Isaac Sim requirements](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/requirements.html) · [Pinned sources and assets](setup/versions.json)

```bash
bash benchmarks/robodojo/setup/install.sh outputs/robodojo-release/runtime
```

For unattended runs, export `OMNI_KIT_ACCEPT_EULA=YES` after accepting the Isaac Sim EULA.

## Run

Run one `stack_bowls` episode on layout 0 at seed 0.

```bash
bash benchmarks/run.sh robodojo smoke \
  --checkpoint microsoft/CogACT2-RoboDojo --output outputs/robodojo-smoke
```

Run all configurations.

```bash
bash benchmarks/run.sh robodojo evaluate \
  --checkpoint microsoft/CogACT2-RoboDojo --output outputs/robodojo-full
```

For two episodes on one task, append `--tasks stack_bowls --seeds 0 --episodes 2`.
The cap applies per task and seed.

## Protocol and scoring

- **Layouts.** At each seed, the 12 generalization tasks each use 25 standard
  and 25 randomized layouts. Each remaining task uses 50 layouts.
- **Actions.** At 25 Hz, the policy uses the current head and wrist views, the
  first head-camera frame and the head-camera frame from one second earlier.
  The model resizes all five images to a short edge of 288 pixels and uses
  standard weights (`weights.pt`) with guidance disabled (CFG 1.0). The policy
  executes 20 of 30 predicted dual-arm targets before replanning.
  Set `--exec-steps N` to choose 1–30 targets. [Model settings](protocol.py)
- **Score.** `observed_success_rate` is the fraction of episodes that succeeded.
  `observed_score` averages per-episode credit on a 0–100 scale. Full-suite
  scores give each of the five dimensions equal weight. Native episode records
  and videos are under `eval_result/RoboDojo/`, with per-task and per-seed
  simulator logs under `logs/`.
