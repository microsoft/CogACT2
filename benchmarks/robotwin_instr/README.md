# RoboTwin-Instr

RoboTwin-Instr evaluates instruction following on six manipulation tasks. Each
block uses a matched scene and runs one episode per instruction mode. The full
suite has 100 blocks per task (600 blocks and 2,300 episodes). [Seed manifests](task_suite/seed-manifests/100-blocks/suite.yml)

## Setup

Activate the shared model environment and run the installer from the repository
root. It requires a CUDA toolkit, a C++ compiler and an NVIDIA GPU with Vulkan.
The installer uses `sudo apt-get` for system packages and creates or reuses the
Conda environment named `RoboTwin`, including for custom runtime directories.
[Model setup](../README.md#install-the-shared-model-environment) · [Task suite](task_suite/) · [Simulator revisions](setup/versions.json)

```bash
bash benchmarks/robotwin_instr/setup/install.sh
```

<details>
<summary>Reuse an existing installation</summary>

- `--sources-only` refreshes the bundled tasks in an installed simulator.
- `--sim-python /path/to/python` verifies and uses an existing simulator environment.
- `--assets-cache DIR` reuses `background_texture/`, `embodiments/` and
  `objects/`. Use a dedicated cache because setup updates its embodiment configs.

</details>

## Run

Run the first `press_lift_stapler` block (two episodes, one press and one lift).

```bash
bash benchmarks/run.sh robotwin-instr smoke \
  --checkpoint microsoft/CogACT2-RoboTwin-CleanRandom --output outputs/robotwin-instr-smoke
```

Run the full suite.

```bash
bash benchmarks/run.sh robotwin-instr evaluate \
  --checkpoint microsoft/CogACT2-RoboTwin-CleanRandom --output outputs/robotwin-instr-full
```

Append `--suite 20-blocks` for 460 episodes, or `--tasks arm_select --blocks 2`
for the first two blocks of one task. Select individual blocks by zero-based key,
e.g. `--block-keys stack_sequence:0 attribute_select:3`. [20-block manifest](task_suite/seed-manifests/20-blocks/suite.yml)

## Protocol and scoring

| Task | Episodes per block | Action limit per episode |
| --- | ---: | ---: |
| `press_lift_stapler` | 2 | 250 |
| `pick_diverse_object` | 2 | 400 |
| `attribute_select` | 8 | 400 |
| `arm_select` | 2 | 400 |
| `stack_sequence` | 6 | 1,200 |
| `place_relative` | 3 | 400 |

- **Initialization.** Seeds passed expert checks when the manifests were built.
  At evaluation time, the expert generates task metadata and the unseen
  instruction. Under `initialize_only`, CogACT2 receives the same seed after
  any normally completed expert run, including a failed plan. Each worker
  replays a complete block in manifest order.
- **Actions.** The policy uses RoboTwin's camera inputs and executes 20 of 30
  predicted dual-arm targets before replanning. Each target counts as one
  action. [RoboTwin protocol](../robotwin/README.md#protocol-and-scoring) · [Model settings](protocol.py)
- **Score.** `overall_success_rate` averages modes equally within each task,
  then weights all six tasks equally. Subsets report `selected_task_mean` and
  leave the overall rate null. `pooled_episode_success_rate` weights episodes
  equally. The summary also counts blocks in which every mode succeeded.
