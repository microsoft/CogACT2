# Evaluate CogACT on RoboTwin-Instr

RoboTwin-Instr tests instruction following on six manipulation tasks. By default,
`evaluate` uses the bundled `100-blocks` seed manifests and runs **100 blocks per task**,
for **600 blocks and 2,300 episodes** in total. Each block contains
one episode per instruction mode under matched scene conditions, so its size
depends on the task. [Default suite manifest](task_suite/seed-manifests/100-blocks/suite.yml)

## Setup

Run the commands from the repository root on Linux with Conda, Git, curl, a
CUDA toolkit and compiler, and an NVIDIA GPU with Vulkan support. First install
the [shared CogACT inference environment](../README.md#install-the-shared-model-environment).

```bash
conda activate "$PWD/outputs/model-runtime/env-model"
bash benchmarks/robotwin_instr/setup/install.sh
```

The six tasks, their instructions and their fixed seed manifests are bundled
with this release. Setup installs the task files into the pinned RoboTwin
simulator, fetches cuRobo and downloads the simulator assets. You can run setup
directly from a regular clone or release archive.
[Task suite](task_suite/) · [Simulator revisions](setup/versions.json)

Setup uses `sudo apt-get` for system packages and creates or reuses the Conda
environment named `RoboTwin`. The default runtime at
`outputs/robotwin-instr-release/runtime/` links to that environment. A custom
runtime directory also uses the same named environment.

After updating the release, run
`bash benchmarks/robotwin_instr/setup/install.sh --sources-only`
to refresh the tasks and reuse your installed simulator and assets.
To check a prepared simulator environment, pass `--sim-python /path/to/python` to setup.
To reuse downloaded assets, pass `--assets-cache DIR` with a dedicated copy of
`background_texture/`, `embodiments/` and `objects/` under `DIR`. Setup links
these directories into the simulator and updates the embodiment configs in the cache.

## Run an evaluation

Use a new output directory for the full default suite. [RoboTwin checkpoint on Hugging Face](https://huggingface.co/microsoft/CogACT2-RoboTwin-CleanRandom)

```bash
checkpoint=microsoft/CogACT2-RoboTwin-CleanRandom
bash benchmarks/run.sh robotwin-instr evaluate \
  --checkpoint "$checkpoint" --output outputs/robotwin-instr-full
```

By default, `smoke` uses the same manifests and runs only the first
`press_lift_stapler` block. One episode asks the robot to press the stapler
and the other asks it to lift it.

```bash
bash benchmarks/run.sh robotwin-instr smoke \
  --model-runtime outputs/model-runtime --checkpoint microsoft/CogACT2-RoboTwin-CleanRandom \
  --output outputs/robotwin-instr-smoke
```

For a lower-cost evaluation, pass `--suite 20-blocks` to run the first 20 blocks
per task (460 episodes total). [20-block seed list](task_suite/seed-manifests/20-blocks/suite.yml)

For the first two blocks of `arm_select`, append `--tasks arm_select --blocks 2`
to `evaluate`. For individual blocks, use zero-based keys such as
`--block-keys stack_sequence:0 attribute_select:3`. Each simulator worker runs
a complete block in manifest order.

## Evaluation protocol

- **Initialization.** For each fixed episode, the expert runs once to produce
  task metadata and the unseen instruction. CogACT then starts from the same
  seed. Under `initialize_only`, a normally completed expert run admits the
  episode even if its plan failed. The seeds passed expert checks when the
  manifests were built. Policy outcomes use the benchmark's
  native success check. [CogACT protocol](protocol.py)
- **Actions.** CogACT uses the three current camera views and a head-camera
  frame from 30 actions earlier. With EMA weights and visual-only guidance at
  scale 1.5, it predicts 30 absolute dual-arm end-effector targets and executes
  the first 20 before replanning. Each target counts as one step toward the
  episode limit below.

| Task | Episodes per block | Episodes (100 blocks) | Episodes (20 blocks) | Action limit per episode |
|---|---:|---:|---:|---:|
| `press_lift_stapler` | 2 | 200 | 40 | 250 |
| `pick_diverse_object` | 2 | 200 | 40 | 400 |
| `attribute_select` | 8 | 800 | 160 | 400 |
| `arm_select` | 2 | 200 | 40 | 400 |
| `stack_sequence` | 6 | 600 | 120 | 1,200 |
| `place_relative` | 3 | 300 | 60 | 400 |

## Results

Open `outputs/robotwin-instr-full/summary.json` for success rates by instruction
mode and task, and the number of blocks where every episode succeeded. The
full-suite `overall_success_rate` weights modes equally within each task and
then averages the six task rates. Subsets report `selected_task_mean` and leave
`overall_success_rate` null. `pooled_episode_success_rate` gives every episode
equal weight.

```bash
python benchmarks/robotwin_instr/summarize.py outputs/robotwin-instr-full/manifest.json
```
