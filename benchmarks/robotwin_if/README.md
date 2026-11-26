# Evaluate CogACT on RoboTwin-Instr

RoboTwin-Instr tests instruction following on six manipulation tasks. Each task
groups episodes into blocks so the policy faces several instructions under
matched scene conditions. The full benchmark has 120 blocks and 460 episodes.

## Setup

Run the commands from the repository root on Linux with Conda, Git, curl, a
CUDA toolkit and compiler, and an NVIDIA GPU with Vulkan support. First install
the [shared CogACT inference environment](../README.md#install-the-shared-model-environment).

```bash
conda activate "$PWD/outputs/model-runtime/env-model"
bash benchmarks/robotwin_if/setup/install.sh
```

The six tasks, their instructions and their fixed seed manifests are bundled
with this release. Setup installs the task files into the pinned RoboTwin
simulator, fetches cuRobo and downloads the simulator assets. You can run setup
directly from a regular clone or release archive.
[Task suite](task_suite/) · [RoboTwin-Instr source](https://github.com/v-xchen-v/robotwin-if/tree/777eff4a8839a50c8345326f3b58a1a3cc7505c2) · [Simulator revisions](setup/versions.json)

Setup uses `sudo apt-get` for system packages and creates or reuses the Conda
environment named `RoboTwin`. The default runtime at
`outputs/robotwin-if-release/runtime/` links to that environment. A custom
runtime directory also uses the same named environment.

After updating the release, run
`bash benchmarks/robotwin_if/setup/install.sh --sources-only`
to refresh the tasks and reuse your installed simulator and assets.
To check a prepared simulator environment, pass `--sim-python /path/to/python` to setup.
To reuse downloaded assets during installation, pass `--assets-cache DIR` with
a dedicated copy of the assets. Setup updates embodiment paths there.

## Run an evaluation

Select RoboTwin-Instr with `robotwin_if` in the launcher. Use a RoboTwin-compatible
CogACT checkpoint and a new output directory for each run. The smoke test runs
two episodes in the first Stapler block.
One instruction asks the robot to press the stapler and the other to lift it.

```bash
checkpoint=/path/to/robotwin-checkpoint
bash benchmarks/run.sh robotwin_if smoke \
  --checkpoint "$checkpoint" --output outputs/robotwin-instr-smoke
```

Run all 20 blocks of each task with the same checkpoint.

```bash
bash benchmarks/run.sh robotwin_if evaluate \
  --checkpoint "$checkpoint" --output outputs/robotwin-instr-full
```

For the first two blocks of `arm_select`, append `--tasks arm_select --blocks 2`
to `evaluate`. For individual blocks, use zero-based keys such as
`--block-keys stack_sequence:0 attribute_select:3`. Each simulator worker runs
a complete block in manifest order.

## Evaluation protocol

- **Initialization.** For each fixed episode, the expert runs once to produce
  task metadata and the unseen instruction. CogACT then starts from the same
  seed. Under `initialize_only`, a normally completed expert run admits the
  episode even if its plan failed. The upstream RoboTwin-Instr evaluator requires a
  successful expert run at evaluation time. Policy outcomes use the benchmark's
  native success check. [CogACT protocol](protocol.py)
- **Actions.** CogACT uses the three current camera views and a head-camera
  frame from 30 actions earlier. With EMA weights and visual-only guidance at
  scale 1.5, it predicts 30 absolute dual-arm end-effector targets and executes
  the first 20 before replanning. Each target counts as one step toward the
  episode limit below.

| Task | Episodes | Action limit |
|---|---:|---:|
| `press_lift_stapler` | 40 | 250 |
| `pick_diverse_object` | 40 | 400 |
| `attribute_select` | 160 | 400 |
| `arm_select` | 40 | 400 |
| `stack_sequence` | 120 | 1,200 |
| `place_relative` | 60 | 400 |

## Results

Open `outputs/robotwin-instr-full/summary.json` for success rates by instruction
mode and task, and the number of blocks where every episode succeeded. The
full-suite `overall_success_rate` weights modes equally within each task and
then averages the six task rates. Subsets report `selected_task_mean` and leave
`overall_success_rate` null. `pooled_episode_success_rate` gives every episode
equal weight.

```bash
python benchmarks/robotwin_if/summarize.py outputs/robotwin-instr-full/manifest.json
```
