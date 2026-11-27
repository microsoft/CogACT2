# CogACT2 Transparency Note

Publisher: Microsoft Research

This note describes CogACT2's intended uses, model inputs and outputs,
limitations, and logging behavior. Release availability is listed in the
[README](README.md).

## Model and release information

CogACT2 combines a vision-language model with an action transformer for
generalist robot manipulation. The model described in the README has 2.4B
parameters and predicts chunks of robot actions from camera observations,
natural-language instructions, and robot state.

Official project locations:

- Code: https://github.com/microsoft/cogact2
- Models: https://huggingface.co/microsoft/CogACT2
- Project page: https://microsoft.github.io/cogact2

The default model configuration selects
`Alibaba-DAMO-Academy/RynnBrain1.1-2B` through `Qwen35VLEncoder`. Each
checkpoint's `config.yaml` determines its actual base model, action
representation, image history, and other model settings.

The inference API accepts camera images, a task instruction, robot state, and
camera calibration. Required fields and history depend on the checkpoint. Its
outputs are continuous action sequences whose length and enabled robot
features also depend on the checkpoint. For request fields, coordinate
conventions and normalization files, see the [inference API reference](doc/inference.md).

The release provides research artifacts for users to run in their own
environments. It does not include a Microsoft-hosted inference or robot-control
service. Training datasets and base-model files are obtained separately.

## Intended uses

CogACT2 is intended for research on robot manipulation, generalist action
learning, pretraining, fine-tuning, and evaluation in simulation and controlled
laboratory environments. Expected users are researchers and engineers with
the robotics expertise and facilities needed to evaluate learned policies.

The model is not validated as a production or safety-certified robot-control
system. It does not provide collision avoidance, workspace enforcement,
emergency stopping, or force limits. Downstream controllers determine how
predicted actions are applied and must enforce the appropriate physical
constraints.

Before using a policy on physical hardware, validate the checkpoint, action
layout, normalization statistics, camera calibration, and robot integration.
Use qualified supervision, physical safeguards, and a tested emergency stop;
begin with controlled, low-speed trials. Benchmark success does not establish
safe operation in a different environment.

## Data, training, and evaluation

CogACT2 uses heterogeneous robot demonstrations and unifies actions in camera
space. ImageAct constructs motion supervision from still images using scene
geometry. The dataset adapters support LIBERO, RoboTwin unified data, unified
processed robot datasets, VITRA video data, and ImageAct. Code support for a
dataset format does not establish which datasets were used by a particular
checkpoint; use its accompanying configuration and documentation.

Training data is not redistributed in this repository. Users must obtain data
from authorized sources and follow its applicable licenses and terms. Dataset
coverage can vary across embodiments, tasks, environments, camera viewpoints,
objects, and languages. Collected visual data may include people or personal
environments even though the model is intended to predict robot actions.

Training behavior depends on the selected recipe, data mixture, base model,
and hardware. The training recipes use local JSONL metrics by default. Training
logs and configuration handling are described below.

Evaluation code covers LIBERO, LIBERO-plus, LIBERO-Pro, RoboDojo, RoboTwin, and
RoboTwin-Instr. The [benchmark guide](benchmarks/README.md) describes setup,
commands, and scoring. Assess results for the documented checkpoint and task
settings, report simulation and physical-robot results separately, and include
repeated trials and representative failures.

## Known limitations

- Predictions may be incorrect, physically infeasible, or inconsistent with
  the instruction. Small errors can compound over multiple action chunks.
- Performance can degrade with unfamiliar objects, occlusion, changed
  lighting, inaccurate camera calibration, or unsupported robot embodiments.
- State and action conventions must match the checkpoint and controller.
  Incorrect units, coordinate frames, or normalization can produce invalid
  actions.
- The model inherits limitations and potential biases from its base model
  and training data. Support for a model or dataset in code does not imply
  equivalent evaluation across all configurations or languages.
- Reproduction and adaptation require compatible hardware, data, and robotics
  expertise. Results on documented benchmarks do not guarantee performance
  under other conditions.

## Logging and privacy

### Training logs

The default pretraining and fine-tuning recipes set `trainer.logger` to
`[jsonl]`. Local JSONL files contain training metrics and the resolved
configuration.

When `wandb` is added to `trainer.logger`, the W&B tracker passes the full
resolved configuration and training metrics to Weights & Biases. The code does
not redact credentials or local filesystem paths from that configuration.
Review configuration values and the W&B run settings before enabling this
tracker, and keep credentials out of training configuration files.

### Inference logs

The inference server prints model and runtime settings at startup. The
benchmark launcher saves the server output alongside the evaluation results
in `<output>.server.log`. Models that use the first frame of an episode keep
that observation in memory for the session. Clients release it with `POST /reset`.

Users operating the software control their camera feeds, uploaded
observations, logs, and any external logging services. They are responsible
for appropriate access controls, retention, and privacy obligations in their
deployments.

## Licensing and issue reporting

Microsoft-authored source code is provided under the MIT License in
`LICENCE.txt`. Third-party components retain their respective licenses; see
`THIRD_PARTY_NOTICES.md` and `NOTICE`. Separately obtained base
models, dependencies, and datasets remain subject to their own licenses and
terms.

For security vulnerabilities, follow [SECURITY.md](SECURITY.md) and report to
the Microsoft Security Response Center:

https://msrc.microsoft.com/create-report

For non-security bugs, documentation problems, and research feedback, use:

https://github.com/microsoft/cogact2/issues
