# ManifoldVLA Transparency Note

## Document status

- Status: Draft for compliance and responsible-AI review
- Project version: 0.1.0
- Last updated: 2026-09-23
- Publisher: Microsoft Research

This document describes the intended use, capabilities, limitations, risks, and
mitigations for the planned ManifoldVLA research release. Evaluation results,
final training-compute estimates, model-weight links, and paper citations will
be added before public release.

## 1. Overview

ManifoldVLA is a research vision-language-action framework for robotic
manipulation. It is designed to receive images from robot cameras together with
a natural-language task instruction and, when configured to do so, robot state
and camera-calibration data. It predicts a sequence of low-level robot actions
for a configured embodiment.

The planned release includes:

- source code and documentation in the Microsoft GitHub organization;
- Microsoft-trained ManifoldVLA model weights on an official Hugging Face
  repository;
- a research paper and static project website.

The release does not include training datasets, the unmodified Qwen base-model
files, a Microsoft-hosted inference service, a remote robot-control service, or
a production deployment.

## 2. Model and system details

The planned ManifoldVLA weights use `Qwen/Qwen3-VL-2B-Instruct` as the base
vision-language model and extend it with an action-prediction head based on flow
matching. The source implementation also supports parts of the Qwen3.5 model
family, but Qwen3.5 is not the base model for the planned released weights.

Typical inputs are:

- one or more RGB robot-camera images;
- a natural-language manipulation instruction;
- optional robot-state features;
- optional per-camera type, intrinsic, and extrinsic calibration metadata.

Typical outputs are:

- a fixed-length sequence of continuous robot-action values whose dimensions
  depend on the selected dataset and embodiment configuration.

The output is not a safety decision or an executable guarantee. Downstream code
and robot controllers determine how predicted values are interpreted and
applied.

## 3. Intended uses

ManifoldVLA is intended for:

- research on vision-language-action learning and cross-embodiment
  generalization;
- reproducibility of the accompanying research;
- controlled simulation and laboratory experiments;
- evaluation on documented robotics benchmarks;
- development of research methods that are independently reviewed and tested
  before use on physical hardware.

Expected users are robotics and machine-learning researchers, engineers, and
students with the expertise and facilities needed to evaluate experimental
robot-control software safely.

## 4. Uses outside the intended scope

ManifoldVLA is not designed or validated for:

- production or safety-certified robot-control systems;
- unsupervised operation of physical robots;
- safety-critical, medical, military, law-enforcement, or other high-risk uses;
- operation around people without appropriate physical separation and safety
  controls;
- decisions about people, identity recognition, biometric inference, or
  profiling;
- use as a hosted Microsoft service, general-purpose API, or remote-control
  service;
- tasks intended to injure people, damage property, bypass safeguards, or
  violate applicable laws and third-party terms.

The public availability of the artifacts should not be interpreted as approval
for any particular downstream deployment.

## 5. Training data and data governance

The framework is compatible with LIBERO, legacy RoboTwin, and unified
processed-v2 robot data formats. The exact datasets and mixtures used for a
released checkpoint will be documented with that checkpoint and the
accompanying paper.

Training datasets are not redistributed as part of this release. Dataset names
in the repository identify compatible formats and research configurations only.
Users must obtain datasets from authorized sources and follow the applicable
licenses, terms, privacy requirements, and institutional review processes.

Potential data limitations include:

- incomplete coverage of robot embodiments, tasks, objects, environments,
  camera viewpoints, lighting conditions, and failure modes;
- differences between simulation and physical environments;
- operator and task-selection biases in collected demonstrations;
- language and cultural conventions represented unevenly in task
  instructions;
- visual scenes that may contain people or personal environments even though
  the model is not intended to identify people or infer personal attributes.

These limitations can produce uneven performance and should be considered when
selecting evaluation scenarios or collecting additional data.

## 6. Training process and compute

The repository provides configurable fine-tuning code, normalization utilities,
checkpoint handling, and distributed training support. Training behavior
depends on the selected configuration, dataset mixture, hardware, and base
model.

The final training-compute estimate for the released weights is still being
calculated using the applicable Microsoft responsible-AI guidance. The final
FLOPs value and the released checkpoint configuration will be added here before
public release.

Weights & Biases is optional and disabled in the baseline configuration. If a
user explicitly enables it, credential-like values and absolute local
filesystem paths are redacted before hyperparameters are sent to that
third-party service. Local JSONL metrics are used by default.

## 7. Evaluation

The released model should be evaluated only against the embodiments,
configurations, datasets, and metrics documented with the checkpoint and paper.
Final benchmark tables and links will be added before public release.

Evaluation should include:

- task-success and action-quality metrics for each documented benchmark;
- results separated by robot embodiment and task family where possible;
- representative failure cases and out-of-distribution conditions;
- simulation and physical-hardware results reported separately;
- checks for sensitivity to camera calibration, language phrasing, object
  appearance, environment layout, and initial robot state;
- repeated trials rather than relying on a single successful trajectory.

Benchmark results do not establish safe or reliable real-world operation.

## 8. Known limitations

Known limitations include:

- predictions can be incorrect, unstable, physically infeasible, or
  inconsistent with the user's intent;
- small errors can compound over a multi-step action sequence;
- performance can degrade under domain shift, unfamiliar objects, occlusion,
  changed lighting, camera-calibration errors, or unsupported embodiments;
- action conventions, normalization statistics, and output dimensions must
  match the checkpoint and robot integration exactly;
- the system does not provide collision avoidance, workspace enforcement,
  emergency stopping, force limits, or fail-safe behavior;
- the model inherits relevant limitations and potential biases from the Qwen
  base model and training datasets;
- support for a model family or dataset format in code does not demonstrate
  equivalent evaluation quality for every configuration;
- reproduction and adaptation can require substantial compute, compatible
  hardware or simulation, and robotics expertise;
- the framework has not been comprehensively evaluated across languages,
  cultures, accessibility contexts, or all real-world environments.

Users should expect failure and design experiments so that a model failure does
not create an unsafe outcome.

## 9. Risks and mitigations

### Physical safety

Incorrect actions may cause collision, injury, equipment damage, or property
damage. Before connecting the model to physical hardware, users should:

- test in simulation or a controlled non-hazardous environment;
- use qualified supervision and prevent unauthorized access;
- enforce workspace, speed, force, joint, and collision limits outside the
  model;
- provide physical barriers and a tested emergency-stop mechanism;
- validate the exact checkpoint, normalization statistics, action layout,
  camera calibration, and robot configuration;
- begin with low-speed, low-force trials away from people and fragile objects.

### Overreliance and inappropriate deployment

Documentation states that the release is experimental and not validated for
production, high-risk, safety-critical, or unsupervised deployment. Downstream
users remain responsible for independent risk assessment, testing, and
compliance.

### Misuse

The artifacts could be modified or integrated into systems outside the intended
scope. The release documentation defines intended uses and boundaries, but
Microsoft does not operate downstream deployments and cannot enforce their
configuration.

### Security and supply chain

Users should obtain artifacts from official Microsoft release locations, verify
versions and checksums when provided, review dependencies, and avoid loading
untrusted model files. The Microsoft repository uses Dependabot, CodeQL, secret
scanning, and push protection. Security vulnerabilities should be reported
through the Microsoft Security Response Center rather than public issues.

### Logging and privacy

The inference server does not write request logs by default. If structural
logging is explicitly enabled, it records field types, array shapes, and image
dimensions without retaining images, natural-language instructions, robot-state
values, or predicted action values.

## 10. Privacy

The source repository and planned static project website do not provide user
accounts, forms, uploads, analytics, advertising, or Microsoft telemetry. The
planned release does not include a Microsoft-hosted inference endpoint and is
not intended to collect personal data.

Users who deploy or modify the software are responsible for the privacy and
data-protection obligations of their own systems, including camera feeds,
natural-language instructions, robot-state data, logs, and third-party
services.

## 11. Licensing and third-party components

Microsoft-authored source code is planned for release under the MIT License.
Portions derived from CogACT remain subject to the Apache License 2.0. Retained
third-party notices and applicable license information are described in
`NOTICE` and `THIRD_PARTY_NOTICES.md`.

Qwen base-model files are downloaded separately and are not redistributed in
the source repository. They remain subject to the license, model card,
acceptable-use terms, and limitations for the exact model selected. Python
dependencies and datasets likewise remain subject to their own terms.

## 12. Security and issue reporting

Do not report security vulnerabilities in public GitHub issues. Follow
`SECURITY.md` and report vulnerabilities to the Microsoft Security Response
Center:

https://msrc.microsoft.com/create-report

For non-security bugs, documentation problems, and research feedback, use the
repository's issue tracker after it becomes publicly available.

## 13. Versioning and updates

This transparency note applies to the planned initial ManifoldVLA release.
Model-weight repositories should identify the exact checkpoint, base model,
configuration, evaluation scope, license information, and version. This
document will be updated when evaluation results, compute estimates, model
links, or material limitations change.
