# Third-Party Notices

Microsoft-authored portions of ManifoldVLA are licensed under the MIT License.
ManifoldVLA also depends on, derives from, or interoperates with the third-party
software and models identified below. Those components and derived portions
remain subject to their own licenses and terms.

## CogACT

Portions of this repository are derived from the CogACT research codebase:

https://github.com/Eureka6174/CogACT

The upstream codebase is distributed under the Apache License 2.0. Derived
portions remain subject to that license, and existing copyright and attribution
notices are retained in the relevant source files. The full Apache License 2.0
text is reproduced in `NOTICE`.

## Meta Platforms code

`cogact/models/policy_head/diffusion/models.py` contains code carrying a
copyright notice for Meta Platforms, Inc. and affiliates. The notice and source
references in that file are retained. The file was obtained through the
Apache-2.0-licensed CogACT codebase above.

## Qwen base models

The released configurations and planned ManifoldVLA checkpoints use
`Qwen/Qwen3-VL-2B-Instruct`, developed by the Qwen Team at Alibaba Cloud. The
model is licensed under the Apache License 2.0; its attribution and the full
license text are reproduced in `NOTICE`.

The encoder also contains experimental support for dense Qwen3.5 models, but
Qwen3.5 is not the base model for the planned released checkpoints. Users who
select another model must review and comply with the license, model card,
acceptable-use terms, and limitations for that exact model.

Base-model files are downloaded separately and are not redistributed in this
source repository.

Released default model identifier:

```text
Qwen/Qwen3-VL-2B-Instruct
```

## Datasets

Training datasets are not redistributed. Dataset names in code and
documentation identify compatible formats only. Users must obtain datasets from
their authorized sources and comply with the applicable licenses, terms, and
privacy requirements.

## Python dependencies

Python dependencies are declared in `pyproject.toml` and installed separately.
They are not vendored into this repository. Each dependency is governed by its
own license. The `utils3d` dependency is pinned to a specific Git commit for
reproducibility.
