# Third-Party Notices

ManifoldVLA depends on and interoperates with third-party software and models.
Those components remain subject to their own licenses and terms.

## CogACT

Portions of this repository are derived from the CogACT research codebase:

https://github.com/Eureka6174/CogACT

The upstream codebase is distributed under the Apache License 2.0. Existing
copyright and attribution notices are retained in derived source files.

## Meta Platforms code

`cogact/models/policy_head/diffusion/models.py` contains code carrying a
copyright notice for Meta Platforms, Inc. and affiliates. The notice and source
references in that file are retained. The file was obtained through the
Apache-2.0-licensed CogACT codebase above.

## Qwen base models

The implementation supports Qwen3-VL and Qwen3.5 model families. Model files are
downloaded separately and are not redistributed in this source repository.
Users are responsible for reviewing and complying with the license, model card,
acceptable-use terms, and limitations for the exact model they select.

Default model identifier:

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
