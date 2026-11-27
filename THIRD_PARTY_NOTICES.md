# Third-Party Notices

Microsoft-authored portions of CogACT2 are licensed under the MIT License in
`LICENCE.txt`. Bundled components, separately installed dependencies, and base
models retain their respective licenses. Copyright and license notices in
individual source files also apply.

## PyTorch3D rotation conversions

`benchmarks/inference/cogact/datasets/utils/rotation_conversions.py` includes code from PyTorch3D
V0.7.8, copyright Meta Platforms, Inc. and affiliates, under BSD-3-Clause:

https://github.com/facebookresearch/pytorch3d/blob/75ebeeaea0908c5527e7b1e305fbc7681382db47/pytorch3d/transforms/rotation_conversions.py

The complete license text follows.

```text
BSD License

For PyTorch3D software

Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.

Redistribution and use in source and binary forms, with or without modification,
are permitted provided that the following conditions are met:

 * Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

 * Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

 * Neither the name Meta nor the names of its contributors may be used to
   endorse or promote products derived from this software without specific
   prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR
ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
(INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON
ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## Base models

The default training configuration selects
`Alibaba-DAMO-Academy/RynnBrain1.1-2B` through `Qwen35VLEncoder`. Each checkpoint
records its own base-model identifier or path in `config.yaml`.

Base-model files are obtained separately and retain the license and terms of
the selected model. The CogACT2 source-code license does not replace those
terms.
