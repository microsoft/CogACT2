<h1 align="center">CogACT2:<br>Pretraining Simple Vision-Language-Action Models<br>for Strong and Generalizable Robotic Manipulation</h1>

<p align="center">
  <a href="https://arxiv.org/abs/2611.37948"><img src="https://img.shields.io/badge/arXiv-Paper-red?logo=arxiv&amp;logoColor=white" alt="arXiv"></a>
  <a href="https://microsoft.github.io/CogACT2"><img src="https://img.shields.io/badge/Project_Page-Website-green?logo=googlechrome&amp;logoColor=white" alt="Project Page"></a>
  <a href="https://huggingface.co/collections/microsoft/cogact2"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model-blue" alt="Hugging Face Model"></a>
  <a href="LICENCE.txt"><img src="https://img.shields.io/badge/License-MIT-orange" alt="License: MIT"></a>
</p>

<p align="center">
  <img src="media/teaser.png" alt="CogACT2 overview: training data, model architecture, and benchmark results." width="100%">
</p>

CogACT2 is a deliberately simple VLA model for generalist robot manipulation. Our model combines a vision-language model with an action transformer and contains only 2.4B total parameters. We curate heterogeneous robot demonstrations and unify their actions in camera space through robust calibration. To extend supervision, we introduce ImageAct, which uses scene geometry to convert still images into robot motion targets. Despite its simplicity and compact size, our model outperforms a broad range of state-of-the-art models on diverse simulation benchmarks and achieves strong performance across three real robots on bimanual manipulation and dexterous hand tasks. Comprehensive analysis demonstrates the effectiveness of ImageAct and identifies key training and inference choices that contribute to strong VLA performance. These results demonstrate that simple VLA architectures can achieve strong generalist manipulation capabilities through scalable supervision and effective pretraining.

---

## 🚩 News

- **[2026-11-26]** 🚀 We released the CogACT2 core codebase, fine-tuned models, and evaluation pipelines, along with the code for our instruction-following benchmark, [RoboTwin-Instr](benchmarks/robotwin_instr/).

### ⏳ Planned Releases

- [x] Core codebase, fine-tuned models, and evaluation pipelines.
- [ ] Pretrained model and fine-tuning code. [2026-12]
- [ ] ImageAct code and data.
- [ ] Robot camera calibration data and scripts.

## 📑 Contents

- [Installation](#installation)
- [Inference](#inference)
- [Benchmark Evaluation](#benchmark-evaluation)
- [Citation](#citation)
- [License](#license)

---

<a id="installation"></a>

## 1. Installation

On Linux with Conda and an NVIDIA GPU, install the model and its `cogact-infer` command.

```bash
git clone https://github.com/microsoft/cogact2.git
cd cogact2
conda create -n cogact2 python=3.10 -y
conda activate cogact2
python -m pip install -e .
```

<a id="acceleration"></a>

### Acceleration (optional)

#### FlashAttention

The server uses PyTorch SDPA by default. To use FlashAttention, install a version compatible with your GPU, PyTorch and CUDA environment and pass `--attn-backend fa4` or `--attn-backend fa2`.

#### Qwen3.5 kernels

Qwen3.5 can use `causal-conv1d` and `flash-linear-attention` for its fast path.

```bash
pip install flash-linear-attention==0.6.0
MAX_JOBS=8 pip install causal-conv1d==1.7.0 --no-build-isolation
```

#### DuoRT CUDA-Graph backend

To execute the Qwen3.5 / Qwen3-VL encoder in micro-sliced CUDA Graphs and capture the multi-step Flow-Matching DiT head (with hoisted condition projections and HWT RoPE) into a static CUDA Graph, install [DuoRT](https://github.com/duort-project/duort) against your PyTorch build and pass `--backend duort` to `cogact-infer`:

```bash
pip install --no-deps --no-binary duort --no-build-isolation git+https://github.com/duort-project/duort.git
CUDA_VISIBLE_DEVICES=0 cogact-infer \
  --checkpoint microsoft/CogACT2-LIBERO --arms right \
  --image-types IMAGE_HISTORY_HEAD IMAGE_HISTORY_RIGHT IMAGE_HEAD IMAGE_RIGHT \
  --cfg-scale 1.5 --cfg-baseline visual_only --backend duort
```

---

<a id="inference"></a>

## 2. Inference

`cogact-infer` serves a local checkpoint or a Hugging Face model over HTTP. It takes a task instruction, camera images and robot state and returns a sequence of actions. To try it on one GPU, start the server with the released LIBERO checkpoint.

```bash
CUDA_VISIBLE_DEVICES=0 cogact-infer \
  --checkpoint microsoft/CogACT2-LIBERO --arms right \
  --image-types IMAGE_HISTORY_HEAD IMAGE_HISTORY_RIGHT IMAGE_HEAD IMAGE_RIGHT \
  --cfg-scale 1.5 --cfg-baseline visual_only
```

In a second terminal at the repository root, send the recorded observation. The response contains 16 right-arm targets.

```bash
gzip -dc benchmarks/libero/sample_observation.json.gz | \
  curl -fsS http://127.0.0.1:5600/infer -H 'Content-Type: application/json' --data-binary @-
```

For your own robot, match the arms and camera order to your checkpoint. The server selects the sole robot configuration automatically. If the checkpoint contains several, select one with `--dataset-class NAME`. For checkpoint files, request fields and action shapes, see the [Inference API reference](doc/inference.md).

---

<a id="benchmark-evaluation"></a>

## 3. Benchmark Evaluation

Pass a Hugging Face model ID, its model page URL, or a local checkpoint directory
to `benchmarks/run.sh` with `--checkpoint`.

| Hugging Face checkpoint | Benchmarks |
| --- | --- |
| [microsoft/CogACT2-LIBERO](https://huggingface.co/microsoft/CogACT2-LIBERO) | LIBERO, LIBERO-Pro, LIBERO-plus |
| [microsoft/CogACT2-RoboTwin-CleanRandom](https://huggingface.co/microsoft/CogACT2-RoboTwin-CleanRandom) | RoboTwin, RoboTwin-Instr |
| [microsoft/CogACT2-RoboTwin-Clean](https://huggingface.co/microsoft/CogACT2-RoboTwin-Clean) | RoboTwin |
| [microsoft/CogACT2-RoboDojo](https://huggingface.co/microsoft/CogACT2-RoboDojo) | RoboDojo |

For environment setup, evaluation commands, and scoring, see the [benchmark evaluation guide](benchmarks/README.md).

---

<a id="citation"></a>

## Citation

```bibtex
@article{liang2026cogact2,
  title={CogACT2: Pretraining Simple Vision-Language-Action Models for Strong and Generalizable Robotic Manipulation},
  author={Yaobo Liang and Lin Luo and Chengtang Yao and Zhenhua Liu and Xi Chen and Sicheng Xu and Xingyuming Liu and Qingwen Yang and Huizhi Liang and Lingyu Kong and Zili Lin and Huanshuo Dong and Zhiyan Zhang and Qixiu Li and ZhiYuan Feng and Yuchen Lin and Yizhong Zhang and Hao Chen and Lijun Sun and Chenren Xu and Ziqing GU and Xin Jin and Baining Guo and Jiaolong Yang},
  journal={arXiv preprint arXiv:2611.37948},
  year={2026},
  url={https://arxiv.org/abs/2611.37948}
}
```

---

<a id="license"></a>

## License

This project is licensed under the MIT License; see `LICENCE.txt`. Third-party components retain their respective licenses; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
