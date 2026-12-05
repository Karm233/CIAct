# Act like Humans: Building Proactive Response Ability of Video Multimodal Large Language Models via Training-free Information Estimation


<p align="center">
  <a href="#introduction">💡 Introduction</a> &nbsp; | &nbsp;
  <a href="#installation">🛠️ Installation</a> &nbsp; | &nbsp;
  <a href="#evaluation-on-ovo-bench">🚀 Evaluation</a>
</p>

## 💡 Introduction

Video multimodal large language models (Video-MLLMs) typically wait until an entire video is available before answering. In online video interaction, however, a model should recognize when enough relevant evidence has arrived and respond at the right time.

We present **CIAct** (**C**umulative **I**nformation based **Act**ive response), a training-free, plug-and-play approach that equips existing Video-MLLMs with proactive response ability. CIAct uses a lightweight vision-language model to estimate the relevance between a question and incoming video frames, accumulates this evidence over time, and triggers the Video-MLLM when the accumulated information is sufficient. A relevance-driven memory replay scheme further helps recover useful evidence from video history and handle different interaction settings.

CIAct requires no additional supervised fine-tuning and avoids repeatedly running the Video-MLLM over the growing video stream. Experiments in our paper show that it improves proactive video understanding while reducing video observation time for existing offline models.

> **Results at a glance** &nbsp; OVO-Bench: **+4.04%** &nbsp; · &nbsp; LVBench: **+1.3% accuracy** with **27% less video observation** for LLaVA-OneVision.

## 🧠 Method Overview

CIAct accumulates question-relevant information from incoming frames and triggers the answer model when the evidence reaches a threshold. Memory replay then selects useful observed frames for response generation.

![Overview of CIAct's cumulative information estimation and memory replay](figs/ciact_overview.png)

*Overview of CIAct: cumulative information estimation and memory replay.*

### ✨ Highlights

- **Training-free and plug-and-play:** add proactive response to existing Video-MLLMs without task-specific fine-tuning.
- **Efficient evidence estimation:** use SigLIP2 to estimate question-frame relevance and a decayed CUSUM process to track accumulated evidence.
- **Flexible memory replay:** support backward tracing, real-time perception, and forward active response.
- **Compatible answer backbones:** the evaluation code supports LLaVA-OneVision, Qwen2.5-VL, and Qwen3-VL backbones.

## 🛠️ Installation

The environment below was verified with Python 3.12.13 and a CUDA 12.8 PyTorch build.

```bash
conda create -n CIAct python=3.12 -y
conda activate CIAct
pip install -r requirements.txt
pip install flash-attn==2.8.3 --no-build-isolation
```

## 🚀 Evaluation on OVO-Bench

The provided launcher evaluates the OVO-Bench backward/realtime and forward task suites. Before running it, edit the GPU IDs, task list, model paths, and dataset paths at the top of `scripts/run_eval_ovobench.sh`:

```bash
GPU_IDS=(0 1 2 3 4 5 6 7)
TASKS=(EPM ASI HLD OCR ACR ATR STU FPD OJR CRR SSR REC)
MODEL_PATH="/path/to/Qwen3-VL-8B-Instruct"
SIGLIP_PATH="/path/to/siglip2-so400m-patch16-384"
ANNO_PATH="/path/to/OVOBench/ovo_bench_new.json"
VIDEO_DIR="/path/to/OVOBench/data/src_videos"
```

Run the evaluation with:

```bash
bash scripts/run_eval_ovobench.sh
```

Workers are launched across the selected GPUs. Results are saved under `results/ovobench-qwen3vl/`; completed shards can be resumed automatically.

## 📚 Citation

If you find our paper and code helpful, we kindly invite you to give it a star and consider citing our work.

```bibtex
@misc{lai2026actlikehumansbuilding,
      title={Act like Humans: Building Proactive Response Ability of Video Multimodal Large Language Models via Training-free Information Estimation}, 
      author={Bokai Lai and Yuqi Liu and Jiahao Zeng and Qiong Wu and Jun Peng and Chao Chang and Yiyi Zhou},
      year={2026},
      eprint={2612.05289},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2612.05289}, 
}
```
