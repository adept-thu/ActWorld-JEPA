<div align="center">

# ActWorld-JEPA
### Action-Conditioned JEPA World Models Meet Latent Planning<br>for End-to-End Autonomous Driving

**[Ziying Song](https://openreview.net/profile?id=~Ziying_Song1)<sup>1,†</sup> · [Shengkai Zhang](https://openreview.net/profile?id=~Shengkai_Zhang4)<sup>2,†</sup> · [Caiyan Jia](https://openreview.net/profile?id=~Caiyan_Jia1)<sup>2</sup> · [Lei Yang](https://openreview.net/profile?id=~Lei_Yang10)<sup>1</sup> · [Lin Liu](https://openreview.net/profile?id=~Lin_Liu12)<sup>3</sup><br>[Yuchen Liu](https://openreview.net/profile?id=~Yuchen_Liu47)<sup>4</sup> · [Ziyang Liu](https://openreview.net/profile?id=~Ziyang_Liu3)<sup>5</sup> · [Zirui Li](https://openreview.net/profile?id=~Zirui_Li9)<sup>1</sup> · [Gang Wang](https://openreview.net/profile?id=~Gang_Wang56)<sup>6</sup> · [Peiliang Wu](https://openreview.net/profile?id=~Peiliang_Wu2)<sup>7</sup><br>[Li Wang](https://openreview.net/profile?id=~Li_Wang15)<sup>8</sup> · [Yadan Luo](https://openreview.net/profile?id=~Yadan_Luo1)<sup>9</sup> · [Chen Lv](https://openreview.net/profile?id=~Chen_Lv1)<sup>1,*</sup>**

<sup>1</sup>Nanyang Technological University · <sup>2</sup>Beijing Jiaotong University<br>
<sup>3</sup>Dalian University of Technology · <sup>4</sup>North University of China<br>
<sup>5</sup>Tsinghua University · <sup>6</sup>NingboTech University<br>
<sup>7</sup>Yan Shan University · <sup>8</sup>Beijing Institute of Technology<br>
<sup>9</sup>The University of Queensland

† Co-first authors · * Corresponding author

[![arXiv](https://img.shields.io/badge/arXiv-2611.16579-b31b1b)](https://arxiv.org/abs/2611.16579)
[Paper (HTML)](https://arxiv.org/html/2611.16579v1) · [PDF](https://arxiv.org/pdf/2611.16579)

[![Project page](https://img.shields.io/badge/Project-Page-167D7F)](https://adept-thu.github.io/ActWorld-JEPA/)
[![Hugging Face](https://img.shields.io/badge/🤗-Checkpoints-FFD21E)](https://huggingface.co/shengkaizhang/ActWorld-JEPA)
[![License](https://img.shields.io/badge/Code-Apache--2.0-blue)](LICENSE)

</div>

**ActWorld-JEPA uses candidate plans to predict latent futures and improve trajectory planning.**
It combines plan-conditioned JEPA (PC-JEPA) with relational residual reranking
(R³). The base planners are iPad for NAVSIM and MomAD for nuScenes.

[Overview](#overview) · [Video](#video-demo) · [Results & weights](#results-and-checkpoints) · [Get started](#getting-started) · [Visualizations](#qualitative-results)

## Overview

**Which future matters for the action we are about to take?** Instead of
predicting future representations independently of a plan, ActWorld-JEPA
conditions latent prediction on candidate trajectories and uses plan–future
compatibility to guide planning.

![ActWorld-JEPA motivation](docs/assets/motivation.png)

![ActWorld-JEPA framework](docs/assets/framework.png)

## Video demo

https://github.com/user-attachments/assets/d01f5e66-94f4-4d34-9f27-8b106f57d24e

Three NAVSIM turning clips with recorded front-camera images and saved model
plans. **Offline replay, not closed-loop driving.**
[Media details and rendering](docs/VISUALIZATION.md).

## Results and checkpoints

**Choose one benchmark row, download its weights, then follow its guide.**
NAVSIM v2 NAVTEST and NAVHARD share a neural checkpoint but use different
deployment steps. The learned selectors are required, not optional extras.

| Benchmark / split | Metric | Result | Weights | Guide |
|:--|:--|--:|:--|:--|
| NAVSIM v1 NAVTEST | Leaderboard PDMS ↑ | **94.1** | [Model bundle](https://huggingface.co/shengkaizhang/ActWorld-JEPA/resolve/main/actworld_jepa_navsim_v1_r383_bundle.tar.gz) (model + 4 selectors) | [v1 guide](docs/NAVSIM_V1_R383.md) |
| NAVSIM v2 NAVTEST | EPDMS ↑ | **91.6** | [Model](https://huggingface.co/shengkaizhang/ActWorld-JEPA/resolve/main/actworld_navsim_v2.ckpt) + [3 selectors](docs/GETTING_STARTED.md#download-the-weights) | [v2 guide](navsim_v2/README.md#navtest) |
| NAVSIM v2 NAVHARD | Combined EPDMS ↑ | **42.7** | [Same model](https://huggingface.co/shengkaizhang/ActWorld-JEPA/resolve/main/actworld_navsim_v2.ckpt) + [all 5 selectors](docs/GETTING_STARTED.md#download-the-weights) | [NAVHARD guide](navsim_v2/README.md#navhard) |

### nuScenes planning

[Checkpoint](https://huggingface.co/shengkaizhang/ActWorld-JEPA/resolve/main/actworld_nuscenes_r13.pth) · [Configuration](nuscenes/projects/configs/actworld_nuscenes.py) · [Evaluation guide](nuscenes/README.md)

| Metric ↓ | 1 s | 2 s | 3 s | 4 s | 5 s | 6 s | Mean (1–6 s) |
|:--|--:|--:|--:|--:|--:|--:|--:|
| L2 (m) | 0.2780 | 0.5380 | 0.8851 | 1.3135 | 1.8181 | **2.3945** | **1.2045** |
| Box collision (%) | 0.012 | 0.136 | 0.344 | 0.723 | 1.334 | 2.034 | **0.7638** |

Results are evaluated on the corresponding benchmark splits using the released
configurations. See [evaluation details](docs/EVALUATION_PROTOCOLS.md) for the
NAVSIM v2 scoring implementation and nuScenes averaging convention.

## Getting started

### NAVSIM v1 极简复现

1. 在 Linux + NVIDIA GPU 上克隆仓库，按 [v1 安装指南](docs/NAVSIM_V1_R383.md#installation) 建环境，准备 NAVTEST 数据、地图和上游视觉权重。
2. 在仓库根目录按 [NAVSIM v1 下载步骤](docs/GETTING_STARTED.md#download-the-weights) 下载、解压并校验 R383（1 个主模型 + 4 个选择器）。在同一终端按 [启动配置](docs/NAVSIM_V1_R383.md#reproducing-r383-inference) 填好文件路径、输出目录和团队信息。
3. 进入仓库的 `navsim/` 目录，运行：

```bash
ACTWORLD_WORKERS=1 bash scripts/evaluation/eval_actworld_jepa_r383.sh
ls -lh "$ACTWORLD_OUTPUT_DIR/submission.pkl"
```

**本地算分**：把 `V1_METRIC_CACHE` 设为 v1 NAVTEST 计分缓存的绝对路径，在同一目录运行：

```bash
python navsim/planning/script/run_pdm_score_from_submission.py \
  train_test_split=navtest submission_file_path="$ACTWORLD_OUTPUT_DIR/submission.pkl" \
  metric_cache_path="$V1_METRIC_CACHE" output_dir="$ACTWORLD_OUTPUT_DIR/local-score"
```

结果在 `local-score/*.csv`。读取 `token=average` 行的 `score × 100`，即本次本地 PDMS。

**Optional NAVSIM v1 acceleration:** the [FP32 inference runtime](docs/NAVSIM_V1_INFERENCE_ACCELERATION.md)
provides equivalence-gated CUDA graphs and CPU selector kernels. Audited RTX 4090
timings: **21.48 model FPS / 30.91 Plan FPS** (batch 1). The complete local
12,146-scene regression has zero failures and unchanged per-scene scores;
see the guide for timing boundaries and aggregate-NAVTEST calibration caveats.

**Run the released models without retraining.** You need Linux, Conda, an NVIDIA
GPU, and the dataset for your chosen benchmark. Use a separate environment
for NAVSIM v1, NAVSIM v2, and nuScenes.

```bash
git clone https://github.com/adept-thu/ActWorld-JEPA.git
cd ActWorld-JEPA
```

1. **Install and prepare data:** open one guide below and follow its setup section.
2. **Download and verify weights:** use the matching block in the
   [download guide](docs/GETTING_STARTED.md#download-the-weights), from the repository root.
3. **Evaluate:** return to the benchmark directory, set your data/weight paths,
   and run the guide's evaluation command.

| Benchmark | Setup and evaluation | What you get |
|:--|:--|:--|
| NAVSIM v1 NAVTEST | [NAVSIM v1 guide](docs/NAVSIM_V1_R383.md) | Submission predictions; separate local scoring command |
| NAVSIM v2 NAVTEST | [NAVTEST guide](navsim_v2/README.md#setup) | Evaluation CSV |
| NAVSIM v2 NAVHARD | [NAVHARD guide](navsim_v2/README.md#navhard) | Final trajectories and two-stage score CSV |
| nuScenes | [nuScenes guide](nuscenes/README.md) | Predictions and 1–6 s planning metrics |

NAVSIM v2 NAVHARD uses its own two-stage data and cache, not the NAVTEST cache.
Download every selector required by your benchmark. See the
[checklist and troubleshooting](docs/GETTING_STARTED.md) if a dependency or path is missing.

## Qualitative results

### NAVSIM: scene understanding and planning

![NAVSIM front-view and BEV planning](docs/assets/navsim-main.png)

<details><summary>More NAVSIM examples</summary>

![Additional NAVSIM examples](docs/assets/navsim-more.png)
</details>

### nuScenes: six-second trajectories

![nuScenes planning examples](docs/assets/nuscenes.png)

## Reproduction notes

This release provides inference code, configurations and model artifacts.
It is not a complete from-scratch training recipe. Environment versions and
checks are documented in the benchmark guides; a clean GPU reproduction on
new hardware has not been independently validated.

[Evaluation protocols](docs/EVALUATION_PROTOCOLS.md) ·
[Artifact hashes](artifact_manifest.json) ·
[Release verification](docs/RELEASE_VERIFICATION.md)

If you have trouble reproducing the reported results, scan the QR code below to contact me on WeChat. Please include the benchmark, the command you ran, and the error message or score you obtained.

<img src="docs/assets/wechat-contact.jpg" alt="Scan to contact Ziying Song on WeChat about reproducing ActWorld-JEPA results" width="280">

## Acknowledgements and license

We thank iPad, Drive-JEPA, NAVSIM, MomAD, SparseDrive and V-JEPA 2.
See [third-party notices](THIRD_PARTY_NOTICES.md) for sources and licenses.
Code is released under [Apache-2.0](LICENSE); dataset images and upstream
artifacts retain their respective terms.

## Citation

If you use ActWorld-JEPA, please cite the [paper](https://arxiv.org/abs/2611.16579):

```bibtex
@misc{song2026actworldjepa,
  title={ActWorld-JEPA: Action-Conditioned JEPA World Models Meet Latent Planning for End-to-End Autonomous Driving},
  author={Ziying Song and Shengkai Zhang and Caiyan Jia and Lei Yang and Lin Liu and Yuchen Liu and Ziyang Liu and Zirui Li and Gang Wang and Peiliang Wu and Li Wang and Yadan Luo and Chen Lv},
  year={2026},
  eprint={2611.16579},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2611.16579}
}
```

See [CITATION.cff](CITATION.cff) for machine-readable citation metadata.
