# 论文方法独立工程：FPB + CIM

整理日期：2026-12-08。
服务器目录：`/data/qinhui/codes/fog_causal_paper_20261208`。
源工程：`/data/qinhui/codes/mmdetection`。本工程为独立复制，原文件和原训练结果未修改。

本工程包含论文方法在 VOCfoggy、FOC、RTTS 三个数据集上的实现、配置、训练权重和对应混杂词典，不包含基线或其他消融实验权重。为了保证注册表和导入依赖完整，保留了源工程的 `mmdet/` 运行代码；论文核心入口见下表。

## GitHub 仓库与模型下载

私有仓库：[Vermouth145/fog-causal-detection](https://github.com/Vermouth145/fog-causal-detection)。
代码、配置和词典保存在 Git 中；三份训练权重发布于 [v1.0.0 Release](https://github.com/Vermouth145/fog-causal-detection/releases/tag/v1.0.0)。克隆后，登录具有仓库访问权限的账号，从 Release 下载权重到 `checkpoints/`，或执行：

```bash
python tools/download_checkpoints.py
python tools/verify_project.py
```

下载脚本从 `GITHUB_TOKEN` 环境变量或 Git 已有凭据读取认证信息，并验证权重 SHA-256。服务器原工程和最初的本地压缩包保持不变；本地工作目录中的权重也完整保留。

## 核心代码

| 论文模块 | 文件 | 核心对象 |
|---|---|---|
| 前景预测分支 FPB | `mmdet/models/backbones/resnet_fg.py` | `FG_Net`、`ResNet_FG` |
| 前景监督与检测器集成 | `mmdet/models/detectors/faster_rcnn_fg.py` | `FasterRCNN_FG` |
| CIM、先验聚合、门控语义与融合 | `mmdet/models/roi_heads/bbox_heads/convfc_bbox_head_interve.py` | `Shared2FCBBoxHead_Decouple_Interve` |
| VOCfoggy / RTTS 掩码数据集 | `mmdet/datasets/coco_mask.py` | `CocoMaskDataset`、`RTTSMaskDataset` |
| FOC 掩码数据集 | `mmdet/datasets/cityscapes.py` | `CityscapesMaskDataset` |
| 掩码读取、变换、打包 | `mmdet/datasets/transforms/` | `LoadMaskImageFromFile`、`MaskResize`、`MaskRandomFlip`、`PackHazyMaskDetInputs` |
| 数据预处理 | `mmdet/models/data_preprocessors/data_preprocessor.py` | 配置指定的 data preprocessor |
| 词典提取与合并 | `tools/dictionary/` | 单雾级 K-means/EMA、先验、词典合并 |
| SAM2 伪掩码生成 | `tools/pseudo_masks/` | 原始 boxes 与 boxes_merge 两个脚本 |
| 已修复的特征提取及 t-SNE | `tools/analysis_tools/` | 显式加载 checkpoint 的特征提取脚本与可视化 |

## 模型与配置

| 数据集 | 配置 | 权重 | 训练轮次 | FPB 损失权重 | 学习率 |
|---|---|---|---:|---:|---:|
| VOCfoggy | `configs/paper/vocfoggy.py` | `checkpoints/vocfoggy.pth` | 12 | 0.5 | 0.001 |
| FOC | `configs/paper/foc.py` | `checkpoints/foc.pth` | 8 | 1.0 | 0.0025 |
| RTTS（split4） | `configs/paper/rtts.py` | `checkpoints/rtts.pth` | 12 | 0.5 | 0.01 |

三个配置均从对应 checkpoint 的 `meta.cfg` 导出，已展开继承关系，不依赖旧工程的配置目录。只将词典路径改为工程内的 `dictionaries/<数据集>.pth`、输出目录改为 `work_dirs/<数据集>`，并设置 `resume=False`。

三套模型都使用 `FasterRCNN_FG`、`ResNet_FG` 和 `Shared2FCBBoxHead_Decouple_Interve`，包含 `W_x X + W_m M + W_s S` 融合项。VOCfoggy/RTTS 为 5 类，FOC 为 8 类；类别顺序保存在 `provenance/models.json`。

当前旧工程的 VOC 同名配置使用 `NoDecouple` head，但其历史 checkpoint 保存的是 `Decouple` head。因此新工程使用 checkpoint 中的历史配置，旧工程当前配置原样保存于 `provenance/current_configs/`，没有将它冒充训练时配置。

这些是已核对结构和权重的历史模型，不将其标记为经过本次重新评测的最佳模型。本次没有重新训练或计算整个测试集的 AP。

## 快速使用

服务器可直接使用现有环境，无需修改全局安装：

```bash
cd /data/qinhui/codes/fog_causal_paper_20261208
PYTHON=/data/qinhui/.conda/envs/openmmlab/bin/python

# 检查导入路径、文件哈希、严格加载、合成输入推理和真实测试数据加载。
$PYTHON tools/verify_project.py

# 测试已复制的模型。CUDA_VISIBLE_DEVICES 由调用者指定。
CUDA_VISIBLE_DEVICES=3 $PYTHON tools/test.py \
  configs/paper/vocfoggy.py checkpoints/vocfoggy.pth \
  --work-dir work_dirs/vocfoggy_test

CUDA_VISIBLE_DEVICES=3 $PYTHON tools/test.py \
  configs/paper/foc.py checkpoints/foc.pth \
  --work-dir work_dirs/foc_test

CUDA_VISIBLE_DEVICES=3 $PYTHON tools/test.py \
  configs/paper/rtts.py checkpoints/rtts.pth \
  --work-dir work_dirs/rtts_test

# 从配置定义的初始化方式重新训练，不会自动从本工程最终权重续训。
CUDA_VISIBLE_DEVICES=3 $PYTHON tools/train.py \
  configs/paper/vocfoggy.py --work-dir work_dirs/vocfoggy_new
```

`tools/train.py`、`tools/test.py` 和相关模型提取工具已加入工程路径引导，确保导入本目录的 `mmdet`，不会悄悄调用旧目录的 editable 安装；训练入口也取消了源脚本中强制设置 GPU 3 的行为。

## 数据和外部依赖

没有复制数据集、伪掩码图像、conda 环境或 SAM2 预训练权重。服务器配置继续引用现有数据：

- VOCfoggy：`/data/qinhui/data/VOC_filtered_5classes/coco_fmt/`。
- FOC：`/data/qinhui/data/cityscapes/`。
- RTTS：`/data/qinhui/data/RTTS/coco_fmt4/`。

移动到其他机器时，需要安装兼容的依赖，并在三个配置中更新数据根目录及 evaluator 的 annotation 路径。训练还需要原有 SAM2 伪掩码和配置指定的预训练初始化文件；预训练权重不作为最终方法模型重复打包。

当前验证环境的精确版本见 `provenance/environment.json`，`environment.freeze.txt` 是环境快照；不要直接在共享环境中执行批量重装。当前核心版本为 Python 3.8、PyTorch 2.1、MMEngine 0.10.7、MMDetection 3.3.0；MMCV 版本以快照为准。

`tools/pseudo_masks/` 保留原始生成脚本，依赖外部 SAM2 工程和 SAM2.1 Hiera-Large 预训练权重，其原始参数默认值需要按新机器调整。`tools/dictionary/` 的历史提取工具同样需要显式指定特征编码器配置、权重和输出文件；本工程提供可直接使用的最终词典，不包含构建词典时的基线模型权重。

特征对比工具 `extract_fog_features.py` 需要调用者提供外部 baseline 与 CIM 配置/权重。当前副本已保留显式 `load_or_resume()` 修复；本工程只提供方法模型。

## 验证与追溯

- 三份 checkpoint 和三份最终词典均逐字节复制并验证 SHA-256。
- 三份外部词典的 prototype 张量均与 checkpoint 内的对应 buffer 一致。
- 每个模型的全部 398 个 state tensor 都严格加载，并逐张量核对完全一致及数值有限。
- 三套模型通过 CPU 合成输入前向推理；通过真实测试图像的数据管线加载。
- 测试集数量：VOCfoggy 2,795；FOC 500；RTTS split4 618。
- `provenance/verification.json` 保存测试证据；`models.json` 保存权重、类别和训练信息；`copy_manifest.json` 保存原始来源与复制哈希；`adaptations.json` 保存适配说明。
- `provenance/checkpoint_configs/` 保存原始训练配置文本；`provenance/current_configs/` 保存旧目录当前的同名配置。
- `provenance/final_file_manifest.json` 保存最终文件清单和哈希（不递归记录自身）。

本次保持论文方法的原始数值计算和模型参数，不额外修改已发现的实现细节：当前 CIM 包含 q/k/v 归一化及先验权重重归一化，FPB 在当前推理实现中仍执行计算。复制工程不代表这些实现与论文全部文字表述已自动对齐。

MMDetection 相关代码许可证保留在根目录 `LICENSE`。原 MMDetection 项目说明保存在 `docs/upstream_README.md`。
