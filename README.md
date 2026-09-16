# STCH-AMP

本项目以 Transformer-VAE 生成短抗菌肽，并通过 MIC 与 HC50 的平滑 Tchebycheff（STCH）目标在潜空间中定向优化。根目录即为原 `baseline` 方案；历史的 APEX 代码和生成后筛选流程已移入 `backup/`，不再作为当前入口。

## 目录

| 路径 | 用途 |
| --- | --- |
| `stch_amp/` | 唯一的 Python 源码包：VAE、潜空间 STCH、内部 MIC/HC50 预测器、训练和验证代码。 |
| `outputs/experiment_16/` | 已完成实验的预训练模型、逐轮 VAE 更新、候选序列及生成记录。 |
| `analysis/` | 结果、讨论、图表、比较分析与手稿。 |
| `records/` | 历史配置、模型指纹、训练元数据与环境记录。 |
| `data/` | 预训练、MIC、HC50 与参考 AMP 数据。 |
| `external/` | 外部评价器及其冻结资源；不参与当前生成器的梯度优化。 |
| `backup/` | 历史代码、旧筛选流程、APEX 预测器和整理前说明，仅供追溯。 |
| `generation_config.json` | 从 `experiment_16` 初始模型重跑外循环的配置。 |
| `run_generation.sh` | 校验现有模型，或以新的实验名启动完整生成。 |

## 当前生成器

内层固定 Decoder 与内部性质预测器，只优化潜变量。MIC 与 HC50 两目标使用五套偏好权重：`(0.20,0.80)`、`(0.35,0.65)`、`(0.50,0.50)`、`(0.65,0.35)`、`(0.80,0.20)`；每次潜空间优化 20 步。外循环用当前候选、历史候选和原始肽回放更新 VAE。

内部性质预测器是 3 个 MIC 模型与 3 个 HC50 模型的可微集成。MIC 覆盖 9 个菌种并形成广谱指标；HC50 集成用于约束溶血风险。独立 CNN 仅用于审计，不参与潜变量梯度。

历史 `experiment_16` 共运行 20 轮，累计候选池为 16,670 条；原内部预测与审计流程最终保留 2,460 条候选。预测结果不能替代湿实验。

## 校验与重跑

仅校验当前源码、模型和共享资产：

```bash
bash run_generation.sh --check
```

从现有初始模型启动新的完整实验：

```bash
conda activate iter
CUDA_VISIBLE_DEVICES=0 bash run_generation.sh experiment_new
```

从数据准备开始查看全流程计划：

```bash
conda activate iter
bash stch_amp/run.sh --experiment experiment_new --dry-run
```

去掉 `--dry-run` 会实际训练与生成。已有实验目录不会被覆盖。
