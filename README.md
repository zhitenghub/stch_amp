# 可迭代短抗菌肽生成

本项目使用 Transformer-VAE 和 STCH 潜空间优化生成短肽。原生成策略、完整的 `experiment_16` 结果、论文分析和生成后筛选，统一放在 `versions/baseline/`。新增的 [apex_feedback](versions/apex_feedback/README.md) 使用 APEX 1.1 对每轮生成候选进行三菌种 STCH 排序，选择用于下一轮 VAE 微调的反馈序列。

两种策略各自存放在 `versions/baseline/` 和 `versions/apex_feedback/`，共享数据和初始模型资产。根目录原来的 `vae/`、`sequence/` 等重复模块和训练脚本已归档；不再保留兼容软链接。

## 根目录逐项说明

| 文件或文件夹 | 用途 |
| --- | --- |
| [versions/](versions/apex_feedback/README.md) | 按策略隔离代码和结果：`baseline/` 为原方案，`apex_feedback/` 为 APEX 外循环反馈版本 |
| [apex_prediction/](apex_prediction/README.md) | 共享 APEX 1.1 预测适配器、官方权重和合成风险规则，供生成后筛选及新版本的每轮反馈使用 |
| [data/](data/README.md) | 共享原始序列、MIC/HC50 标签、预处理数据、数据划分及参考 AMP 序列 |
| `external/` | esAMPMIC、HemoPI2 等外部评价工具及第三方说明；APEX 资产在 `apex_prediction/upstream/` |
| `backup/` | 可恢复的旧代码、旧结果和整理前文件，附归档清单；不作为当前运行入口 |
| [README.md](README.md) | 项目总导航、当前结构和运行命令 |
| [.gitignore](.gitignore) | 忽略模型、数据、图表、缓存、手稿等本地产物，同时保留代码、配置和必要说明 |
| `__init__.py` | 轻量的顶层 Python 包标识和版本信息，供分析模块的完整包路径导入使用；不包含第二份生成实现 |
| `Arial.ttf` | 绘图使用的 Arial 常规字体 |
| `Arial Italic.ttf` | 绘图使用的 Arial 斜体字体 |
| `.git/` | Git 仓库历史、索引和配置，由 Git 管理 |

## 原方案的内部结构

| 基线内的相对路径 | 功能 |
| --- | --- |
| `amp_iterative_gen/` | 唯一的原方案生成与训练源码，具体模块见下一表 |
| `outputs/experiment_16/` | 原实验初始模型、每轮更新模型、中间记录、16,670 条候选池和原最终结果 |
| [analysis/](versions/baseline/analysis/README.md) | 结果与讨论：`picture/` 保存内部结果图，`compare/` 保存方法比较代码、队列及分析；手稿也在这里 |
| [ec_sa_selection/](versions/baseline/ec_sa_selection/README.md) | 原候选的生成后筛选：序列检查 → 合成风险 → APEX → 两菌种 MIC 的 STCH 排序 → 多样性检查 → 优先名单 |
| `records/` | 历史配置、模型与源码指纹、训练记录、环境记录及校验清单 |
| `generation_config.json` | 从 experiment_16 初始模型重跑生成阶段的配置，输入使用现存模型，输出使用新的实验目录 |
| `run_generation.sh` | 校验基线，或从上述初始模型重跑完整迭代生成；实际运行时使用 `iter` 环境 |
| `runs/`（重跑后创建） | `run_generation.sh` 启动的新生成实验，与历史结果分开保存 |

### 原方案源码目录中的各项职责

以下路径均相对于 `versions/baseline/amp_iterative_gen/`。

| 名称 | 功能 |
| --- | --- |
| `vae/` | Transformer-VAE、解码接口、STCH 潜变量优化以及外循环 VAE 更新 |
| `sequence/` | 序列读写和编码、理化特征、合法性约束、相似性分组 |
| `generation/` | 候选评价与选择、批次生成、并行潜空间引导、缓存和进度记录 |
| `predictors/` | 内部性质编码器预训练，以及 MIC/HC50 模型和预测接口 |
| `configs/` | VAE 预训练、性质编码器预训练、性质数据整理、性质模型训练和迭代生成的五份配置；共享数据路径指向项目根目录 |
| `validation/` | 原生成系统测试及 `run_tests.sh` 测试入口 |
| `gen_iter.py` | 组织生成、内层优化、反馈选择、VAE 更新、审计和停止判断 |
| `train.py` | 初始 VAE 预训练及训练/验证划分；不是外循环更新实现 |
| `train_properties.py` | 训练内部 MIC/HC50 模型和独立 CNN 审计模型，不训练 APEX |
| `prepare_data.py` | 下载、清洗、去重和整理无标签短肽预训练数据 |
| `prepare_property_data.py` | 整理性质标签、冲突、固定数据划分和数据报告 |
| `config_io.py` | 读取 JSON 配置、解析项目根目录及实验输出路径 |
| `reproducibility.py` | 随机种子、确定性及 GPU 配置 |
| `requirements-iter.txt` | 原训练与生成环境的依赖版本 |
| `run.sh` | 全流程调度：准备数据、预训练、训练性质模型，再迭代生成；新实验保存到基线 `outputs/` |
| `run_stage.sh` | 分阶段执行：data、property-data、vae、property-pretrain、properties、generate |
| `__init__.py` | 原生成 Python 包的标识和版本信息 |

## 当前结果在哪里

原生成运行 20 轮，每轮进入候选池的序列累计 16,670 条，原内部预测及独立审计终筛保留 2,460 条。当前生成后筛选从 16,670 条起步，不以旧 2,460 条或 202 条名单作为准入集合。

- 原候选池：`versions/baseline/outputs/experiment_16/generation/all_candidates.csv`。
- 1,476 条 APEX 预测：`versions/baseline/ec_sa_selection/results_16670/03_apex/predictions.csv`。
- 优先 30 条名单：`versions/baseline/ec_sa_selection/results_16670/06_shortlist/selected_30.csv`。
- 其他步骤的数量、阈值和结果位置：见筛选目录各步骤 README。

所有预测性质与湿实验测定应区分表述。文件整理没有重新训练、预测或改变现有名单。

## 从项目根目录运行

新 APEX 反馈版本的检查与运行：

```bash
conda activate iter
bash versions/apex_feedback/run_generation.sh --check
bash versions/apex_feedback/run_generation.sh experiment_apex_01
```

主程序在 `iter` 中运行，自动调用独立 `apex11` 子进程预测。默认 20 轮，每轮 20,000 次提案，前 19 轮最多选 1,000 条当前反馈。详细配置、训练集组成、输出和小规模测试见 [新版本说明](versions/apex_feedback/README.md)。

仅校验现存基线：

```bash
bash versions/baseline/run_generation.sh --check
```

从原初始权重重跑迭代生成（会实际运行，必须使用新的实验名）：

```bash
conda activate iter
bash versions/baseline/run_generation.sh experiment_baseline_new
```

需要从预训练开始时，先查看全流程计划：

```bash
conda activate iter
bash versions/baseline/amp_iterative_gen/run.sh --experiment experiment_17 --dry-run
```

确认输入和新输出位置后去掉 `--dry-run` 才会实际训练。全流程和分阶段脚本均使用共享数据及基线源码，不依赖已归档的根目录文件。更换实验名避免覆盖原实验。

生成后筛选使用 `apex11` 环境：

```bash
conda activate apex11
python -B versions/baseline/ec_sa_selection/run_pipeline.py --help
```

真正重跑时需指定新的 `--output`，已有结果目录拒绝覆盖。分析命令见 [analysis/README.md](versions/baseline/analysis/README.md)。

## 这次为什么可以合并

此前根目录副本承担了共用模块导入，因此不能直接移走。此次已把分析依赖切换到基线源码，调整基线脚本的数据和配置定位，再归档根目录副本。

核对确认 vae、sequence、generation、predictors 和配置副本一致；根目录 `train.py` 及其测试有后续哈希函数重构，已完整备份，不覆盖原方案。路径适配不改变生成目标、训练损失和反馈选择规则。

本次归档与验证记录见 [backup/consolidate_source_20260913/](backup/consolidate_source_20260913/README.md)。历史运行记录中的旧路径保留原文用于追溯；当前操作请使用本 README 中的新路径。
