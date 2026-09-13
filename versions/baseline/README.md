# experiment_16 原方案基线

本目录保存原生成方案，供结果追溯及后续 APEX 反馈方案的对照使用。本次只整理代码和记录，没有重新训练、生成或引入 APEX。

## 文件与来源

| 位置 | 内容 |
| --- | --- |
| `amp_iterative_gen/` | 从 Git 提交 `5a9cc46` 提取的原生成、训练、预测器、配置及测试代码；保留原包名，独立导入 |
| `records/resolved_config.json` | experiment_16 实际保存的生成配置原件 |
| `records/run_summary.json` | 原实验运行摘要，包括每轮记录和模型指纹 |
| `records/*metadata.json`、`training_summary.json` | 原实验的训练与模型元数据 |
| `records/source_commit.txt`、`verification.json` | 源码来源及历史指纹核验结果 |
| `records/source.sha256` | 本次冻结文件的校验清单 |
| `records/shared_assets.sha256` | 共享数据、初始 VAE、性质模型及审计模型的当前校验清单 |
| `records/environment_current.txt` | 整理时现有 `iter` 环境的依赖版本，不是历史环境原件 |
| `records/current_worktree_training_changes.patch` | 当前工作区相对基线的训练及对应测试修改，仅作差异记录 |
| `generation_config.json`、`run_generation.sh` | 从原初始 VAE 权重重新运行生成阶段的入口；只调整输入输出路径 |
| `outputs/experiment_16/` | 已迁入的原训练模型、逐轮中间文件与生成结果 |
| `analysis/` | 已迁入的结果与讨论分析、对比实验、图表和手稿，见 [分析说明](analysis/README.md) |
| `ec_sa_selection/` | 原生成候选的生成后筛选代码与全部结果；直接通过本目录访问，见 [筛选说明](ec_sa_selection/README.md) |

**真实性边界：**历史记录中的 4 个核心源码指纹、6 个主性质模型指纹、性质元数据与支持集均已匹配。生成算法参数保留历史配置；为单一源码布局调整了配置的 project_root、数据默认位置和 shell 入口路径。调整前文件保存在 `backup/consolidate_source_20260913/`。历史未记录全部源码指纹，不能宣称每个文件均已逐字证明属于当时运行版本。源码以 Git 提交为起点，后续路径适配单独记录。

原实验已实际迁入本目录的 `outputs/experiment_16/`，根目录旧链接已移除；生成入口直接读取新位置的初始模型。训练数据、外部评价器及字体仍共享项目根目录的资源，因此本目录不是可脱离共享资产的完整便携备份。分析文件来自整理时的工作区，不是从生成代码的 Git 提交恢复的历史快照。历史记录中的旧绝对路径和指纹保留原文。

## 原方案如何工作

| 环节 | 原方案 |
| --- | --- |
| 生成起点 | experiment_16 的预训练 VAE；使用 `training/vae/` 初始权重，不用最终更新权重起跑 |
| 内层优化 | 固定 VAE 和性质预测器参数，STCH 对潜变量优化；MIC 与 HC50 两目标，5 组偏好，每次 20 步 |
| 主性质预测 | 3 个 MIC 模型和 3 个 HC50 模型组成集成；保持原不确定性及分布外惩罚 |
| 候选与反馈 | 沿用原准入、近可行候选、序列相似性及组成簇规则；具体以保存配置和源码为准 |
| VAE 更新 | 当前候选、历史候选及原始肽回放混合；通常为 25% / 25% / 50%，无历史时为 50% / 50%；更新 3 个 epoch |
| 原长度比例 | 反馈保留 11–20 / 21–30 / 31–40 aa 的 60% / 30% / 10% 配额。这是基线行为；未来 APEX 方案不设此配额的要求尚未实施 |
| CNN 审计 | 独立审计，不提供潜空间梯度或直接决定 VAE 反馈；参与原最终名单的审计条件 |
| 最终输出 | 保留原主预测和独立审计阈值体系，不引入 APEX 排序 |

历史共运行 **20 轮**；每轮最终进入候选池的序列累计 **16,670 条**，原最终筛选保留 **2,460 条**。这些是原结果，不是本次重新运行产生的结果。每轮的候选池和用于更新的 `update_candidates.csv` 不是同一概念，具体数量见 `records/run_summary.json` 和原输出中的各轮文件。

## 校验和重新运行

在本目录执行：

```bash
bash run_generation.sh --check
conda activate iter
CUDA_VISIBLE_DEVICES=0 bash run_generation.sh experiment_baseline_new
```

第一条仅校验，不启动预测或训练。第二种调用从原预训练权重启动完整迭代生成，结果保存在本目录 `runs/experiment_baseline_new/`；拒绝复用已有实验目录。它会更新新运行的 VAE，消耗相应 GPU 时间。随机种子和算法参数保持原配置，但不同硬件或环境下不保证逐条复现历史序列。

源码内 `run.sh` / `run_stage.sh` 已适配单一源码布局：共享数据来自项目根目录，配置来自源码内 configs，新实验写入本基线的 outputs。完整流程可先执行 `bash amp_iterative_gen/run.sh --experiment experiment_17 --dry-run` 查看计划。从现存初始权重仅重跑生成，仍使用本目录的 `run_generation.sh`。

未来新增 APEX 反馈版本应放入其他独立目录，从同一初始权重进行对照。根目录重复源码已归档，分析代码直接依赖本基线中的模块；本目录是当前原方案唯一运行源码。根目录后续 train.py 重构版本另存备份，未合入原方案。此次未创建新策略。
