# experiment_16 结果与讨论

本目录集中保存现有论文分析、对比实验、图表和手稿，配套实验位于相邻的 `../outputs/experiment_16/`。这是对现有成果的迁移整理，没有重新计算预测、训练模型或覆盖论文图表。

| 位置 | 内容及主要产物 |
| --- | --- |
| `picture/F2/` | 迭代损失、MIC/HC50 通过情况、最终长度及氨基酸组成；各图的 `output/` 保存产物 |
| `picture/F3/` | 内部序列多样性、二肽分布偏移、聚类保留率及 UMAP；UMAP 单独保存在 `umap/` |
| `picture/SI/` | 参考序列新颖性、二肽熵轨迹等补充分析 |
| `picture/tables/` | 汇总表脚本与 `output/` |
| `compare/results/mic_hc50/` | 方法间预测 MIC/HC50 比较；代码在 `analysis/`，数值在 `output/<experiment>/`，图在 `figures/<experiment>/` |
| `compare/results/physicochemical/` | 理化性质、氨基酸组成及参考 AMP 比较；同上分离脚本、数值和图 |
| `compare/results/sequence_novelty/` | 方法间序列新颖性和相似性；同上分离脚本、数值和图 |
| `compare/results/sequence_profile/` | 现存组成、训练距离及 motif/logo 资料；不代表旧版统一 `analysis/run.py` 仍存在 |
| `compare/methods/`、`compare/runs/`、`compare/assets/` | 对比方法代码、原运行队列和依赖模型，整体保留输入依赖；部分参考队列来自更早的实验 |
| `manuscript-0831.docx` | 当前手稿原件 |

原生成共 20 轮，逐轮候选池累计 16,670 条，最终原方法筛选 2,460 条。论文的外部方法比较采用单独抽样队列，具体数量以每个分析的 `run.json` 为准，不能把这些数量混为一谈。

## 路径与运行

实际目录为项目根目录下 `versions/baseline/analysis/`。旧兼容链接已移除，当前代码和配置直接定位新路径；数据、字体、外部评价器和环境继续共享原项目资源。

在项目根目录执行以下命令可查看主要分析入口（只显示帮助，不重算）：

```bash
conda activate iter
PYTHONPATH="$PWD/..:$PWD" python -B -m amp_iterative_gen.versions.baseline.analysis.compare.results.physicochemical.analysis.run --help
PYTHONPATH="$PWD/..:$PWD" python -B -m amp_iterative_gen.versions.baseline.analysis.compare.results.mic_hc50.analysis.run --help
PYTHONPATH="$PWD/..:$PWD" python -B -m versions.baseline.analysis.picture.F3.umap.analysis.run --help
```

正式运行应显式传入 `--experiment experiment_16`，部分旧配置的默认实验名仍是 `experiment_10`，为保存历史语义未擅自替换。单图脚本位于 `picture/F2/`、`F3/`、`SI/` 内，通常直接运行 `plot.py` 会写图，因此本次仅核验导入和输入定位。UMAP 的实际入口为 `picture/F3/umap/analysis/run.py`，不是旧文档中的 `compare/results/umap/`。

迁移清单、修改前代码和完整性记录位于项目根目录 `backup/analysis_migration_20260912/`。实验结果中的原绝对路径与历史哈希保留原文，仅作为历史记录，不再通过旧路径定位；本次代码路径调整不改变历史运行记录的含义。

## 本次验证范围

24 个现存分析模块通过语法与导入检查，并核对了根目录定位；三个主要 CLI 帮助入口和基线 `--check` 均通过。所选 26 项分析回归测试中 25 项通过，1 项失败：理化性质测试期望每方法 24 个指标，现有代码实际给出 26 个，与路径迁移无关，本次未更改统计口径或调整断言来掩盖该问题。

此外，旧 `test_sequence_profile.py` 引用已经不存在的统一分析模块，现已移入项目根目录 `backup/project_cleanup_20260912/files/` 下的同名相对路径。当前单项 motif 脚本的导入已核验。没有声称完整测试套件通过，也没有全量重算图表、MIC 或 UMAP。

2026-09-12 清理补充：旧 experiment_10/15 的派生分析输出和图表、可再生成的字节码缓存已归档到同一备份目录；experiment_16 的结果和当前仍被引用的 `compare/runs/exp10_full_repeat03` 队列保留。之前迁移时的完整性清单是当时状态，后续去向以本次清理清单为准。
