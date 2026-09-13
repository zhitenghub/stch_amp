# 参考 AMP 库相对序列新颖性分析

默认分析生成序列相对于 AMPSphere 的序列新颖性；可额外以 DBAASP 或 real-AMP 为参考
进行相同的整条序列新颖性与全局相似性分析。

本分析使用每种方法最终的 2,000 条候选序列，并与
`data/processed/pretraining/ampsphere_short.csv` 中的 592,082 条 AMPSphere 短 AMP
比较。序列不因长度而排除或截断；40 aa 是 MIC/HC50 预测器的输入边界，不是新颖性
分析的边界。

结果表示为相对于指定参考库的新颖性，不表示这些序列在所有公开数据库中从未出现过，
也不构成生物学功能验证。AMPSphere 本身参与本项目的预训练，因此它不是完全数据独立的
外部验证集。DBAASP 与 real-AMP 的过滤规则复用理化性质模块配置；real-AMP 由 DBAASP、
APD 和 DRAMP 的去重合并序列构成。

## 指标

- 完全匹配：生成序列是否与任一参考序列逐字一致；
- 最近邻：对每条生成序列，在全部参考序列中找到最小 Levenshtein 编辑距离的
  序列；
- 最近邻相似性：`100 × (1 − 编辑距离 / 两条序列中的较长长度)`；值越低，表示相对
  于该参考库的序列新颖性越高；
- 非完全匹配但相似性 ≥ 90%：近似已知 AMP 的比例。

输出图包括：

- `novelty`：每条生成序列相对参考库最近邻的归一化编辑距离小提琴图，即
  `100 − 最近邻相似性`；黑色圆点为中位数；
- `pairwise_similarity`：对每种方法固定随机抽取 5,000 对序列。实心圆与竖线表示
  生成序列内部相似性的中位数和 IQR，空心方块与竖线表示生成序列–参考库相似性的
  中位数和 IQR；灰色带表示参考库内部相似性的 IQR，灰线表示其中位数；
- `kmer_novelty`：仅在默认 AMPSphere 分析中输出，表示每种方法独有的 4-mer、6-mer
  中未出现在 AMPSphere 的比例。该指标描述局部片段新颖性，不应替代整条序列的最近邻分析。

不输出蛋白语言模型 UMAP 或 BLAST/MMseqs2 图：当前 `mic_hc50` 环境没有可直接推理的
冻结蛋白语言模型及 `blastp`/`mmseqs`。不以氨基酸组成降维或其他替代物冒充这些分析。

## 运行

```bash
source /data/zzt/app/miniconda3/etc/profile.d/conda.sh
conda activate mic_hc50
python -m compare.results.sequence_novelty.analysis.run \
  --experiment experiment_16 \
  --reference dbaasp \
  --overwrite
```

输出写入：

```text
compare/results/sequence_novelty/
├── output/<experiment>/
│   ├── novelty.csv
│   ├── summary.csv
│   ├── pairwise_summary.csv
│   ├── kmer_summary.csv
│   └── run.json
└── figures/<experiment>/
    ├── novelty.pdf/png                         # AMPSphere（默认）
    ├── pairwise_similarity.pdf/png             # AMPSphere（默认）
    ├── dbaasp_novelty.pdf/png
    ├── dbaasp_pairwise_similarity.pdf/png
    ├── real_amp_novelty.pdf/png
    ├── real_amp_pairwise_similarity.pdf/png
    └── kmer_novelty.pdf/png
```

`--reference` 可取 `ampsphere`（默认）、`dbaasp` 或 `real_amp`。后两者只输出用户要求的
整条序列新颖性与全局相似性图，不额外生成 k-mer 图；同一实验同一参考库默认拒绝覆盖，
确认需要重算时添加 `--overwrite`。

全部方法的新颖性数值仍写入 CSV。SoftPrompt-MCLAMP 的 `show_in_figures` 当前设为
`false`，因此不出现在默认图片中，但其原始序列、分析结果和代码均不删除；恢复展示只
需将配置改回 `true` 后重新运行绘图分析。
