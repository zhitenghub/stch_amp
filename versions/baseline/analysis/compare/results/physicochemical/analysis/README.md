# AMP 理化性质双层比较

本分析使用同一套描述符回答两个不同问题：

1. 配置中的生成方法之间的长度、pH 7 净电荷、等电点、Eisenberg 平均疏水性、疏水比例、疏水矩和
   20 种氨基酸组成有何差异；
2. STCH-AMP 是否处于真实已知 AMP 的合理理化性质空间。

两类比较分别写表、分别出图，不把 real-AMP 当作第九种生成方法，也不根据 MIC、HC50
或菌种筛选真实 AMP 参考集。

## 输入队列

- OurMethod：`outputs/<experiment>/generation/final_candidates.csv` 中按
  `tchebycheff_score` 从小到大排列的前 2,000 条唯一序列；
- 第三方方法：配置中固定的 Random、LSTM、PepGAN、HydrAMP、PepCVAE、BasicCVAE、
  MOFormer、PepZOO 和 SoftPrompt-MCLAMP 各 2,000 条原生序列；
- real-AMP：DBAASP、APD 2024 natural AMPs 和 DRAMP 3.0 natural AMPs 的序列并集；
  每个来源先按规则过滤，再跨来源按完全相同序列去重。

生成方法的理化性质比较不设置长度上限。LSTM 和 PepGAN 中超过 40 aa 的序列仍保留，
因为长度本身就是比较结果；40 aa 只属于 esAMPMIC/HemoPI2 的评分边界。

real-AMP 的共同序列过滤为 11–40 aa、大写且完全由 20 种标准氨基酸构成；该范围与
STCH-AMP 的输出域一致。DBAASP 还要求无 N/C 端修饰和无成键记录；APD 与 DRAMP 的
FASTA 快照不含这些结构字段，因此只能实施共同的序列级过滤。这是“真实已知 AMP 的
外部生物学参照”，而不是完全独立测试集。

## 计算与统计

描述符复用 `compare/evaluation/properties.py`：

- `length`：氨基酸残基数；
- `charge_ph7`：固定 pKa 下的 Henderson–Hasselbalch 净电荷估计；
- `isoelectric_point`：相同固定 pKa 电荷模型下净电荷为零的 pH；
- `hydrophobicity_eisenberg`：Eisenberg 共识标度的序列平均值；
- `hydrophobic_fraction`：`AILMFWYV` 残基数除以序列长度；
- `hydrophobic_moment_eisenberg`：Eisenberg 标度和每残基 100 度的理想 α 螺旋假设；
- `composition_*`：每条序列中相应氨基酸的比例。

全部十种方法的数值汇总对连续性质报告中位数和 IQR，对氨基酸组成报告平均百分比。real-AMP
参考比较另行报告 STCH-AMP 减 real-AMP 的中心差、95% bootstrap CI 和 Cliff's delta。
不进行显著性假设检验。

## 运行

从项目父目录执行：

```bash
cd /data/zzt/t233/0-amp_clad
conda run -n iter python -m \
  amp_iterative_gen.versions.baseline.analysis.compare.results.physicochemical.analysis.run \
  --experiment experiment_15
```

同一实验默认拒绝覆盖；确认需要重算时添加 `--overwrite`。

## 输出

```text
compare/results/physicochemical/
├── output/<experiment>/
│   ├── methods_values.csv
│   ├── methods_summary.csv
│   ├── real_amp_values.csv
│   ├── real_amp_summary.csv
│   └── run.json
└── figures/<experiment>/
    ├── methods_properties.pdf/png
    ├── methods_composition.pdf/png
    ├── real_amp_properties.pdf/png
    └── real_amp_composition.pdf/png
```

`methods_properties` 是默认展示方法的六项连续性质分布；`methods_composition` 是相同
方法的平均氨基酸组成热图。SoftPrompt-MCLAMP 的输入与数值结果仍保留，但其
`show_in_figures` 当前为 `false`，因此不出现在默认图片中。real_amp_properties 和
real_amp_composition 只比较 real-AMP 与全部原始 STCH-AMP 候选。
