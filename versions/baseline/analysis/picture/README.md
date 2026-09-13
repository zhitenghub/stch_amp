# SCTH-AMP 图表项目

路径说明（2026-09-13）：根目录兼容链接已移除，本目录位于 versions/baseline/analysis/ 下。当前代码和配置已改为直接访问新位置；历史输出中的旧路径仅作运行记录。

本目录只呈现 `experiment_16` 的 SCTH-AMP 内部结果，不生成或复制第三方方法比较图。
每张图片位于独立子目录中，脚本固定读取项目根目录下的实验输出。图 2、图 3 和图 6 将
PDF/TIFF写入各自的`output/`；其余绘图项目采用相同约定。PDF作为矢量排版版本保留，
所有TIFF均以500 DPI输出。

位于`picture/`根目录的Figure 1和潜空间示意图缺少可重绘的脚本，因此在保留原始PNG的
同时提供500 DPI TIFF副本。该转换只统一文件格式和DPI元数据，不增加原始PNG的图像细节。

图 8 的两个面板均只比较 SCTH-AMP 与参考 AMP 序列库，不涉及第三方生成方法；其二肽组成偏移
图位于 `figure_08_2mer_distribution_shift/`。

新增的三张组成与复杂度图分别位于：

- `figure_09_amino_acid_composition/`：20 种氨基酸在单条最终候选中的平均占比柱状图；
- `figure_10_sequence_complexity/`：分别输出的 4 张单序列复杂度分布图；
- `figure_11_composition_diversity_trajectory/`：总体组成熵与优势残基占比的迭代变化。

运行所有图和表：

```bash
for script in picture/figure_*/plot.py picture/tables/make_tables.py; do
  python "$script"
done
```

所有数值均为计算结果或预测结果，不能表述为湿实验测定值。
