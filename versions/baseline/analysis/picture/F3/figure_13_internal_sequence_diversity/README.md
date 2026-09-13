# 图13：迭代过程中的内部序列距离

本图使用归一化Levenshtein距离考察每轮SCTH-AMP序列彼此之间的差异。对每条抽样序列，
先找到同一队列中编辑距离最小的另一条序列，再取全部序列最近邻距离的中位数。该指标回答
的是“生成序列之间是否逐渐相似”，与图7考察的“相对于已知AMP是否新颖”不同。

图中的NED指归一化编辑距离（normalized edit distance）。图例中的“Pre-selection”表示
每次迭代中未经筛选的Decoder原始输出；“Post-selection”表示经过该次迭代周期内多目标
选择后保留的候选。两条曲线均来自SCTH-AMP，不在图例中重复标注方法名称。

## 计算方法

对于序列\(s_i\)和\(s_j\)：

\[
d_{\mathrm{norm}}(s_i,s_j)=
\frac{d_{\mathrm{Lev}}(s_i,s_j)}{\max(|s_i|,|s_j|)}.
\]

数值越接近1，表示两个序列差异越大。每轮的原始输出和筛选候选分别无放回抽取120条，
重复20次；曲线为20个“中位最近邻距离”的中位数，阴影为2.5%–97.5%经验区间。固定
120条的抽样规模避免了每轮队列大小不同导致最近邻距离不可直接比较。

Levenshtein距离采用精确bit-parallel算法计算。实现已与常规动态规划在2,005组已知及随机
序列对上进行核对，结果完全一致。

## 结果

原始输出的中位最近邻距离由第0次迭代的0.700降至第19次迭代的0.597；筛选候选由0.689
降至0.563。第19次迭代的95%经验区间分别为0.579–0.611和0.556–0.588。结果表明反馈
迭代和周期内选择都使序列分布逐渐集中，但最终序列与其最近邻之间仍存在约56%–60%的
归一化编辑差异。

因此，本图不支持“内部多样性完全不变”，但也未显示序列收缩为大量近重复模板的简单模式
塌缩。该结论仅适用于一级序列编辑距离；它不能判断结构、机制或蛋白质嵌入空间中的覆盖度。

## 原始输出双Y轴图

`raw_sequence_diversity_trajectory.pdf/tiff`仅展示每次迭代中未经筛选的Decoder原始
输出。左轴及蓝色圆点曲线为中位最近邻NED，右轴及橙色方点曲线为50%序列相似性阈值下
的簇保留率。`raw_sequence_diversity_trajectory_40.pdf/png/tiff`采用完全相同的抽样、
样式和最近邻NED，仅将右轴簇保留率替换为40%序列相似性阈值。两张图中的曲线均使用
120条固定抽样规模和20次重复抽样，阴影表示2.5%–97.5%经验区间。第19次迭代在40%
阈值下的原始输出簇保留率为0.708，即每120条抽样序列通常形成约85个独立簇。

两个指标的理论范围均为0–1，因此双Y轴统一使用0–1.04的显示范围和0.2的刻度间距，避免
通过截断坐标轴放大迭代变化。该图用于正文分析原始Decoder输出在迭代过程中的内部序列
多样性；筛选后候选的结果继续保留在原图和图14中，供补充材料使用。

## 文件与复现

绘图代码的绝对路径：

`/data/zzt/t233/0-amp_clad/amp_iterative_gen/picture/F3/figure_13_internal_sequence_diversity/plot.py`

共享距离计算与数据读取代码：

`/data/zzt/t233/0-amp_clad/amp_iterative_gen/picture/diversity_trajectory_common.py`

运行命令：

```bash
python versions/baseline/analysis/picture/F3/figure_13_internal_sequence_diversity/plot.py
```

输出文件：

- `output/internal_sequence_diversity.pdf/tiff`（TIFF为500 DPI）；
- `output/raw_sequence_diversity_trajectory.pdf/tiff`：原始Decoder输出的最近邻NED与
  50%阈值簇保留率双Y轴图（TIFF为500 DPI）；
- `output/raw_sequence_diversity_trajectory_40.pdf/png/tiff`：原始Decoder输出的最近邻
  NED与40%阈值簇保留率双Y轴图（PNG和TIFF均为500 DPI）；
- `output/internal_sequence_diversity_summary.csv`：曲线中位数及经验区间；
- `output/internal_sequence_diversity_resamples.csv`：全部重复抽样结果，并包含图14所需的
  聚类结果。
