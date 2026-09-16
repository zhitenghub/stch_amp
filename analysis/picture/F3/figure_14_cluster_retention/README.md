# 图14：迭代过程中的序列簇保留率

本图从序列聚类角度补充图13。对每轮原始输出和筛选候选分别固定抽取120条、重复20次，
使用归一化Levenshtein相似性\(1-d_{\mathrm{norm}}\)进行贪心代表序列聚类。每条序列按
随机抽样顺序与已有代表比较；若与任何代表的相似性均低于阈值，则建立新簇。

簇保留率定义为：

\[
R_{\mathrm{cluster}}=\frac{N_{\mathrm{clusters}}}{N_{\mathrm{sequences}}}.
\]

数值越接近1，表示在给定相似性阈值下越多序列形成独立簇。本文件夹分别输出50%和40%
相似性阈值的独立图片。曲线为20次抽样结果的中位数，阴影为2.5%–97.5%经验区间。
图例中的“Pre-selection”表示每次迭代中未经筛选的Decoder原始输出；“Post-selection”
表示经过该次迭代周期内多目标选择后保留的候选。两条曲线均来自SCTH-AMP。

50%阈值用于检验序列是否集中到中高相似度家族，40%阈值采用更宽松的聚类边界。三张图
均使用0.0–1.04的纵轴显示范围及0.2的刻度间距；簇保留率的理论范围仍为0–1，额外的
0.04仅用于在1.0数据点与上边框之间保留视觉间距。各图均显示黑色上、下、左、右边框。

文件夹中还提供两个阈值叠加在同一坐标轴上的组合图。组合图沿用蓝色和橙色区分筛选前后，
并以实线表示50%相似性阈值、虚线表示40%相似性阈值；图例同时给出筛选阶段和阈值。

## 结果

第0次迭代中，两组在50%阈值下的簇保留率中位数均为1.000。第19次迭代中，原始输出和
筛选候选分别保留0.958和0.933个簇/序列，即每120条序列通常仍形成约115和112个独立
簇。采用更宽松的40%阈值后，两组第19次迭代的簇保留率分别为0.708和0.625，说明更宽泛
的序列家族层面存在定向集中，但不改变50%阈值下近重复序列未占主导的结论。

聚类结果说明迭代后期存在可测量的序列空间收窄，但没有集中到少数高相似度序列家族。
该图适合用于排除“近重复序列主导”的简单塌缩，不适合据此宣称结构或功能空间实现了同等
程度的覆盖。贪心聚类具有顺序依赖性，重复抽样区间同时包含抽样和代表顺序带来的波动。

## 第19次迭代的多阈值参照曲线

`raw_cluster_retention_profile.pdf/tiff`比较第19次迭代未经筛选的Decoder原始输出与
real-AMP在30%–90%序列相似性阈值下的簇保留率。每次先从原始输出中无放回抽取120条
序列，再按照相同的逐长度计数从real-AMP中抽取120条参考序列。两组分别执行相同的贪心
聚类，重复20次；曲线为中位数，阴影为2.5%–97.5%经验区间。

在30%、35%和40%阈值下，SCTH-AMP原始输出的簇保留率分别为0.300、0.504和0.742，
低于长度匹配real-AMP的0.592、0.733和0.846，说明生成序列在宽泛家族层面具有较明确的
分布方向。阈值提高至45%后，两组分别为0.917和0.883；在50%阈值下分别为0.958和
0.904。当阈值达到60%时，SCTH-AMP的簇保留率为1.000，而real-AMP为0.938。该结果表明
第19次迭代原始输出在较宽泛的序列区域中呈现目标相关聚集，但中高相似性近邻并未形成占
主导地位的重复序列簇。

多阈值曲线避免仅依赖预先选定的40%或50%阈值解释聚类结果。它仍属于一级序列的
Levenshtein相似性分析，不代表结构或功能相似性。

## 文件与复现

绘图代码的绝对路径：

`/data/zzt/t233/0-amp_clad/amp_iterative_gen/picture/figure_14_cluster_retention/plot.py`

共享距离计算与数据读取代码：

`/data/zzt/t233/0-amp_clad/amp_iterative_gen/picture/diversity_trajectory_common.py`

运行命令：

```bash
python versions/baseline/analysis/picture/figure_14_cluster_retention/plot.py
```

图14优先复用图13在完全相同抽样协议下生成的
`figure_13_internal_sequence_diversity/output/internal_sequence_diversity_resamples.csv`；若该文件
不存在，绘图代码会重新计算。

图片输出文件：

- `output/cluster_retention_50.pdf/tiff`：50%相似性阈值；
- `output/cluster_retention_40.pdf/tiff`：40%相似性阈值；
- `output/cluster_retention_combined.pdf/tiff`：40%和50%阈值的同轴叠加图。
- `output/raw_cluster_retention_profile.pdf/tiff`：第19次迭代原始输出与长度匹配
  real-AMP的30%–90%多阈值簇保留曲线。

所有TIFF文件均以500 DPI输出；PDF保留为矢量排版版本。

数据输出文件：

- `output/cluster_retention_summary.csv`：40%和50%阈值的中位数及经验区间；
- `output/cluster_retention_resamples.csv`：全部重复抽样结果。
- `output/raw_cluster_retention_profile_summary.csv`：多阈值曲线中位数及经验区间；
- `output/raw_cluster_retention_profile_resamples.csv`：多阈值曲线的全部重复抽样结果。
