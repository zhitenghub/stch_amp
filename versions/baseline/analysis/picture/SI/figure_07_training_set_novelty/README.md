# 图7：原始输出相对real-AMP的序列新颖性

`raw_novelty_trajectory.pdf/png/tiff`展示每次迭代中未经筛选的Decoder原始输出相对于
real-AMP的最近参考序列距离。每轮从原始输出中无放回抽取120条，重复20次；对每条序列
计算其与14,670条real-AMP参考序列之间的最小归一化Levenshtein距离，再对每次抽样中的
120个最近参考距离取中位数。曲线为20次中位数估计的中位数，阴影为2.5%–97.5%经验
区间。

real-AMP参考集由DBAASP、APD和DRAMP经过统一过滤及去重后构建，共包含14,670条序列。
纵轴`Nearest-reference NED`表示每条生成序列与其最相近real-AMP之间的归一化
Levenshtein距离；数值越高，表示生成序列与最近的已知参考序列差异越大。

原始输出的中位最近参考NED由第0次迭代的0.624逐步变化至第19次迭代的0.556。第19次
迭代的95%经验区间为0.553–0.573；全部20轮、20次重复抽样均未发现与real-AMP完全相同
的序列。结果表明生成分布随目标引导逐渐接近已知AMP的部分序列特征，同时在最终迭代仍
与最近的已知AMP保持约55.6%的归一化编辑差异。

该轨迹使用项目`mic_hc50`环境中的RapidFuzz执行精确Levenshtein最近邻搜索。图中采用
Arial字体、四侧黑色边框和向内刻度，并与图2、图3的轴线样式保持一致。运行命令：

```bash
/data/zzt/app/miniconda3/envs/mic_hc50/bin/python \
  picture/figure_07_training_set_novelty/plot.py
```

## 文件与复现

绘图代码的绝对路径：

`/data/zzt/t233/0-amp_clad/amp_iterative_gen/picture/figure_07_training_set_novelty/plot.py`

输出文件：

- `output/raw_novelty_trajectory.pdf/png/tiff`：各轮原始Decoder输出的最近参考NED轨迹，
  PNG和TIFF均为500 DPI；
- `output/raw_novelty_trajectory.csv`：轨迹中位数及经验区间；
- `output/raw_novelty_resamples.csv`：全部重复抽样结果。

文件夹中如仍存在`real_amp_novelty.pdf/tiff`，它们是早期基于Top-2,000最终候选生成的
历史输出，不属于当前图7的统计口径，也不应纳入正文或补充材料。当前代码已不再生成这些
文件。
