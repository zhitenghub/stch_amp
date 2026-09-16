# 图12：原始输出的归一化二肽熵

本图展示`experiment_16`每次外迭代中未经筛选的Decoder原始输出的归一化二肽
Shannon熵。原始输出来自当轮全部`proposal_batches/*.csv`，读取时间点早于基础约束、
MIC/HC50预测筛选和周期内选择。

## 统一抽样协议

由于每轮原始输出的序列数量不同，每轮均无放回抽取120条序列并重复20次，以控制样本量
对熵估计的影响。曲线为20次估计的中位数，阴影为2.5%–97.5%经验区间。所有随机种子
固定并记录在代码中。

对抽样队列统计全部重叠二肽。若二肽\(t\)的频率为\(p_t\)，则：

\[
H_{2\mathrm{mer}}=-\sum_t p_t\log_2p_t.
\]

20种标准氨基酸共有400种可能的二肽，因此理论最大熵为
\(\log_2(400)=8.644\) bits。图中使用：

\[
H_{2\mathrm{mer}}^{\mathrm{norm}}
=\frac{H_{2\mathrm{mer}}}{\log_2(400)}.
\]

归一化后取值范围为0–1；数值越高，表示二肽使用越均匀。该指标描述总体二肽组成，不能
替代序列级距离或结构多样性。

图中采用Arial字体、四侧黑色边框和向内刻度，并与图2、图3的轴线样式保持一致。

## 结果

原始输出的归一化二肽熵由第0次迭代的0.938变化至第19次迭代的0.830。该轨迹说明，
Decoder的局部组成分布随迭代逐步形成更明确的偏好，但最终输出仍使用了较广泛的二肽
类型。该结果可与序列级距离和簇保留率结合解读。

## 文件与复现

绘图代码的绝对路径：

`/data/zzt/t233/0-amp_clad/amp_iterative_gen/picture/figure_12_2mer_entropy_trajectory/plot.py`

共享数据读取代码：

`/data/zzt/t233/0-amp_clad/amp_iterative_gen/picture/diversity_trajectory_common.py`

运行命令：

```bash
python versions/baseline/analysis/picture/figure_12_2mer_entropy_trajectory/plot.py
```

输出文件：

- `output/two_mer_entropy_trajectory.pdf/png/tiff`（PNG和TIFF为500 DPI）；
- `output/two_mer_entropy_trajectory.csv`：曲线中位数及经验区间；
- `output/two_mer_entropy_resamples.csv`：全部重复抽样结果。
