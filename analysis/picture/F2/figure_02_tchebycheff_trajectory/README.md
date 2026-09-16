# 图 2：平滑 Tchebycheff 优化轨迹

使用每周期固定解码样本的 STCH 监测目标值，而不是模型训练时按 epoch 记录的损失。
优化改善与最终停止状态由正文说明，图中仅保留完整的周期轨迹。

## `STCH objective` 的含义与计算

STCH 是 **Smooth Tchebycheff** 的缩写。`STCH objective` 表示固定样本相对 MIC 与
HC50 联合理想目标的加权偏离程度，不是实际 MIC、HC50，也不包含 VAE 的重构损失或
KL 损失。

对每条可正常评分且满足基础序列约束的固定样本，先将 MIC 和 HC50 转换为两个非负、
统一为“越小越好”的目标：

```text
f_MIC = max(robust_broad_log10_MIC - log10(10), 0)
        + MIC_OOD_penalty

f_HC50 = max(log10(100) - robust_log10_HC50, 0)
         + HC50_OOD_penalty
```

其中 `10 μM` 是 MIC 目标阈值，`100 μM` 是 HC50 目标阈值。`robust` 值已经按模型组合
不确定性作保守修正；`OOD_penalty` 在候选超出训练数据支持范围时增加非负惩罚。因此：

- MIC 达到阈值时，MIC 阈值违反量为 0；预测 MIC 越高，`f_MIC` 越大；
- HC50 达到阈值时，HC50 阈值违反量为 0；预测 HC50 越低，`f_HC50` 越大；
- 数据支持越弱，OOD 惩罚越大；
- 两个目标的理想点均为 0，即联合理想点为 `(0, 0)`。

对样本 `i` 和偏好方向 `k`，代码计算：

```text
STCH(i, k) = τ × log[
    exp(w(k, MIC)  × f(i, MIC)  / τ)
  + exp(w(k, HC50) × f(i, HC50) / τ)
]
```

平滑温度 `τ=0.1`。五个偏好方向为：

```text
(MIC, HC50) = (0.20, 0.80), (0.35, 0.65), (0.50, 0.50),
              (0.65, 0.35), (0.80, 0.20)
```

该公式是“两个加权目标中较大者”的平滑近似，因此会重点反映当前相对较差的目标，避免
一个目标很好时掩盖另一个目标的明显不足。图中的每个原始圆点按以下步骤得到：

1. 使用固定随机种子 `31` 生成 1,024 个相同的潜变量；
2. 使用当前迭代的 Decoder 解码并预测 MIC、HC50、不确定性和数据支持距离；
3. 只使用满足基础序列约束且可正常评分的样本；
4. 为每条样本计算上述 5 个偏好方向的 STCH；
5. 对有效样本和全部偏好方向取平均，得到该次迭代的 `STCH objective`。

`STCH objective` 越低越好，因为 `f_MIC`、`f_HC50` 和 OOD 惩罚均为非负违反量，且
平滑 `log-sum-exp` 对两个输入都单调递增：降低任一目标违反量都不会使 STCH 增大，
同时降低二者会使 STCH 更接近其理论下限。由于使用了平滑近似，即使两个目标违反量均为
0，STCH 也不一定等于 0；这里应比较不同迭代间的相对大小和下降趋势。

> STCH objective quantifies the weighted worst-case deviation from the joint MIC and HC50 targets; lower values indicate better joint optimization.

横坐标 `Iteration=0` 表示首次 VAE 更新前的基线，`1–19` 表示后续 19 次更新后的监测
结果。因此图中共有 20 个原始监测点，而不是 19 个训练 epoch。

## 绘图代码

生成 `output/tchebycheff_trajectory.pdf` 和
`output/tchebycheff_trajectory.tiff` 的脚本是：

```text
picture/figure_02_tchebycheff_trajectory/plot.py
```

脚本读取：

```text
outputs/experiment_16/generation/run_summary.json
```

其中横坐标取 `cycles[].cycle`，纵坐标取
`cycles[].stopping.metrics.current_tchebycheff_loss`。脚本使用 PCHIP 在原始周期数据点之间
绘制保形平滑曲线，并保留原始数据点；插值线不代表新增的实验或计算采样。PDF 和 TIFF
均以 500 DPI 保存。图片文字显式加载项目根目录的 `Arial.ttf`，PDF 以 TrueType 形式
嵌入 Arial，不依赖系统字体回退。从项目根目录重新绘图：

```bash
python versions/baseline/analysis/picture/figure_02_tchebycheff_trajectory/plot.py
```

如需手工调整实验、尺寸、颜色、坐标轴字号、分辨率或输出路径，请修改 `plot.py` 中的
`EXPERIMENT`、`plt.subplots(...)`、`axis.plot(...)`、`axis.scatter(...)`、
`axis.set_xlabel(...)`、`axis.set_ylabel(...)` 和 `figure.savefig(...)`。

## 结果解读

固定样本的 STCH objective 从第 0 周期的 0.508 下降至第 17 周期的最低值 0.274，
最终第 19 周期为 0.288。该趋势说明 SCTH-AMP 的潜空间引导能够持续改善其定义的联合
优化目标。

该目标值是由 MIC、HC50、不确定性和训练数据支持距离构成的计算代理指标，并非 MIC 或
HC50 的实验测量值。因而，这张图支持“优化过程在计算目标上改善”，不能单独证明生成肽
具有实验活性或安全性。
