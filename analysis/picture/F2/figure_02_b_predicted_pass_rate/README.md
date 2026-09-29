# 图 3：保守预测 MIC、HC50 与双通过率的迭代轨迹

本图使用每周期 `basic_candidates.csv` 中的全部候选作为分母，基于冻结性质预测器的保守
预测值计算通过率。它不使用独立 CNN 审计，不能表述为独立审计或实验验证结果。

- MIC 通过：`robust_broad_log10_mic ≤ log10(10 μM)`；
- HC50 通过：`robust_log10_hc50 ≥ log10(100 μM)`；
- 双通过：同时满足两项严格阈值。

上面板展示单项预测通过率，下面板以 0–2% 的独立纵轴展示双通过率，使低但有实际变化的
严格双通过率可读，而不改变阈值、分母或数值。图中峰值标注的是观察到的最大双通过率。

这些均为计算预测结果；MIC、HC50 和溶血性质仍需实验验证。

## 绘图代码

绘图脚本为 `plot.py`。脚本显式加载项目根目录的 `Arial.ttf`，使用 PCHIP 绘制保形
平滑曲线并保留每个周期的原始数据点，输出为 500 DPI PDF/TIFF。

```text
outputs/experiment_00/analysis/figure_03_dual_pass_yield/dual_pass_yield.pdf
outputs/experiment_00/analysis/figure_03_dual_pass_yield/dual_pass_yield.tiff
```

以 `experiment_00` 为例，从项目根目录运行：

```bash
python analysis/picture/F2/figure_03_dual_pass_yield/plot.py \
  --experiment-dir outputs/experiment_00 \
  --output-dir outputs/experiment_00/analysis/figure_03_dual_pass_yield
```
