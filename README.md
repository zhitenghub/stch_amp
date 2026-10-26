使用的是旧内部预测器，无微调，4000的前后对比，0.002的STCH阈值。

## 正式训练与生成

在项目根目录运行：

```bash
conda activate iter
# 默认重新训练内部预测器和 VAE，然后执行02策略的迭代生成。
bash stch_amp/run.sh --experiment experiment_XX
# 显式复用已保存的02内部预测器；VAE仍重新训练。
bash stch_amp/run.sh --experiment experiment_XX \
  --predictor-run external/models/internal_predictors/experiment_best
# 只读预检，不启动训练或写入实验输出。
bash stch_amp/run.sh --experiment experiment_XX --dry-run
# 从已提交的迭代状态恢复，使用该实验保存的配置与种子。
bash stch_amp/run.sh --experiment experiment_XX --resume
```

`experiment_XX` 替换为新的实验名；也可省略 `--experiment` 自动分配编号。
默认主种子为1688，`--seed` 可覆盖。每轮收集10000条合规候选，按原有规则选取2000条反馈并更新VAE；
保留STCH引导、多样性约束、固定监测与停止条件。默认重新训练的预测器采用02相同的训练配置。
最佳轮次是在合格轮次中固定样本STCH损失最低者，不固定为第24轮，外部预测器不参与选择。

MIC目标使用三种菌保守`log10(MIC)`预测（均值加不确定性）的平滑最差值`m`，
`F1 = (m - mic_reference_log10 + MIC分布外惩罚) / mic_scale`。
MIC不使用softplus或截断；10 μM仅用于达标统计，继续降低MIC始终改善其自身目标。
HC50保留以100 μM为目标的softplus损失，超过目标后推动力逐渐减弱。
实验开始时，仅用现有隔离规则允许的验证序列校准：MIC尺度为`max(IQR(m), 0.1)`，
参考点为`min(m) - mic_scale`；HC50尺度沿用保守`log10(HC50)`的验证集IQR。
参考点和尺度随`intermediate/objective_calibration.json`保存，整次实验及恢复期间冻结；
归一化后STCH仍使用`(0, 0)`，候选优于参考点时允许F1为负。
STCH温度、五组偏好、更新门槛和停止条件保持原值。新目标需使用新实验目录，
可复用已有预测器权重，但不混用旧目标的缓存或直接比较两种目标的STCH分数。

迭代结束后不再额外活性微调或重新采样。`generation/final_candidates.csv` 是最佳轮次
`intermediate/cycles/cycle_NNN/candidates_10000.csv` 的完整副本，两者SHA256一致；
`final_candidates.fasta` 保持相同序列和顺序。`best_checkpoint.json`、`final_candidates.json`
及 `run_summary.json` 记录来源、模型权重轮次、候选数量与哈希。
没有合格最佳轮次或候选不完整时明确失败，不回退到最后一轮或补采样。

02内部预测器保存在 `external/models/internal_predictors/experiment_best/`，包含六个模型、
第3轮LoRA适配器、必要元数据、支持集、划分清单和配置；`manifest.json` 记录来源及哈希。
加载不依赖02实验目录，仍依赖项目共享的 `external/esampmic/prot_t5_xl_half_uniref50_enc/`
和 `mic_hc50` 环境。指定 `--predictor-run` 后校验失败即报错，不自动重训。
该模型目录由项目的 `external/` 忽略规则管理，备份项目时需同时保留这些资产。

训练后在 `mic_hc50` 环境执行 `python -m analysis.stch_eval --config XX-final`，
评估正式交付的同一批10000条序列，使用现有图4绘图工具分析结果。
内部预测值与外评结果分开保存。详细命令与历史实验兼容规则见 [analysis/README.md](analysis/README.md)。
旧额外微调与采样功能仍可单独调用，不属于默认流程。
