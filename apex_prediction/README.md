# APEX 1.1 预测适配器

本目录供 [原方案生成后筛选](../versions/baseline/ec_sa_selection/README.md) 和 [APEX 外循环反馈版本](../versions/apex_feedback/README.md) 共用。本适配器只预测 MIC；反馈排序和 VAE 微调由新版本负责。

| 文件或目录 | 用途 |
| --- | --- |
| `run.py` | 输入检查、固定权重加载及 MIC 推理 |
| `synthesis_screen.py` | 合成风险规则和标注 |
| `upstream/` | 已准备的官方代码及模型资产，本地保留 |
| `requirements.txt` | 专用环境依赖 |

当前主入口是项目根目录的 `versions/baseline/ec_sa_selection/run_pipeline.py`，使用已有 `apex11` 环境。流程从 16,670 条候选池序列出发，对合成风险预筛未触发规则的 1,476 条序列预测；预测结果在 `versions/baseline/ec_sa_selection/results_16670/03_apex/`，最终优先名单在 `06_shortlist/`。

## 单独调用

适配器仍保留历史默认输入，因此单独调用必须显式传入当前输入路径和新的输出路径。只检查输入：

```bash
conda activate apex11
python -B apex_prediction/run.py \
  --input versions/baseline/ec_sa_selection/results_16670/03_apex/input.csv \
  --expected-count 1476 --check-input
```

重新预测时，去掉 `--check-input`，增加 `--output <新的输出目录>`，并按设备指定 `--device cuda:0 --batch-size 128`。不应覆盖现有预测结果。

沿用官方编码与 8 个模型：逐成员将输出转换为 `10 ** (6 - output)` μM，再计算算术平均，得到 11 个菌株的预测 MIC；保留成员结果用于核查。预测值不是湿实验测定值。

旧 2,460 条预测、202 条筛选及小批量验证结果已迁入 `backup/project_cleanup_20260912/files/apex_prediction/results/`。迁移前完整说明保存在该备份的 `docs/apex_prediction/README.md`，不再作为当前操作指南。
