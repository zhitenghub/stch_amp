# 大肠杆菌＋金黄色葡萄球菌候选筛选

本目录已整体迁入 `versions/baseline/ec_sa_selection/`，属于原生成方案的生成后筛选阶段。根目录旧链接已移除，以下命令从项目根目录通过新路径执行。候选直接读取同一基线下的 `outputs/experiment_16/`；APEX 工具继续共享项目根目录的 `apex_prediction/`。本次仅迁移和调整路径，现有结果、参数及历史运行记录保持原内容，新反馈方案尚未实施。

起点固定为 `versions/baseline/outputs/experiment_16/generation/all_candidates.csv` 中每轮最终进入候选池、累计16,670条的序列。
不再应用其后的内部MIC/HC50或独立审计模型终审；不读取旧2,460条作为准入集合。
生成迭代本身及每轮选择仍是原生成方法的一部分。

## 一次运行全部步骤

在项目根目录、已有 `apex11` 环境运行：

```bash
python -B versions/baseline/ec_sa_selection/run_pipeline.py
```

默认长度10–30 aa，优先导出30条；所有符合条件的代表及备选顺序保留，不把30视为整个候选池数量。
输出目录已存在时拒绝覆盖；用 `--output NEW_DIRECTORY` 指定新目录。
可修改 `--budget 10`、`--budget 20`、`--mu 0.05`、`--ned-threshold 0.20`。

## 步骤与独立结果文件夹

默认结果位于 `results_16670/`：

| 文件夹 | 处理与主要文件 |
| --- | --- |
| 01_input | 合法性与精确去重；`candidates.csv`为完整节点；`length_eligible.csv`为10–30 aa候选；`outside_length_range.csv`记录范围外序列；`provenance.csv`对应原始行和轮次 |
| 02_synthesis | `all_review.csv`保存所有长度合格候选的风险标记；`needs_review.csv`保留需要合成方审查的序列 |
| 03_apex | `input.csv`为本次1,476条评价序列；`predictions.csv`为11株MIC；`full_prediction/`保存完整批次及8成员原始值 |
| 04_stch | `all_ranked.csv`为两菌种STCH完整排名；`run.json`保存归一化、权重及参数敏感性 |
| 05_diversity | `review.csv`记录保留或被更高排名代表覆盖的原因；`diverse_ranked.csv`保留所有代表的优先顺序 |
| 06_shortlist | `selected_30.csv/.fasta`为优先30条；`reserves.csv`为其余代表备选 |

若符合条件的代表不足预算，按实际数量输出，记录shortfall，不自动放宽规则。所有MIC均为预测值，单位μM。
汇总表只保留10列：原STCH排名、序列、分数、2个菌种最高MIC、5个具体菌株MIC。多样性原因另表展示。

## 合成风险预筛

复用原 `apex_prediction/synthesis_screen.py` 的规则：长度>30、AVILMFWY占比>50%、连续疏水残基≥3、5残基窗口内同一残基≥3、含Cys。
M/W仅提示，不自动拦截。默认 `--synthesis-scope unflagged`：未触发规则者先预测，其他序列保留供审查，不声称无法合成。
如合成方认可需要审查的序列，可明确使用 `--synthesis-scope all-valid` 扩大评价范围并另存结果。
化学形式、末端修饰、纯度及溶解要求仍需合成方确认。

## APEX预测

1,476条序列作为一个完整批次调用现有固定版本APEX适配器，不复用或拼接历史202条结果。
8个成员分别预测，转换为 `10**(6-output)` μM后算术平均。保留成员结果和11株集成输出供追溯。
无需新建环境或下载权重。只用 `python -B` 运行，以免改动受哈希保护的官方文件。

## STCH与多样性

目标1：大肠杆菌ATCC 11775、AIC221、AIC222预测MIC最大值。
目标2：金黄色葡萄球菌ATCC 12600和ATCC BAA-1556（MRSA）预测MIC最大值。
所有输入候选的两个目标共用log10最小/最大范围归一化；两菌种等权0.5、理想点0、μ=0.05。
评分：`μ * logsumexp(0.5 * normalized_log10_MIC / μ)`，越低越好。同分按输入顺序。
不使用HC50，不使用其他菌种排序，不做Pareto硬过滤。换候选池后分数不能跨批直接比较。

STCH排序后按顺序挑代表，若与已保留代表的 `Levenshtein编辑距离/max(两序列长度) ≤ 0.20`，暂缓该序列并记录匹配代表；否则保留。
这是可审计的贪心去冗余，不保证全局最优，也不等同于比对序列identity。阈值是可调工程选择。
多样性不改变MIC或STCH分数。最后从代表顺序取预算数量，其他代表进入备选。

## 代码与验证

- `prepare_candidates.py`：独立准备候选节点。
- `select_candidates.py`：独立对保存的APEX值排序。
- `run_pipeline.py`：按顺序接通各步，复用上游合成与APEX模块。
- `test_pipeline.py`：无需网络的输入边界、目标方向和多样性行为测试。

```bash
python -B versions/baseline/ec_sa_selection/test_pipeline.py
```

使用标准库unittest，无新增依赖。运行完成以根目录 `run.json` 的 `status: complete` 为准。
