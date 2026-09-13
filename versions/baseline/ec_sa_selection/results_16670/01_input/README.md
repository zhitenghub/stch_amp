# 第1步：候选节点、合法性检查与去重

## 在做什么

读取项目 `outputs/experiment_16/generation/all_candidates.csv`：每轮迭代最终保留候选的累计集合，共16,670条。
不应用该节点之后的内部MIC、HC50或独立审计模型终审条件。

## 方法与数量

1. 检查序列非空，仅含20种标准大写氨基酸字符，并核对声明长度与实际长度。
2. 按完全相同的序列去重，保留原始行和生成轮次的对应关系。
3. 筛选长度10–30 aa（包括10和30），范围外序列另存。

| 项目 | 数量 |
| --- | ---: |
| 原始候选 | 16,670 |
| 非法序列或长度记录错误 | 0 |
| 去除重复记录 | 0 |
| 合法唯一候选 | 16,670 |
| 长度10–30 aa，进入下一步 | 14,524 |
| 长度范围外，暂不推进 | 2,146 |

## 文件保存位置

所有文件位于本文件夹 `ec_sa_selection/results_16670/01_input/`。

| 文件 | 内容 |
| --- | --- |
| candidates.csv / candidates.fasta | 完整16,670条合法唯一候选节点，尚未限制10–30 aa |
| length_eligible.csv | 14,524条长度符合要求的序列，供第2步使用 |
| outside_length_range.csv | 2,146条长度范围外序列 |
| invalid_rows.csv | 非法记录及原因；本次只有表头 |
| provenance.csv | candidate_id对应candidates.csv的1起始数据行序号，记录源文件行号、source_cycle |
| run.json | 原始文件路径、哈希、合法性与去重计数 |

代码：`../../prepare_candidates.py`负责节点准备；`../../run_pipeline.py`负责长度筛选。
下一步：[合成风险预筛](../02_synthesis/README.md)。
