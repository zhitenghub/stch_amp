# 本次筛选结果导航

本次从每轮迭代保留、累计得到的16,670条候选开始。按顺序进入以下六个步骤，各文件夹README说明具体方法和文件。

| 步骤 | 输入数量 | 进入下一步或优先名单数量 | 说明 |
| --- | ---: | ---: | --- |
| [01_input](01_input/README.md) | 16,670 | 14,524 | 合法性检查、去重及10–30 aa长度限制 |
| [02_synthesis](02_synthesis/README.md) | 14,524 | 1,476 | 未触发合成风险规则者优先推进；13,048条另存待审查 |
| [03_apex](03_apex/README.md) | 1,476 | 1,476 | 将全部1,476条作为同一批次重新预测；不按MIC阈值淘汰 |
| [04_stch](04_stch/README.md) | 1,476 | 1,476 | 两菌种最高MIC作等权STCH排序，无Pareto硬过滤 |
| [05_diversity](05_diversity/README.md) | 1,476 | 1,476 | NED≤0.20判为与已有代表近似，本次无合并 |
| [06_shortlist](06_shortlist/README.md) | 1,476 | 30 | 优先30条，其余1,446条为备选 |

最终查看 `06_shortlist/selected_30.csv`，所有MIC均为APEX预测值，单位μM。
`run.json`保存本次流程参数、各步计数与文件哈希；`validation.json`保存完成后的核验结果。
本次结果对应当前参数，README不是另一轮计算结果。代码入口为 `../run_pipeline.py`。
