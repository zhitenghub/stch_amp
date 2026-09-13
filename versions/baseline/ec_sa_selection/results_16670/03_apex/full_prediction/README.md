# APEX完整1,476条预测

这是第3步的完整预测子目录，输入为上一级 `input.csv`，包含合成风险预筛未触发规则的全部1,476条序列。

使用固定APEX 1.1的8个成员模型；各成员转换成MIC（μM）后取算术平均。本目录不执行候选淘汰。

| 文件 | 数量与用途 |
| --- | --- |
| predictions.csv | 1,476条序列的11菌株集成均值 |
| member_predictions.csv | 11,808行，即1,476条×8成员；每行含11菌株MIC |
| summary.csv | 11个菌株各自的分布与阈值统计；阈值统计不作为筛选门槛 |
| run.json | 模型版本、资产哈希、运行设备、批大小、转换方式与完成状态 |

本目录为 `ec_sa_selection/results_16670/03_apex/full_prediction/`。
上一级 `../predictions.csv` 是供后续步骤读取的同批1,476条集成结果。
