> 当前流程不训练、不加载、不调用 CNN 审计模型；最终结果为主预测器筛选后的 `generation/selected_candidates.csv`。支持通过 `CUDA_VISIBLE_DEVICES=0,1,2,3` 使用四卡训练与潜空间优化。

> 当前配置：性质预测器不再进行 AMPSphere 无监督预训练，MIC／HC50 从随机初始化直接进行监督训练；生成器回放已切换为 UniRef 原始 CSV（按标准氨基酸、1–40 aa 筛选）。旧 AMPSphere CSV 和预训练配置已归档到 `backup/ampsphere_property_pretraining_20260917/`。下文涉及旧来源的描述仅供历史参考。

# STCH-AMP

本项目以 Transformer-VAE 生成短抗菌肽，并通过 MIC 与 HC50 的平滑 Tchebycheff（STCH）目标在潜空间中定向优化。根目录即为原 `baseline` 方案；历史的 APEX 代码和生成后筛选流程已移入 `backup/`，不再作为当前入口。

## 目录

| 路径 | 用途 |
| --- | --- |
| `stch_amp/` | 唯一的 Python 源码包：VAE、潜空间 STCH、内部 MIC/HC50 预测器、训练和验证代码。 |
| `outputs/experiment_16/` | 已完成实验的预训练模型、逐轮 VAE 更新、候选序列及生成记录。 |
| `analysis/` | 结果、讨论、图表、比较分析与手稿。 |
| `records/` | 历史配置、模型指纹、训练元数据与环境记录。 |
| `data/` | 预训练、MIC、HC50 与参考 AMP 数据。 |
| `external/` | 外部评价器及其冻结资源；不参与当前生成器的梯度优化。 |
| `backup/` | 历史代码、旧筛选流程、APEX 预测器和整理前说明，仅供追溯。 |
| `run_generation.sh` | 当前方案的统一入口：校验源码，或从预训练开始训练三菌种 MIC、HC50 和生成器。 |

## 当前生成器

当前 MIC 回归器融合 Transformer 序列表征、三菌种嵌入和 27 维可微理化特征。
理化特征仅使用 MIC 训练集的唯一序列拟合均值与方差（方差下限 1e-6），
标准化层随模型保存，统计量及特征顺序写入 `mic_metadata.json`。
该分支固定启用，没有消融开关；旧模型权重不会自动获得新分支，需重新训练 MIC 模型。

内层固定 Decoder 与内部性质预测器，只优化潜变量。MIC 与 HC50 两目标使用五套偏好权重：`(0.20,0.80)`、`(0.35,0.65)`、`(0.50,0.50)`、`(0.65,0.35)`、`(0.80,0.20)`；每次潜空间优化最多 50 步，并按下文规则早停。外循环用当前候选和原始肽回放更新 VAE。

反馈候选默认在 1–40 aa 范围内统一筛选，不再按 11–20、21–30、31–40 aa 分配 60%／30%／10% 名额；当前反馈候选保留序列硬条件、多样性及全局组成簇上限。日志记录合格候选和入选候选的逐长度分布，不用该分布分配名额。`vae_update.feedback_length_bands` 缺省或为空列表时禁用长度配额；显式指定旧分段仅用于复现旧配置。

内部性质预测器是 3 个 MIC 模型与 3 个 HC50 模型的可微集成。新训练的 MIC 模型仅覆盖大肠杆菌（Escherichia coli）、金黄色葡萄球菌（Staphylococcus aureus）、铜绿假单胞菌（Pseudomonas aeruginosa），菌种编号按此顺序为 0、1、2；每个集成成员都预测这三种菌，并非每个成员对应一种菌。HC50 集成用于约束溶血风险。当前流程已停用独立 CNN 审计，MIC／HC50 主预测器仍参与潜变量梯度。

`stch_amp/configs/property_model.json` 中的 `data.species` 决定训练菌种，`aggregation.objective_species` 决定生成优化目标，两者均已设为上述三种菌。训练加载器从现有完整 `mic.csv` 中筛选对应记录，不改写原始数据表。模型保留实际长度输入，用于屏蔽填充位置；MIC 聚合仍为 `0.7 × mean(log10 MIC) + 0.3 × max(log10 MIC)`，并保留原有不确定性、HC50 与五套 STCH 偏好设置。

此修改需要重新训练 MIC 模型，现有九菌种权重不会自动变成三菌种权重。完整训练流程会在新实验目录中生成模型、菌种顺序、归一化参数及支持域文件；HC50 的结构和训练配置不变，但完整流程仍会训练 HC50 集成。

历史 `experiment_16` 使用九菌种 MIC 模型，共运行 20 轮，累计候选池为 16,670 条；原内部预测与审计流程最终保留 2,460 条候选。历史模型按自身元数据读取菌种顺序，结果保持不变。预测结果不能替代湿实验。

## 校验与重跑

仅校验当前源码和共享资产：

```bash
bash run_generation.sh --check
```

从预训练开始运行当前三菌种 MIC、HC50 与生成器流程：

```bash
conda activate iter
CUDA_VISIBLE_DEVICES=0,1,2,3 bash stch_amp/run.sh --experiment experiment_01
```

不训练、仅查看将运行的阶段：

```bash
conda activate iter
CUDA_VISIBLE_DEVICES=0,1,2,3 bash stch_amp/run.sh --experiment experiment_01 --dry-run
```

去掉 `--dry-run` 会实际训练与生成。已有非空实验目录不会被覆盖。

四卡运行方式：VAE 预训练与每轮微调使用同步数据并行；3 个 MIC 和 3 个 HC50 模型作为独立进程调度到可见 GPU，每卡最多一个训练任务，空闲卡接下一任务。各模型的训练日志位于 `training/properties/{mic,hc50}_worker_seed_*.log`。潜空间优化每批 256 条，按 64 条分片，完整批次由四卡并行处理。批量配置保持全局含义，不自动扩大四倍；预训练全局批量须能被卡数整除。

VAE 预训练的全局批量为 8192，四卡各处理 2048 条。配置在启动时读取，修改后需下次启动才生效。此批量依据此前 4096 批量的显存余量调整，尚未测量其加速比；学习率、训练轮数及早停条件保持不变。

模型任务收尾、CPU 数据处理、保存及评估期间可能有卡空闲，不保证始终满载或四倍加速。多卡随机数及浮点归约、潜空间分片级早停可能使结果与单卡不同。

当前反馈微调设置 `vae_update.fixed_feedback_count=1000`：每轮使用恰好 1,000 条不同的当前生成候选和 1,000 条不放回抽取的回放序列，不加入历史候选。回放来自 UniRef 池，排除与当前候选重叠的序列；另外留出 200 条验证序列，不占用 2,000 条训练名额。候选不足或回放不足时明确报错，不重复凑数。固定数量模式优先于比例与最小训练量设置；未设置时保留旧比例模式。

当前每批生成 512 条，潜空间优化分片为 128 条，四张可见 GPU 各处理一个分片。
每轮先累计至少 2,000 条基础合规、精确去重的候选，再按五组偏好的 STCH 分数组内排序，
优先各选 200 条，缺额从其他组补充，总计选取 1,000 条反馈肽。
若多样性和组成簇规则导致不足 1,000 条，继续生成，每新增 4 批重新筛选一次；
达到 20,000 条原始提案预算时，如已满足 2,000 条合规候选门槛，额外执行最后一次筛选。
若预算耗尽仍未达到门槛，不从不足 2,000 条的池中选反馈；不会重复凑数或放宽规则。
配置为 `generation.min_feasible_before_selection=2000` 和
`generation.feedback_selection_interval_batches=4`；每轮记录实际筛选批次。
不设置长度比例配额；反馈不使用 MIC、HC50、不确定性或 OOD 的硬阈值，稳健目标惩罚保留。

生成器 VAE 当前仅使用 `data/pretraining/uniref-cropped.csv` 预训练，训练加载时筛选 1–40 aa、20 种标准氨基酸并精确去重，共 3,542,649 条序列。旧 `short_peptides.csv` 混合数据保留供历史追溯，不再作为生成器预训练输入。性质预测器不再进行无监督预训练；迭代回放也使用同一 UniRef CSV。更换数据后需重新预训练生成器，历史权重不会自动更新。

旧混合预训练数据、构建代码及切换前入口快照归档于 `backup/pretraining_uniref_ampsphere_20260917/`。当前 data 阶段仅校验已有 UniRef 预训练／回放输入，不再构建混合预训练库。

### 内周期潜空间优化的停止规则

每个计算分片以平均总损失（STCH 性质损失 + 位移惩罚）逐步检查收敛。
配置中 `tchebycheff.steps=50` 表示最大更新步数，`min_steps=10`，
`patience=5`，`min_relative_improvement=0.001`。
每次 Adam 更新和位移投影后评估损失；相对前一步之前的历史最低损失
改善至少 0.1% 才清零停滞计数。达到最少步数后，连续五步改善不足就停止。
任何更低损失都会保存，包括未达到 0.1% 的小幅改善；返回包括初始点在内
总损失最低的潜变量。模型参数保持冻结。

各批的 latent_guidance.json 中记录实际步数、停止原因、最佳步数与损失；
多卡分片的具体结果位于 shards 中。final_loss 是末次评估损失，
best_loss 对应返回的潜变量。该规则属于分片级早停，不是逐条序列独立早停。

内周期若遇到缺失/非有限梯度或非有限损失，会标记失败并返回原始潜变量；
任一多卡分片失败时整批回退。正常早停仍返回历史最佳潜变量。

外周期在能收集完整反馈集（满足现有序列、多样性和组成簇规则）的模型中，
按固定监测 STCH 损失保存 `generation/best_checkpoint.json`。
分数绑定本轮微调前的模型；最终 summary 的 final_encoder/final_decoder 指向
最佳检查点，last_active_encoder/last_active_decoder 保留最后活跃模型路径。
没有合格检查点时明确记录该状态，使用最后活跃模型；全部轮次候选仍保留。
模型权重直接引用原路径，无需复制。当前不执行 CNN 审计，多样性趋势尚未设置额外淘汰阈值。

### 每轮反馈与最终筛选

每轮仅选择 `update_candidates.csv` 用于 VAE 微调，保持五组偏好配额和现有反馈规则。
`basic_candidates.csv` 保存该轮全部基础合格、去重后的候选；不执行每轮严格性质筛选或 CNN 审计。
全轮基础合格候选跨轮去重后写入 `generation/all_candidates.csv` 和 FASTA。
外循环停止判断的候选数量条件现在基于基础合格档案，而非严格性质筛选结果。

迭代结束后一次性执行现有性质阈值、STCH 偏好排序和全局多样性选择，
结果为 `generation/selected_candidates.csv`（沿用 target_selected=1000 的选择上限）。
当前不再执行 CNN 审计，不产生 `selected_candidates_audited.csv` 或双模型达标的 `final_candidates.csv`。
`selected_candidates.csv` 是当前最终输出；全部基础候选始终保留以供后续重筛。
历史实验的 CNN 文件和原有 CNN 实现仍保留供追溯，不参与当前训练与生成。
旧版共享脚本快照保存在 `backup/deferred_candidate_selection_20260917/`。
