> 当前流程不训练、不加载、不调用 CNN 审计模型。正常早停后，流程从最佳已接受检查点收集 10,000 条合规候选至 `generation/final_harvest/`，不自动指定湿实验名单。支持通过 `CUDA_VISIBLE_DEVICES=0,1,2,3` 使用四卡训练与潜空间优化。

> 当前迭代反馈为 2,000 条生成肽：本轮高性能目标 1,000 条、历史高性能目标 1,000 条，按下文规则补缺。迭代更新不使用 UniRef 回放；UniRef 仍用于初始 VAE 预训练。旧 AMPSphere CSV 和预训练配置已归档到 `backup/ampsphere_property_pretraining_20260917/`。下文涉及旧来源的描述仅供历史参考。

# STCH-AMP

## 当前正式策略与参考结果

当前正式参考为 `outputs/experiment_00/`。它使用三菌种 MIC、HemoPI2 HC50、
五组 STCH 偏好、每轮 10,000 条合规候选池和 4,000 个固定潜变量监测集。
该运行完成 29 个外循环，采纳 19 次 VAE 更新，并在连续 5 次未改善后正常早停。

`experiment_00` 与 `experiment_06` 使用同一迭代生成轨迹和最佳已接受检查点；
`experiment_00` 的区别仅是将停止后的最终扩展采样由 5,000 条增加为 10,000 条。
因此，前者是当前用于后续湿实验筛选的主候选库，而不是一次额外的模型训练。

最终 10,000 条候选均通过基础序列规则并精确去重；预测 MIC 中位数为
EC 14.6 μM、SA 21.9 μM、PA 21.4 μM，预测 HC50 中位数为 111.3 μM。
其中 477 条满足三菌种 MIC 均不高于 10 μM 且 HC50 不低于 100 μM；
67 条进一步满足三菌种逐菌种稳健 MIC 和稳健 HC50 条件。
这些均为内部预测结果，用于确定审查优先级，不能替代湿实验。

HC50 数据策略统一命名为 **HemoPI2**：只使用 HemoPI2 的连续 HC50 标签。
官方 `cross_val_dataset.csv` 用于按序列相似性分组划分训练/验证集（目标比例 85%/15%）；
`independent_dataset.csv` 仅作独立测试，不参与归一化、早停或集成自助采样。
取消 QMAP HC50 标签、跨来源校准及来源加权；MIC 仍使用 QMAP/DBAASP 的三菌种数据。
HC50 保持可微 Transformer + 理化特征回归结构、3 个集成成员和原有 STCH 接口。
旧混合标签与对照实验归档至 `backup/hc50_qmap_retired_20260918_105656/`。
现有已训练权重不会因修改配置而改变；新数据策略在下一次性质预测器训练时生效。

本项目以 Transformer-VAE 生成短抗菌肽，并通过 MIC 与 HC50 的平滑 Tchebycheff（STCH）目标在潜空间中定向优化。根目录即为原 `baseline` 方案；历史的 APEX 代码和生成后筛选流程已移入 `backup/`，不再作为当前入口。

## 目录

| 路径 | 用途 |
| --- | --- |
| `stch_amp/` | 唯一的 Python 源码包：VAE、潜空间 STCH、内部 MIC/HC50 预测器、训练和验证代码。 |
| `outputs/experiment_00/` | 当前正式参考：最佳生成器的 10,000 条最终合规候选、逐轮 VAE 更新和完整运行记录。 |
| `outputs/experiment_05/`、`outputs/experiment_06/` | 当前方案的较早或同轨迹参考运行；其中 experiment_06 与 experiment_00 使用相同最佳生成器。 |
| `outputs/experiment_16/` | 九菌种 MIC、CNN 审计和旧筛选逻辑下的历史运行，仅供追溯，不作为当前主候选库。 |
| `analysis/` | 结果、讨论、图表、比较分析与手稿。 |
| `records/` | 历史配置、模型指纹、训练元数据与环境记录。 |
| `data/` | 预训练、MIC、HC50 与参考 AMP 数据。 |
| `external/` | 外部评价器及其冻结资源；不参与当前生成器的梯度优化。 |
| `backup/` | 历史代码、旧筛选流程、APEX 预测器和整理前说明，仅供追溯。 |
| `stch_amp/run.sh` | 当前方案的运行入口：从预训练开始训练三菌种 MIC、HC50 和生成器。旧的 `run_generation.sh` 已移至 `backup/`，仅供追溯。 |

## 实测活性改进与外部比较

当前保留原实测 MIC／HC50 回归预测器、STCH 潜空间优化和反馈迭代接口。主入口在迭代结束后自动执行实测活性微调，并评价冻结权重的万条输出。
生成器改进入口为 `analysis/stch_activity_objective_pilot.py`，配置为
`stch_amp/configs/measured_activity.json`，保留以下入口：

- `measured_activity_pipeline`：主入口自动调用，从本次实验最佳权重微调，并进行冻结万条外部验收。
- `measured_activity_generator`：从 experiment_05 冻结权重出发，对实测高活性 AMP 与普通 AMP 进行平衡微调，并评价全部配对输出。
- `measured_activity_tradeoff`：保留温和微调对照，用于检验活性与安全性的取舍。
- `activity_charge_full_batch`：不训练，复用已保存的第6轮活性微调权重；50% 全局与50%局部采样，按其余基础规则收集万条输出。净电荷>8只记录，不按外部预测挑选。

esAMPMIC 与 HemoPI2 仅用于外部预测验收。当前源码已移除学生训练、软桥接、特征蒸馏及旧诊断试验入口。
历史数据、权重、报告以及清理前源码保存在 `outputs/`，不作为当前训练分支。
新配置保存外部评分资产和缓存来源，当前运行不依赖旧试验配置。

重新生成并评价现有改进权重的万条输出：

```bash
conda run --no-capture-output -n iter python -m analysis.stch_activity_objective_pilot \
  --trial activity_charge_full_batch --stage all --final-seed 194297 \
  --output-dir outputs/stch_activity_charge_full_10000_clean_20261007
```

同一种子用于检查代码清理后的复现；若检查新种子的稳定性，应预先固定其他种子并使用独立输出目录。
整批通过条件仍为：三菌 MIC 中位数均优于各自最佳第三方，HC50 中位数≥100 µM，联合达标率与唯一率不低于基线。
既有万条结果已改善 EC／PA，但 SA 与 HC50 尚未同时达到目标，清理代码不代表性能验收通过。

如需重跑实测活性微调小试，使用 `--trial measured_activity_generator --stage all`，
并指定新输出目录；它会重训两个对照组。万条分支默认仍使用已记录的第6轮权重，不会自动选用新训练权重。
`stch_amp/run.sh` 已将实测活性微调接入主流程：预训练→实测回归训练→STCH反馈迭代→从本次最佳权重进行实测活性微调→冻结万条采样→外部验收。
代码及缓存签名已变化，不应使用清理后的入口继续写入旧试验目录。

主流程新增阶段可独立执行：

```bash
conda run --no-capture-output -n iter python -m analysis.stch_activity_objective_pilot \
  --trial measured_activity_pipeline --stage all --experiment-dir outputs/experiment_NN
```

该阶段读取指定实验自身的训练划分、最佳迭代权重和反馈中心。排除MIC／HC50留出家族后，末端微调现采用100%实测高活性序列，每轮4000次曝光，按三菌与家族平衡采样；不加入普通AMP训练曝光，原训练/验证划分保留。比例由measured_activity.json中的experiment.activity_fraction控制。小学习率微调6轮，保存第1／3／6轮权重，预先固定第6轮用于整批外部验收，不按外部分数逐条挑选，也不在微调后继续反馈更新。

微调前后记录在 `training/measured_activity/before_fine_tuning.json` 和 `after_fine_tuning.json`；万条结果位于 `analysis/measured_activity/full_10000/`。验收结论位于 `analysis/measured_activity/acceptance.json`，只有通过才写入 `generation/measured_activity_checkpoint.json`。原迭代最佳检查点保留；流程完成不等于性能门槛通过。新阶段默认启用，不再需要另行运行历史微调小试。

## 当前生成器

生成阶段加速（2026-09-18）：每个设备的潜空间优化副本复用 TensorFlow
前向评价与梯度计算图，批大小变化不重复建图。每批仍使用新建的 Adam，
每一步检查早停与非有限梯度，保留最佳潜变量和异常整批回退。最佳潜变量
保存在设备上，每步诊断数值合并传回 CPU。Adam 更新仍采用原 Keras 实现，
不改变损失函数、精度、生成预算或多样性阈值。多样性 BK-tree 改用
`rapidfuzz==3.14.0` 的精确 Levenshtein 距离，并去除同一对序列的重复计算。

每轮 `candidate_collection.json` 现在逐批保存生成／潜空间引导、原始序列预测、
优化后序列预测、反馈筛选及批次总耗时（秒），并记录缓存命中、候选数量和
解码吞吐量；`complete: false` 表示该轮尚在收集。轮末 `summary.json` 记录
总耗时和 VAE 更新耗时，`vae_update_result.json` 同时包含 `elapsed_seconds`。
缓存未命中数量包含基础条件不合格的序列，不等同于实际送入性质模型的数量。

验证使用 `experiment_01` 已训练模型进行独立 CPU 小批次测试（4 条、3 步）：
原执行耗时 6.09 秒，图模式首次含建图 19.01 秒，复用后 0.52 秒；潜变量
最大绝对差为 7.75e-7，最佳损失一致。对 300 条已生成序列做相同多样性检查，
Python 距离实现 5.30 秒、编译距离实现 0.039 秒，结果相同。这些是局部测试，
不能推算四卡整轮加速倍数；首次建图有额外开销，应根据新日志评估完整运行。
代码修改不会自动更新已经启动的 Python 进程，下次启动生成流程时生效。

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

四卡运行方式：VAE 预训练与每轮微调使用同步数据并行；3 个 MIC 和 3 个 HC50 模型作为独立进程调度到可见 GPU，每卡最多一个训练任务，空闲卡接下一任务。各模型的训练日志位于 `training/properties/{mic,hc50}_worker_seed_*.log`。潜空间优化每批 1,024 条，按 256 条分片，4 个分片分配到四张 GPU，每卡处理一个分片。批量配置保持全局含义，不自动扩大四倍；预训练全局批量须能被卡数整除。

默认完整运行从头训练 VAE、MIC 和 HC50，不依赖历史实验权重。MIC 模型保持原有结构，但现在不执行 QMAP 预训练、也不加载 QMAP 权重；三个成员分别从随机权重开始，使用 esAMPMIC 实验 MIC 标签训练，性质归一化仅由训练集拟合。HC50 仍从随机初始化训练，生成与反馈设置不变。运行脚本仍保留历史 QMAP 数据准备及输入校验，但 QMAP 标签不参与本次 MIC 模型训练。重新运行须使用新的实验输出目录。

VAE 微调全局批量为 256，四卡完整批次每卡处理 64 条；末批可能较小。批量增大后，在训练样本数和 epoch 数不变时，每轮参数更新次数会减少。当前尚未实测此配置的加速比和微调效果；配置在下次启动时生效。

VAE 预训练的全局批量为 8192，四卡各处理 2048 条。配置在启动时读取，修改后需下次启动才生效。四层模型配合此批量的显存峰值与加速比尚未实测；预训练学习率保持 0.0003。
预训练现使用 4 层编码器、4 层解码器，模型宽度和潜变量均为 64，KL 权重为 0.01。最多训练 200 epoch，前 15 epoch 不启用停滞早停，第 16 epoch 起以验证损失监测，patience=8、min_delta=0.0005。最终恢复全程最低验证损失的权重（包括前 15 轮；微小改善也可更新最佳权重）。200 是上限，不要求跑满；数值异常仍可提前终止。微调 KL 权重仍为 0.05。四层模型需重新预训练，历史两层检查点不会自动升级。

模型任务收尾、CPU 数据处理、保存及评估期间可能有卡空闲，不保证始终满载或四倍加速。多卡随机数及浮点归约、潜空间分片级早停可能使结果与单卡不同。

微调后的多样性/新颖性诊断使用 RapidFuzz 精确 Levenshtein 距离，仍除以两条序列的最大长度；指标定义、比较对象和样本数不变。
每轮 `vae_update/update_metadata.json` 的 `metrics.timing_seconds` 记录数据准备、模型和优化器初始化、训练总耗时、首个训练步、后续训练步、验证、生成诊断及模型保存耗时。
训练步在读取损失张量后计时，包含同步等待；首步可能包含建图，不能直接等同于纯建图时间。
`training_function_trace_count` 记录训练函数跟踪次数，`training_step_count` 记录更新步数。`training_graph_reused` 标记是否复用了前轮训练图。这些指标也随更新结果写入轮次汇总。
潜空间指导的 Worker 和计算图在本次运行内跨轮复用，每轮同步已采纳的 Decoder 权重。VAE 微调同样复用训练图，但每轮从已采纳检查点同步编码器、解码器和随机状态，并清零 Adam 动量及步数；被拒绝更新不会成为下一轮的起点。动态批次签名覆盖完整批次、较小末批及空分片，无须为末批重新跟踪。
微调重参数采样使用由本轮种子、训练步和 GPU 编号决定的无状态正态噪声，保持分布及可复现性，但不保证与旧版随机轨迹逐值相同。指导分片从 128 增至 256 也会改变分片级早停结果。首次仍需建图，正式任务的总加速比和峰值显存需运行后测量；不以显存占满为目标。
TensorFlow 全局随机种子与确定性设置仅在生成进程启动时初始化；独立微调入口则在训练器首次使用时初始化。后续微调只重设 Python/NumPy 随机状态、更新本轮采样种子并恢复模型的 Dropout 状态，不再次调用 `tf.random.set_seed()`，避免清除 TensorFlow 执行缓存。Adam 每轮清零的规则不变。

当前反馈微调设置 `vae_update.generated_feedback_only=true`、`fixed_feedback_count=2000`：每轮训练使用恰好 2,000 条互不重复的生成肽，目标为 1,000 条本轮高性能、1,000 条历史高性能。历史池涵盖同次运行以前各轮的全部基础合规候选。达到每轮 50,000 条 proposal 上限后，本轮高性能不足由本轮排序补足；历史高性能不足优先由历史排序补足；历史总量仍不足（包括第 0 轮）才由本轮排序补足。三种稳健 MIC 均须 ≤10 µM 且稳健 HC50≥100 µM，另需满足不确定性和 OOD 门槛，才计作高性能。所有反馈肽共同接受去重、相似度和全组组成约束，数量不足不能重复凑数。

这 2,000 条都参与重建、KL 和性质引导；迭代更新的 UniRef 训练数为 0。UniRef 仍可用于初始 VAE 预训练。另从本轮剩余、此前未出现的合规生成候选中留出 200 条验证序列，不占训练名额；验证序列从本轮及以后各轮的反馈中排除。`update_candidates.csv` 保存完整训练反馈，`historical_update_candidates.csv` 是其中历史部分的审计副本，不能再次拼接训练。记录 `source_cycle`（首次生成轮）、`feedback_cycle`（本次反馈轮）、`feedback_source`、`feedback_selection_role`、`feedback_is_high_performance` 及此前使用次数；`vae_update/update_metadata.json` 保存实际训练和验证序列、历史/本轮数量及 UniRef 数量。历史序列可跨轮复用，但同轮仅使用一次。关闭 generated-only 模式时保留旧版 UniRef 回放实现以便复现。

MIC/HC50 使用固定尺度的 Softplus 目标。定义 `gap_MIC = robust_log10_MIC - log10(10)`、`gap_HC50 = log10(100) - robust_log10_HC50`，每项目标为 `0.2 * softplus(gap / scale / 0.2) + OOD_penalty / scale`。达到参考值后仍有逐渐减弱的改善梯度；10/100 μM 是优化参考值，不是新增的反馈准入门槛。预测值及不确定性算法不变。这里的 0.2 是性质目标平滑参数，与 STCH 平滑温度 0.1 独立。
生成前从各预测器的 `*_split_manifest.csv` 取去重后的 validation 序列，并排除任一 test 划分中出现的序列；仅使用合法、长度兼容的序列，不读取标签参与尺度计算。各自稳健 log10 预测的 IQR 为尺度，使用 `minimum_scale=0.1` 下限防止放大退化分布；下限触发会记录。训练集与验证集序列重叠、有效样本不足或非有限预测会报错。尺度只计算一次，内层指导、反馈排序、VAE 微调及固定监测均使用相同尺度，所有 GPU 共用。
`intermediate/objective_calibration.json` 保存尺度、分位数、去重序列、排除数量、模型与数据指纹；`resolved_config.json` 保存实际尺度，预测缓存也绑定尺度和校准来源。输出的 `mic_target_loss/hc50_target_loss` 为归一化后的 Softplus 值；原 `mic_ood_penalty/hc50_ood_penalty` 列仍保留原尺度供既有诊断阈值使用，仅在 F1/F2 内除以对应尺度。新旧 STCH 分数不可直接横向比较；历史结果不会自动重算。

当前配置启用排序校正器：生成进程先用本次训练的内部预测器重评 experiment_03 中 1,000 条固定配对序列，用已保存的 esAMPMIC/HemoPI2 分数拟合四个 ExtraTrees 回归器。接着对未参与拟合的 Iteration 21 的 200 条序列复核：四项 Spearman 相关性均须提高，且每项校正后前 20 条中的第三方阈值通过数不得减少；否则停止生成，并在 `intermediate/rank_correction_holdout.json` 留下结果。训练样本与方法、随机种子、文件哈希记录在 `intermediate/rank_correction_training.json`。

校正器只对已生成并完成内部预测的序列重新评分；潜空间梯度、固定样本监测和 VAE 更新采纳条件仍使用可微内部目标。每轮反馈求解和最终 10,000 条候选的 `tchebycheff_score` 使用校正后的连续目标；原内部排序值另存为 `internal_tchebycheff_score`，内部目标仍存于 `F1/F2`，校正目标存于 `rank_corrected_F1/F2`。所以新旧运行的 `tchebycheff_score` 不能直接作同一指标比较。由于 esAMPMIC/HemoPI2 分数已用于校正器拟合，再用这两套模型比较生成器时应明确说明它们同时提供训练信号和评价分数。

当前每批生成 1,024 条，潜空间优化分片为 256 条，四张可见 GPU 各处理一个分片。
每轮先累计至少 10,000 条基础合规候选；入池时与当前池及最近 3 轮反馈集比较，归一化编辑相似度必须小于 0.65。
单条新增上限为 R/K/W 比例 0.50、Trp 比例 0.15、电荷密度 0.40；电荷密度单独定义为 `(K+R-D-E)/L`，不含 H，原净电荷指标仍含 `0.1H`。
反馈选择在五组各 400 条和组成约束下最小化内部四目标分数，保留三种 MIC 与 HC50 各自的影响；某组不足不会借用其他组配额。
反馈集按总残基数计算 R/K/W ≤30%、Trp ≤5%；电荷密度中位数 ≤0.22；R/K/W >0.45、Trp >0.10 各最多 200 条。8 个参考组成簇中任一簇最多占 30%。这些限制作用于完整 2,000 条训练反馈。
实现使用已有 SciPy 整数约束求解器，每次求解最多 30 秒；预算耗尽时依次保留可行历史数量、本轮高性能数量、历史高性能数量，再排序。各次求解超时有可行解时复核约束后使用，后续优化超时可保留此前已验证的解。为保证偶数样本的中位数上限，要求至少 1,001 条电荷密度 ≤0.22，此条件略严于仅限制中位数。未找到解不等同于证明所有选择方式均不可行。
若无法选满 2,000 条或本轮/历史高性能目标未满足，继续生成，每新增 4 批重新筛选一次；默认启动配置达到 50,000 条原始提案预算时，如已满足 10,000 条候选门槛，执行最后一次筛选及补缺。
预算耗尽后不足 10,000 条候选或没有完整合规反馈集，则跳过本轮微调并保留模型；不会重复凑数或放宽规则。
配置为 `generation.min_feasible_before_selection=10000` 和
`generation.feedback_selection_interval_batches=4`；每轮记录实际筛选批次。
默认启动配置为 `iterative_generation_species_feedback_pilot.json`；基础 `iterative_generation.json` 同步启用 2,000 条生成肽反馈、1,000 条历史目标和 50,000 条提案上限。高性能目标和实际数分别记录；排序名额中的序列若也达标，其达标状态单独保留。默认启动配置继续优先选择 ≤30 aa 序列。

外循环上限 60 轮（最后一轮只生成，最多 59 次微调机会）。至少 10 次有效采纳的更新后，连续 5 轮固定监测 STCH 改善不足 0.002 才允许停滞早停；上限始终有效。每次微调后用相同潜变量、采样种子和评分尺度重新监测，较微调前改善至少 0.002 才采纳，数值有效性检查保留。未采纳时下一轮重新载入原检查点，训练器同时重置优化器。采纳结论以每轮 `vae_update_result.json` 为准，`vae_update/update_metadata.json` 记录微调器本身的数值检查结果。
固定潜变量监测集设置为 `stopping.monitor_sample_count=4000`，用于微调前后的生成质量比较，不计入候选池或反馈训练集；更新采纳仍仅使用原有 STCH 判定，不增加高性能比例采纳条件。
组成和相似度控制用于抑制富集与重复，不能保证真实不聚集、不溶血或彻底消除预测器偏差。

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

### 每轮反馈与早停后的最终候选收集

每轮仅选择 `update_candidates.csv` 用于 VAE 微调，保持五组偏好配额和现有反馈规则。
`basic_candidates.csv` 保存该轮全部基础合格、去重后的候选；不执行每轮严格性质筛选或 CNN 审计。
全轮基础合格候选跨轮去重后写入 `generation/all_candidates.csv` 和 FASTA。
外循环停止判断的候选数量条件现在基于基础合格档案，而非严格性质筛选结果。

若外循环因连续五轮停滞而正常早停，流程恢复固定监测 STCH 最优的已接受检查点，额外收集 10,000 条合规且互不重复的候选。原始提案最多 30,000 条；使用原有内层潜空间优化和冻结性质预测器，不再微调 VAE，也不自动按 STCH 或其他规则挑选湿实验名单。候选必须通过原有单序列合理性限制，并与历史候选精确去重；相似度仅相对最近三轮反馈候选和当前最终收集池控制，阈值为 0.65。

最终收集默认采用 `final_harvest.sampling_mode="mixed"`：从最佳检查点被评估的那一轮 `update_candidates.csv` 中选择最多 `vae.latent_center_count=256` 条中心。复用内部稳健三菌 MIC 和 HC50 的四目标评分（四个 log10 目标差距的最大值＋0.05×平均值，目标为 MIC≤10 µM、HC50≥100 µM），通过原有不确定性、OOD 检查后按分数排序，并用 0.65 相似度阈值保持中心多样性。中心不要求全部达到四个性质阈值；按离四个目标的差距排序，不使用 esAMPMIC 或其他外部评分。中心之间不够多时使用实际可用数量，没有可靠中心则明确报错，不悄悄切换全局生成。

采样沿用 `vae.local_fraction=0.5`、`vae.local_scale=0.35`：约一半原始提案来自中心的编码均值附近，一半来自全局潜空间，然后执行原有性质引导。这是**原始提案**的比例，过滤后的候选不保证各占一半。中心本身不得进入最终候选；长度、组成和相似性限制不放宽。`sampling_centres.csv` 保存中心及其内部评分，最终候选增加 `latent_origin_id`，summary 记录实际局部／全局提案数、来源轮次和文件哈希。30,000 条提案耗尽仍不足 10,000 条时保存实际结果并标记 `target_reached=false`，不以重复或放宽规则补足。

直接复用 `experiment_02` 做最终收集对照，无须重训（在 `iter` 环境、项目根目录执行）：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python -m stch_amp.gen_iter \
  --harvest-only-from outputs/experiment_02 \
  --harvest-output outputs/experiment_02/harvest_comparison/global \
  --harvest-sampling global

CUDA_VISIBLE_DEVICES=0,1,2,3 python -m stch_amp.gen_iter \
  --harvest-only-from outputs/experiment_02 \
  --harvest-output outputs/experiment_02/harvest_comparison/mixed \
  --harvest-sampling mixed
```

两个命令分别读取源实验保存的 `intermediate/resolved_config.json`、校准尺度、最佳检查点和历史候选，使用相同目标数、提案上限、种子、内层引导和过滤规则；忽略当前 `AMP_OUTPUT_ROOT`，不进入训练或重新校准。运行前校验内部预测器权重、元数据、支持集及实现的哈希。输出目录必须不存在，避免覆盖历史结果。`experiment_02` 当前最佳记录为 cycle 25，权重来自 cycle 24 更新，采样中心应取 cycle 25 的反馈，而非最后一轮或 cycle 24 的反馈。

每个输出目录包含 `source_manifest.json`、`resolved_config.json`、`run_summary.json` 和 `final_harvest/final_harvest_candidates.csv`。应对两个**完整最终候选池**统一进行事后 esAMPMIC 评价，记录实际生成数、提案数及短缺情况，不从中另选高分 2,000 条代替全池比较。本改动不调整每轮反馈／UniRef 配额、训练权重、模型更新采纳规则或硬解码监控。

结果保存为 `generation/final_harvest/final_harvest_candidates.csv`、`final_harvest_candidates.fasta` 和 `final_harvest_summary.json`。`all_candidates.csv` 仅包含外循环原有候选，不混入最终扩展样本。当前不再生成 `selected_candidates.csv`、CNN 审计或双模型达标名单；后续湿实验排序由分析阶段根据研究问题单独进行。
历史实验的 CNN 文件和原有 CNN 实现仍保留供追溯，不参与当前训练与生成。
旧版共享脚本快照保存在 `backup/deferred_candidate_selection_20260917/`。
