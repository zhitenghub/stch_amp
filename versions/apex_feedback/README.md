# APEX 反馈迭代生成

本版本从现有预训练 Transformer-VAE 出发，执行“内层 STCH 生成 → APEX 1.1 选择反馈 → VAE 微调”。目标以大肠杆菌和金黄色葡萄球菌的低预测 MIC 为主，兼顾铜绿假单胞菌。预测改善需要最终实验验证。

## 入口与环境

从项目根目录运行：

```bash
conda activate iter
bash versions/apex_feedback/run_generation.sh --check
# 完整实验：20 轮，每轮最多生成 20,000 次原始提案。
bash versions/apex_feedback/run_generation.sh experiment_apex_01
```

生成和微调在 `iter`（TensorFlow/Keras）中运行，APEX 在现有 `apex11`（PyTorch）中运行。主程序启动独立子进程，依次等待生成、APEX、微调结束；TensorFlow 子进程退出后释放显存，再运行 APEX。默认使用本机四张 GPU：`0,1,2,3`。可在启动前指定任意 GPU ID 或子集：

```bash
CUDA_VISIBLE_DEVICES=1,3 bash versions/apex_feedback/run_generation.sh experiment_apex_01
```

内层生成使用全部可见 GPU。APEX 自动把每轮输入按可见 GPU 数分为等量连续分片，每个 APEX 子进程只看到一张物理卡、并以逻辑 `cuda:0` 推理；随后按序列合并和校验。若本轮候选少于可见卡数，只启动所需数量的分片。VAE 微调仍在可见集合中的第一张卡运行，避免改变现有微调数值轨迹。运行记录会保存可见 GPU、每个 APEX 分片的输入数、输出数和日志位置。

```bash
# 真实模型的小规模端到端验证，不用于评价最终性能。
bash versions/apex_feedback/run_generation.sh --smoke experiment_smoke_new
```

小规模模式为 3 轮、每轮 32 个提案、8 条反馈、2 步内层优化、1 epoch 微调。主配置保持完整实验参数。已存在的输出目录拒绝覆盖；失败状态和阶段日志保留。目前没有断点续跑功能，重试请使用新实验名。`--check` 核验配置、环境依赖、初始模型及资产路径；APEX 实际运行还会验证官方资产哈希。

可直接指定配置和输出目录：

```bash
PYTHONPATH="$PWD/versions/apex_feedback" python -B -m amp_iterative_gen.generation.pipeline \
  --config versions/apex_feedback/configs/generation.json \
  --output versions/apex_feedback/outputs/experiment_apex_custom
```

## 代码与共享资源

| 路径 | 作用 |
| --- | --- |
| `run_generation.sh` | 检查环境、设置包路径并启动实验 |
| `configs/generation.json` | 完整参数和共享资产位置 |
| `amp_iterative_gen/generation/pipeline.py` | 外循环、跨环境调度、反馈选择和结果汇总 |
| `amp_iterative_gen/generation/feedback_worker.py` | TensorFlow 生成与微调子进程 |
| `amp_iterative_gen/generation/apex_selection.py` | 11 菌株结果校验、三菌种 STCH 排序和历史抽样 |
| `amp_iterative_gen/gen_iter.py` | 从原方案提取的潜空间采样、定向优化和解码函数 |
| `amp_iterative_gen/vae/` | VAE、五套 STCH、微调及训练清单导出 |
| `amp_iterative_gen/predictors/` | 原内部可微 MIC/HC50 模型定义和加载 |
| `amp_iterative_gen/sequence/` | 序列编码、模型特征和诊断函数 |
| `tests/` | 排序、单位、数据对齐、历史去重和训练比例测试 |
| `records/source_origin.json` | 从 baseline 提取的源文件及修改前哈希 |
| `records/validation.json` | 本次构建验证记录 |
| `outputs/` | 实验文件，Git 忽略 |

初始 VAE 与内部性质模型引用 `../baseline/outputs/experiment_16/training/`；原始回放数据引用项目根目录 `data/`；APEX 调用根目录 `apex_prediction/run.py` 及已下载的官方八成员权重。没有重新预训练或复制模型权重。新版本仅保留运行所需的原生成模块，没有复制旧 CNN 筛选入口、结果分析或历史输出。

## 每轮具体操作

1. 加载上一轮采用的 VAE。初始轮从预训练检查点开始，潜空间从标准正态先验采样；后续还在 APEX 选中序列的编码邻域采样。局部比例默认 0.5，中心默认取前 256 条 APEX 反馈，最终反馈本身不做多样性配额。
2. 固定模型参数，对潜变量做 STCH 梯度优化。MIC/HC50 五套权重为 `(0.2,0.8)`、`(0.35,0.65)`、`(0.5,0.5)`、`(0.65,0.35)`、`(0.8,0.2)`。长度由已有 Decoder 机制决定。
3. 默认每轮完成 20,000 次提案（批大小 2,048，最后一批按剩余额度生成），不因内部性质评分提前停止。完整 20 轮原始提案预算为 400,000 次，独立序列数要在运行后统计。
4. 只进行非空、标准 20 氨基酸和模型支持的 1–40 aa 检查，以及完全重复去重。没有 CNN 门槛、HC50≥100 门槛、长度比例配额、合成风险或多样性筛选。重复序列保留第一次出现的真实偏好与潜变量来源。
5. 将本轮所有合法唯一候选送入 APEX；固定种子 Decoder 监测样本也一起预测，但它们仅用于诊断，不额外加入反馈候选。APEX 输入输出按序列校验，11 个 MIC 均须完整、有限、为正。
6. 三菌种 STCH 排序，前 `min(1000, 合格候选数)` 条组成当前反馈。最后一轮仍预测和排序，但反馈计数为 0，不构建训练集。
7. 其余轮次构造当前、历史、回放训练集，继续微调上一轮 VAE。损失或 KL 检查不通过时保留原模型，并记录原因。

## APEX 目标及分数

APEX 沿用官方转换：每个成员先计算 `10 ** (6 - output)` μM，再对 8 个成员的 MIC 求算术平均。反馈使用以下目标，另 4 个菌株也保存但不参与本次评分：

| 目标 | APEX 列 | 计算方式 | 权重 |
| --- | --- | --- | --- |
| EC | E. coli ATCC 11775、AIC221、AIC222 | 最大 MIC | 0.4 |
| SA | S. aureus ATCC 12600、MRSA BAA-1556 | 最大 MIC | 0.4 |
| PA | P. aeruginosa PA01、PA14 | 最大 MIC | 0.2 |

`PA01` 保留官方列名，指 PAO1。PA 是加权优化目标，没有额外硬性 MIC 准入阈值。

对三个菌种最大 MIC 取 log10，以本轮各目标的 Q10 为原点，以 `max(Q90−Q10, 0.1)` 为尺度。归一化值不裁剪，防止低于 Q10 的改善丢失。计算：

`score = μ × log(sum(exp(w_j × normalized_log_MIC_j / μ)))`，默认 `μ=0.1`。

`apex_stch_score` 越小越优，同分按序列字母序稳定排序。它使用当轮尺度，**不能直接跨轮比较**。另用第 0 轮固定尺度计算 `reference_stch_score`，与原始 μM 分布、固定 Decoder 样本一起追踪跨轮趋势。最终跨轮总表也使用这一固定尺度重新排序。

## 微调数据集与损失

| 情况 | 当前训练样本 | 历史训练样本 | 预训练回放 | 总训练样本 |
| --- | ---: | ---: | ---: | ---: |
| 常规：当前与独立历史均足够 | 1,000 | 1,000 | 2,000 | 4,000 |
| 第 0 轮：尚无历史 | 2,000 | 0 | 2,000 | 4,000 |
| 独立历史只有 H 条（0<H<1000） | 2,000−H | H | 2,000 | 4,000 |

当前选中的唯一序列全部进入训练；填充训练样本时均匀抽样并保留标签，不额外平衡五种偏好数量。第 0 轮的 2,000 是重复采样后的训练样本数，独立当前序列最多 1,000 条。当前不足 1,000 条时全部使用并明确记录不足数，不伪造新的独立序列。

历史仅来自此前 APEX 反馈集，按序列去重并排除与当前集合重复的序列，再固定种子均匀抽取最多 1,000 条。不会重新通过旧内部预测器筛选。

回放默认从原预训练数据固定抽取 4,096 条作为池，排除与当前和已选历史重叠的序列；其中每轮另留约 400 条验证样本，剩余池用于回放。**400 条验证样本在 4,000 条训练样本之外，且本轮训练/验证按序列不交叉。** 验证集来自原预训练数据，不是独立外部测试集，各轮验证样本也可能不同。

微调保留 `重建 + 0.05×KL + 0.10×内部STCH`，默认学习率 `3e-5`、3 epochs、batch 128。性质损失只作用于当前和历史反馈，并使用原始五类偏好标签；回放只有重建与 KL。APEX 不参与反向传播。内部预测器与 APEX 判断不一致时仍可能产生竞争，是否改善要看记录的原始 MIC 和后续外部验证。

## 输出与数量

结果位于 `outputs/<实验名>/`：

| 文件 | 内容与数量 |
| --- | --- |
| `records/config.json` | 实际运行配置，包括小规模验证覆盖参数 |
| `records/assets.json`、`source.json`、`environment.json` | 初始资产、源码哈希、环境路径 |
| `records/reference_scale.json` | 第 0 轮固定参考尺度 |
| `cycle_XXX/state.json` | 本轮起始检查点、潜空间候选中心 |
| `cycle_XXX/generated_raw.csv` | 全部原始提案，默认每轮 20,000 行，包含重复 |
| `cycle_XXX/basic_feasible_unique.csv` | 合法去重候选、偏好、来源；数量以实际结果为准 |
| `cycle_XXX/generated_latents.npz` | 候选的优化后潜变量；CSV 的 latent_row 指向对应行 |
| `cycle_XXX/latent_guidance*.csv/json` | 内层 STCH 梯度优化记录 |
| `cycle_XXX/apex_input.csv` | 候选与固定监测序列合并去重后的 APEX 输入 |
| `cycle_XXX/apex/predictions.csv` | 合并后的 APEX 输入对应 11 菌株平均 MIC |
| `cycle_XXX/apex/member_predictions.csv` | 合并后的 8 个成员逐一预测，行数为输入条数 × 8 |
| `cycle_XXX/apex/shard_XXX/`、`apex_shard_XXX.log` | 每张可见 GPU 的独立 APEX 输出和日志 |
| `cycle_XXX/apex/run.json` | APEX 官方版本、权重哈希、环境与单位 |
| `cycle_XXX/apex_ranked.csv` | 仅生成候选，包含 11 MIC、三菌种最大 MIC、当轮分数和固定参考分数 |
| `cycle_XXX/apex_feedback.csv` | 用于本轮更新的当前反馈，最多 1,000 条；末轮不产生 |
| `cycle_XXX/historical_feedback.csv` | 本轮已选历史，最多 1,000 条；末轮不产生 |
| `cycle_XXX/vae_update/finetune_dataset.csv` | 实际训练的全部样本及来源、偏好、性质损失标记，默认 4,000 行 |
| `cycle_XXX/vae_update/validation_sequences.csv` | 本轮实际验证序列，默认约 400 行 |
| `cycle_XXX/vae_update/encoder.keras`、`decoder.keras` | 本輪微调模型；是否采用见 update result |
| `cycle_XXX/fixed_apex_scores.csv` | 固定 Decoder 监测样本及其 MIC，保留重复频次 |
| `cycle_XXX/metrics.json` | 生成数、预测数、反馈数、历史重复率、MIC分布、微调指标 |
| `cycle_XXX/generate.log`、`apex.log`、`update.log` | 各阶段日志 |
| `all_candidates_ranked.csv`、`all_candidates.fasta` | 汇总所有轮次的合法候选，完全去重，用固定尺度重新排序；未丢弃早期发现 |
| `summary.json`、`status.json` | 实验汇总及成功/失败状态 |

完整实验固定 20 轮，无指标早停；前 19 轮更新，末轮仅生成、预测、排序。20 轮结束后的总表是后续合成风险、多样性和湿实验名单筛选的输入，不代表所有序列均可合成或安全。此版本不自动确定最终 10–30 条湿实验名单。

## 验证

```bash
conda activate iter
PYTHONPATH="$PWD/versions/apex_feedback" CUDA_VISIBLE_DEVICES='' \
  python -B -m pytest versions/apex_feedback/tests -q
```

本次已使用真实初始 VAE、内部 MIC/HC50 模型和 APEX 八成员完成三轮小规模验证。详细条数和模型更新状态见 `records/validation.json`。完整 20 轮尚未运行，小规模结果不应用来宣称活性改善。
