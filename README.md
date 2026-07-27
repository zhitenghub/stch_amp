# 可迭代抗菌肽生成

本项目用 Transformer-VAE 生成短肽，以多菌种 MIC 和连续 HC50 为两个目标，通过
Tchebycheff 引导、离散序列 NSGA-II 和周期性 VAE 更新进行迭代优化。

所有输出均为计算候选，最终必须进行 MIC 和溶血实验验证。

## 流程

```text
UniRef ──无监督预训练──> Transformer-VAE

六菌种 MIC ──相似簇Bootstrap──> MIC模型组合 ─┐
连续 HC50 ──相似簇Bootstrap──> HC50模型组合 ─┴─> 稳健可微分性质评分

每个外周期：
采样潜变量 z
  ↓
用两个性质的平滑 Tchebycheff 损失调整 z
  ↓
Decoder 生成离散序列
  ↓
预测 MIC、HC50、不确定性和数据支持距离，运行 10 代 NSGA-II
  ↓
选择合格且多样的 Pareto 精英
  ↓
精英 + UniRef 回放数据小步更新 VAE
  ↓
进入下一外周期
```

每代 NSGA-II 都会生成并评分子代，再通过非支配排序和拥挤距离，从父代与子代中
保留下一代种群。

## 两个性质预测器

性质预测器中的 Transformer 与 Transformer-VAE 是不同模型：

- MIC：3 个菌种条件 Transformer。每个模型使用不同初始化和按序列相似簇
  Bootstrap得到的训练样本；
- HC50：3 个独立 Transformer，训练方式同样采用相似簇Bootstrap，并加入可微分
  的组成、疏水性、净电荷、疏水矩和长度等特征；
- 独立检查：另训练一组小型 CNN，只检查每周期 Pareto 候选和最终候选，不参与
  Tchebycheff、NSGA-II或VAE更新。

两类模型都接收氨基酸概率矩阵，因此性质梯度可以传到潜变量和 VAE Decoder。

### MIC 标签

六个源文件中的标签满足：

```text
log10(MIC/μM) = -Activity
```

程序先还原 `log10(MIC/μM)` 和 `MIC/μM`，再使用各菌种训练集自己的均值和标准差。
多菌种预测仍按平均菌种表现和最弱菌种表现聚合。

### 稳健目标

优化不再无限降低预测 MIC 或无限提高预测 HC50。当前目标为
`MIC≤16 μM`、`HC50≥100 μM`，达到目标后收益逐渐饱和。

```text
悲观MIC   = 集成均值 + 1.0 × 模型间标准差
悲观HC50  = 集成均值 - 1.0 × 模型间标准差

F1 = 饱和MIC损失  + 0.25 × MIC分布外软惩罚
F2 = 饱和HC50损失 + 0.25 × HC50分布外软惩罚
```

两项均最小化。模型组合分歧越大，候选按更差情况计算；候选达到性质目标后，继续
追求极端预测值的收益迅速减小。

MIC和HC50各自使用有标签训练序列的模型Embedding建立支持区域。候选到5个最近
训练参考序列的平均距离超过验证数据95%分位数后，才增加软惩罚。参考序列最多
1024条；这项判断使用完整序列表示，不是单独限制长度或净电荷。

两类回归模型均采用简单的 `Huber + 小权重排序损失`。原始预测、模型间标准差、
悲观预测、目标损失、支持距离和软惩罚均写入候选结果。

### 数据划分

- MIC：按序列相似组划分训练集、验证集和测试集；
- HC50：HemoPI2 `cross_val_dataset.csv` 按相似组划分训练集和验证集；
- HemoPI2 `independent_dataset.csv` 不参与训练，只作最终独立测试。

MAE、RMSE、Pearson 和 Spearman 写入各模型元数据。MIC 测试集和 HC50 独立测试集
还会按序列长度及估算净电荷分组报告误差，用于识别模型的外推薄弱区域。

独立CNN检查模型使用相同的有标签来源，但架构不同且不向优化器提供分数，因此它
只能发现主模型与另一种模型判断不一致，不能代替真实MIC和溶血实验。

## VAE 损失

UniRef 预训练：

```text
L_pretrain = L_reconstruction + beta × L_KL
```

外周期更新：

```text
L_update = L_reconstruction + beta × L_KL
           + lambda × L_smooth_Tchebycheff
```

Tchebycheff 损失使用上面的两个稳健目标：生成前调整 `z`；更新 VAE 时，通过精英
序列的软解码结果更新Encoder和Decoder。UniRef回放样本只计算重构与KL，用于
减轻遗忘和塌缩。

## 外周期与停止

- 每个外周期运行 10 代 NSGA-II；
- 最少 3 个、最多 15 个外周期；
- 生成序列限制为 19–35 aa，估算净电荷限制为 -2 至 +8；
- 固定样本合格率和跨周期 Pareto 超体积连续 3 个周期没有达到最小改善量时提前停止；
- Pareto 精英的性质、模型不确定性、数据支持距离、数量和多样性满足配置后才更新
  VAE。

## 运行

```bash
conda activate iter
python -m pip install -r requirements-iter.txt
CUDA_VISIBLE_DEVICES=1 ./run.sh
```

脚本自动创建下一个 `outputs/experiment_NN/`。也可指定编号：

```bash
CUDA_VISIBLE_DEVICES=1 ./run.sh --experiment experiment_05
```

分步运行：

```bash
./run_stage.sh vae experiment_05
./run_stage.sh properties experiment_05
./run_stage.sh generate experiment_05
```

可选：

```bash
./run.sh --with-tests
./run.sh --with-smoke
./run.sh --with-audit
./run.sh --dry-run
```

## 输入与输出

主要输入：

- `data/uniref-cropped.csv`：VAE 预训练与更新回放；
- `data/{EC,EF,ES,KP,PA,SA}.csv`：六菌种 MIC 标签；
- `data/mic_expansion_report.json`：EF、ES、PA 的 DBAASP/DRAMP 扩充来源与数量；
- `external/hemopi2/Dataset/`：连续 HC50 训练与独立测试数据。

```text
outputs/experiment_NN/
├── training/
│   ├── vae/
│   └── properties/
│       ├── mic_model_seed_*.keras / mic_metadata.json
│       ├── hc50_model_seed_*.keras / hc50_metadata.json
│       ├── property_support.npz
│       ├── audit_mic_cnn.keras / audit_hc50_cnn.keras
│       └── normalized_*.csv / *_split_manifest.csv
├── intermediate/
│   ├── cycles/cycle_NNN/
│   ├── predictions.sqlite
│   └── reproducibility/
└── generation/
    ├── final_candidates.fasta
    ├── final_candidates.csv
    ├── final_candidates_audited.csv
    └── run_summary.json
```

`final_candidates.fasta` 是跨周期去重后的稳健非支配计算候选；
`final_candidates_audited.csv` 同时记录主模型和独立CNN的检查结果；
`run_summary.json` 记录周期数、停止原因和最终采用的VAE。

## 代码结构

```text
./
├── run.sh / run_stage.sh
├── train.py                 # Transformer-VAE 预训练
├── train_properties.py      # MIC 与 HC50 预测器训练
├── gen_iter.py              # 外周期主流程
├── predictors/              # 可微分序列性质预测
├── vae/                     # VAE、Tchebycheff 引导和 VAE 更新
├── nsga2/                   # 候选评分与离散 NSGA-II
├── sequence/                # 序列编解码、约束与相似性分组
├── configs/                 # 输入配置
└── validation/              # 测试、Smoke 与可选数据审查
```
