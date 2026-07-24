# 可迭代抗菌肽生成

本项目用 Transformer-VAE 生成短肽，以多菌种 MIC 和连续 HC50 为两个目标，通过
Tchebycheff 引导、离散序列 NSGA-II 和周期性 VAE 更新进行迭代优化。

所有输出均为计算候选，最终必须进行 MIC 和溶血实验验证。

## 流程

```text
UniRef ──无监督预训练──> Transformer-VAE

六菌种 MIC ──训练──> 菌种条件 MIC 回归模型 ─┐
连续 HC50 ──训练──> 独立 HC50 回归模型 ─────┴─> 冻结的可微分性质评分

每个外周期：
采样潜变量 z
  ↓
用两个性质的平滑 Tchebycheff 损失调整 z
  ↓
Decoder 生成离散序列
  ↓
预测 MIC 和 HC50，运行 10 代 NSGA-II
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

- MIC 模型：3 个结构相同、初始化不同的序列 Transformer；每个模型加入菌种
  Embedding，同一条肽分别输入 EC、EF、ES、KP、PA、SA 条件，最终取集成均值；
- HC50 模型：独立序列 Transformer 加可微分理化特征，包括组成、疏水性、净电荷、
  芳香族比例、正电比例、疏水矩和长度。

两类模型都接收氨基酸概率矩阵，因此性质梯度可以传到潜变量和 VAE Decoder。

### MIC 标签

六个源文件中的标签满足：

```text
log10(MIC/μM) = -Activity
```

程序先还原 `log10(MIC/μM)` 和 `MIC/μM`，再使用各菌种训练集自己的均值和标准差：

```text
z_MIC(s) = [log10(MIC_s) - mean_s] / std_s
F1 = 0.7 × mean(z_MIC) + 0.3 × max(z_MIC)
```

`max(z_MIC)` 表示效果最弱的菌种；`F1` 越低越好。训练时使用菌种条件回归，并按
各菌种样本量的倒数加权，减少数据量不平衡的影响。

HC50 使用 `log10(HC50/μM)` 回归，数值越高越安全。NSGA-II 使用：

```text
F1 = 广谱标准化 log10 MIC
F2 = -log10(HC50/μM)
```

两项均最小化。两类回归模型均采用简单的 `Huber + 小权重排序损失`。
MIC 模型间标准差会随候选结果保存，用于检查预测不确定性，但不加入优化目标。

### 数据划分

- MIC：按序列相似组划分训练集、验证集和测试集；
- HC50：HemoPI2 `cross_val_dataset.csv` 按相似组划分训练集和验证集；
- HemoPI2 `independent_dataset.csv` 不参与训练，只作最终独立测试。

MAE、RMSE、Pearson 和 Spearman 写入各模型元数据。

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

Tchebycheff 损失在生成前调整 `z`；更新 VAE 时，它通过精英序列的软解码结果更新
Encoder 和 Decoder。UniRef 回放样本只计算重构与 KL，用于减轻遗忘和塌缩。

## 外周期与停止

- 每个外周期运行 10 代 NSGA-II；
- 最少 3 个、最多 15 个外周期；
- 固定样本合格率和跨周期 Pareto 超体积连续 3 个周期没有达到最小改善量时提前停止；
- Pareto 精英数量、比例和多样性满足配置后才更新 VAE。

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
│       ├── hc50_model.keras / hc50_metadata.json
│       └── normalized_*.csv / *_split_manifest.csv
├── intermediate/
│   ├── cycles/cycle_NNN/
│   ├── predictions.sqlite
│   └── reproducibility/
└── generation/
    ├── final_candidates.fasta
    ├── final_candidates.csv
    └── run_summary.json
```

`final_candidates.fasta` 是跨周期去重后的非支配计算候选；`run_summary.json` 记录
周期数、停止原因和最终采用的 VAE。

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
