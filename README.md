# 可迭代抗菌肽生成

本项目使用 Transformer-VAE 生成短肽，以抗菌活性和 HC50 为两个优化目标，结合
Tchebycheff 潜变量引导、离散序列 NSGA-II 和周期性 VAE 更新形成迭代流程。

所有输出均为计算候选，最终仍需 MIC 与溶血实验验证。

## 流程

```text
UniRef ──无监督预训练──> Transformer-VAE

六菌种 Activity + 连续 HC50 ──训练──> 可微分序列性质预测器（正式生成时冻结）

每个外周期：
潜变量采样
  ↓
平滑 Tchebycheff 引导潜变量
  ↓
Decoder 生成序列并执行序列约束
  ↓
预测抗菌活性和 HC50
  ↓
10 代离散序列 NSGA-II
  ↓
选出合格且多样的 Pareto 精英
  ↓
精英 + UniRef 回放数据小步更新 VAE
  ↓
下一外周期
```

每代 NSGA-II 都会生成子代、预测两个性质，再通过非支配排序和拥挤距离从父代与子代中
保留下一代种群。

## 两个目标

性质预测器是一个接受氨基酸概率矩阵的小型 Transformer。它共享序列表征，同时输出
EC、EF、ES、KP、PA、SA 六个菌种的 `Activity` 和 `log10(HC50 μM)`。

NSGA-II 最小化：

```text
BroadActivity = 0.7 × mean(z_Activity) + 0.3 × min(z_Activity)
F1 = -BroadActivity
F2 = -log10(HC50 μM)
```

因此，优化方向是更高的广谱活性和更高的 HC50。六菌种表中的监督字段是 `Activity`，
数值越大表示活性越强；它不是未经变换的原始 MIC，不能按“MIC 越低越好”直接解释。

预测器直接接收 Decoder 的软概率输出，因此性质梯度可以传回潜变量和 VAE。

## 损失函数

UniRef 预训练：

```text
L_pretrain = L_reconstruction + beta × L_KL
```

周期性更新：

```text
L_update = L_reconstruction + beta × L_KL
           + lambda × L_smooth_Tchebycheff
```

平滑 Tchebycheff 损失有两个用途：

- 生成前只优化潜变量 `z`，VAE 和性质预测器保持冻结；
- 更新 VAE 时作用于 Pareto 精英样本，把性质方向的梯度传给 Encoder 和 Decoder。

UniRef 回放样本只计算重构损失和 KL 损失，用于减轻遗忘与分布塌缩。

## 外周期与停止

- 每个外周期运行 10 代 NSGA-II；
- 最少运行 3 个外周期，最多运行 15 个；
- 更新后的 VAE 已在下一周期接受固定样本评估后，如果固定样本合格率和跨周期 Pareto
  超体积连续 3 个周期都没有达到最小改善量，则提前停止；
- 超体积仅用于记录跨周期整体进展，不作为梯度损失。

## 数据与配置

```text
configs/
├── pretrain_uniref.json    # Transformer-VAE 预训练
├── property_model.json     # 两性质可微分预测器训练
├── iterative_nsga2.json    # 正式迭代生成
└── smoke.json              # 可选的小规模流程检查
```

主要输入：

- `data/uniref-cropped.csv`：VAE 预训练和更新回放；
- `data/{EC,EF,ES,KP,PA,SA}.csv`：六菌种 `Activity` 标签；
- `external/hemopi2/Dataset/cross_val_dataset.csv` 与
  `independent_dataset.csv`：连续 HC50 标签。

性质数据按序列相似组划分训练集、验证集和测试集，避免相似序列跨集合泄漏。预测器的
MAE、RMSE、Pearson 和 Spearman 指标写入训练元数据。

## 运行

```bash
conda activate iter
python -m pip install -r requirements-iter.txt
CUDA_VISIBLE_DEVICES=1 ./run.sh
```

脚本自动选择下一个 `outputs/experiment_NN/`。指定实验编号：

```bash
CUDA_VISIBLE_DEVICES=1 ./run.sh --experiment experiment_05
```

分步运行同一个实验：

```bash
./run_stage.sh vae experiment_05
./run_stage.sh properties experiment_05
./run_stage.sh generate experiment_05
```

可选操作：

```bash
./run.sh --with-tests
./run.sh --with-smoke
./run.sh --with-audit
./run.sh --dry-run
```

## 输出

```text
outputs/experiment_NN/
├── training/
│   ├── vae/                 # 初始 Encoder、Decoder 和训练记录
│   └── properties/          # 两性质预测器、数据划分和测试指标
├── intermediate/
│   ├── cycles/cycle_NNN/    # 各周期候选、Pareto 集、精英和 VAE 更新
│   ├── predictions.sqlite   # 已评分序列缓存
│   └── reproducibility/     # 配置、环境和输入校验信息
└── generation/
    ├── final_candidates.fasta
    ├── final_candidates.csv
    └── run_summary.json
```

`generation/final_candidates.fasta` 是跨周期去重后的合格非支配计算候选；
`generation/run_summary.json` 记录周期数、停止原因和最终采用的 VAE 路径。

## 代码结构

```text
./
├── run.sh / run_stage.sh
├── train.py                 # Transformer-VAE 预训练
├── train_properties.py      # 两性质预测器训练
├── gen_iter.py              # 外周期主流程
├── predictors/              # 可微分序列性质预测器
├── vae/                     # Transformer-VAE、Tchebycheff 引导和 VAE 更新
├── nsga2/                   # 候选评分、离散 NSGA-II 和跨周期记录
├── sequence/                # 序列编解码、约束和相似性分组
└── validation/              # 测试、Smoke 和可选数据审查
```
