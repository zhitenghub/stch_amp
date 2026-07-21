# 可迭代的抗菌肽生成项目

本项目使用 Transformer-VAE 生成抗菌肽候选，并通过潜空间性质代理、NSGA-II 和周期性
VAE 更新形成迭代闭环。

所有性质均为模型预测结果，最终候选仍需进行 MIC、溶血性和毒性实验验证。

## 核心流程

```text
UniRef 预训练 Transformer-VAE
              ↓
      潜变量采样与优化
              ↓
        Decoder 生成序列
              ↓
   规则、毒性和适用范围过滤
              ↓
 MIC-CNN、HemoPI2、Sol-RNN 评分
         ↓              ↓
累积全部已评分候选    10 代离散 NSGA-II
         ↓              ↓
  训练并验证 g(z)     Pareto 精英序列
         └──────┬───────┘
                ↓
     性质感知更新 Transformer-VAE
              ↓
         进入下一外周期
```

一个外周期包括：

1. 从标准正态分布和精英序列附近采样潜变量；已有可靠的 `g(z)` 时，先进行潜变量
   超体积优化。
2. Decoder 生成候选序列，并执行序列规则、ToxinPred3 和 Sol-RNN 适用范围检查。
3. 使用三个固定的性质预测器计算抗菌活性、溶血性和溶解性。
4. 以 64 条序列为种群运行 10 代 NSGA-II，每代执行交叉、突变、评分、非支配排序和
   拥挤距离选择。
5. 从 Pareto 集中选择达到性质要求且保持多样性的精英序列。
6. 根据“潜变量—序列—性质预测”数据训练潜空间代理模型 `g(z)`。
7. `g(z)` 验证通过后，结合精英序列和 UniRef 回放数据小步更新 VAE。
8. 对更新后的 Decoder 重新采样和评分，验证候选 `g(z)` 后进入下一周期。

每个外周期固定运行 10 代 NSGA-II。整个流程至少运行 3 个外周期、最多 10 个；候选数量
达到要求后，连续 3 个周期没有明显改善时提前停止。

## 模型与优化目标

### Transformer-VAE

VAE 在 `data/uniref-cropped.csv` 上进行无监督预训练，学习短蛋白序列的基本分布：

```text
L_pretrain = L_reconstruction + beta × L_KL
```

周期性更新时加入性质损失：

```text
L_update = L_reconstruction + beta × L_KL + lambda × L_property
```

其中重构数据由 Pareto 精英和 UniRef 回放序列组成。

### 三个正式目标

NSGA-II 同时最小化：

| 目标 | 预测工具 | 含义 |
| --- | --- | --- |
| F1 | 菌种条件化 MIC-CNN | `-BroadSpectrumActivity` |
| F2 | HemoPI2 | `-log10(HC50_μM)` |
| F3 | Sol-RNN | `1-P(soluble)` |

MIC-CNN 对 EC、EF、ES、KP、PA、SA 六个菌种进行条件化预测，再聚合为一个广谱活性分数。
数据表中的训练目标是 `Activity`，代码按“数值越大、活性越强”处理。实验 MIC 本身通常
是数值越低表示活性越强，两者不能混为一谈。

ToxinPred3 用作毒性过滤条件。

### 潜空间性质代理 g(z)

`g(z)` 是三输出 MLP：

```text
g(z) → [BroadSpectrumActivity, log10(HC50), P(soluble)]
```

它学习三个正式预测器在潜空间中的评价规律，为 VAE 性质损失和潜变量超体积优化提供
梯度。监督目标来自三个固定预测器，不是实验测定标签。

每个外周期累积并按序列去重以下数据：

1. 用固定随机种子生成、用于跨周期监测的 VAE 序列；
2. 进入 NSGA-II 前的 VAE 原始候选及其真实采样潜变量；
3. NSGA-II 搜索中所有经过正式预测器评价的不同序列。

VAE 更新后，还会让候选 Decoder 生成 256 条校准序列，以正式预测器补充性质结果，并与
上述累计数据一起训练与新 Decoder 配套的 `g(z)`。

只保留三个性质结果完整、有效且在 Sol-RNN 适用范围内的序列。训练优先采用当前 Decoder
实际接收的潜变量；其他序列由 Encoder 得到潜变量作为补充，补充数据不超过真实采样数据
的 3 倍。每次至少需要 64 条数据，最多使用 4096 条。

数据按照序列相似性分组后划分为约 80% 训练数据和 20% 留出验证数据，避免相似序列同时
出现在两部分。每个周期的累计数据保存在
`intermediate/cycles/cycle_NNN/property_surrogate_training_data.csv`，候选 Decoder 的校准数据
保存在 `vae_candidate/candidate_property_calibration.csv`。留出数据上至少两个性质需要达到
相关性和误差要求，第三个性质不能严重失真。

### 潜变量超体积优化

在生成序列前，利用 `g(z)` 调整一批潜变量，使三个预测性质的联合表现提高。优化只作用
于当前潜变量；解码后的序列仍由正式预测器评分并进入 NSGA-II。

## 数据与配置

```text
configs/
├── pretrain_uniref.json   # Transformer-VAE 预训练
├── mic_cnn.json           # 六菌种 MIC-CNN 训练
├── iterative_nsga2.json   # 迭代生成、NSGA-II、g(z) 和 VAE 更新
└── smoke.json             # 小规模流程检查
```

主要数据：

- `data/uniref-cropped.csv`：VAE 预训练和更新回放数据。
- `data/{EC,EF,ES,KP,PA,SA}.csv`：MIC-CNN 的六菌种 Activity 数据。

UniRef 文件不随仓库上传，运行前需放到上述路径。

## 环境准备

```bash
conda activate iter
python -m pip install -r requirements-iter.txt
python external/setup_external_predictors.py --create-venvs
```

外部模型位置：

```text
external/hemopi2/Model/HemoPI2_reg.sav
external/peptide_dashboard/sol-rnn/model_weights.h5
external/toxinpred3/model/toxinpred3.0_model.pkl
```

## 运行

完整运行：

```bash
conda activate iter
CUDA_VISIBLE_DEVICES=0 ./run.sh
```

脚本自动创建下一个 `outputs/experiment_NN/`。也可以指定实验名称：

```bash
CUDA_VISIBLE_DEVICES=1 ./run.sh --experiment experiment_05
```

分步运行：

```bash
./run_stage.sh vae experiment_05
./run_stage.sh mic experiment_05
./run_stage.sh generate experiment_05
```

可选检查：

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
│   ├── vae/                 # Transformer-VAE 模型与训练记录
│   └── mic/                 # MIC-CNN 模型、数据划分与指标
├── generation/
│   ├── final_candidates.fasta
│   ├── final_candidates.csv
│   └── run_summary.json
└── intermediate/
    ├── predictions.sqlite   # 性质预测缓存
    ├── reproducibility/     # 环境、配置和输入校验信息
    └── cycles/              # 各外周期的候选、Pareto 集和 VAE 更新记录
```

`generation/final_candidates.fasta` 是跨周期汇总、去重并保留非支配关系后的最终计算候选。
`generation/run_summary.json` 记录实际周期数、停止原因和最终采用的模型路径。

## 代码结构

```text
./
├── run.sh / run_stage.sh
├── train.py                 # Transformer-VAE 预训练
├── train_mic.py             # MIC-CNN 训练
├── gen_iter.py              # 迭代生成主流程
├── predictors/              # 三个性质预测器适配
├── vae/                     # Transformer-VAE、g(z)、潜变量优化和 VAE 更新
├── nsga2/                   # 离散 NSGA-II 与候选评分
├── sequence/                # 序列编解码、约束和相似性分组
├── external/                # 外部模型与安装脚本
└── validation/              # 测试、Smoke 和数据审查
```
