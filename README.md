# 可迭代的抗菌肽生成项目

本项目先在 UniRef 短蛋白序列上预训练小型 Transformer-VAE，再用冻结的性质预测器、
10 代离散 NSGA-II 和潜空间性质代理模型 `g(z)`，逐周期改善 AMP 候选生成能力。

```text
UniRef ──→ 小型 Transformer-VAE 预训练
                         ↓
                生成初始序列候选
                         ↓
       基本规则、ToxinPred3 和适用范围过滤
                         ↓
       MIC-CNN、HemoPI2、Sol-RNN 正式评分
                         ↓
             10 代离散序列 NSGA-II
                         ↓
          选择一种范围较宽的 Pareto 精英
                 ↙                    ↘
     训练 g(z) 并小步更新 VAE          跨周期最终候选
                 ↓
       与旧 VAE 使用相同随机输入比较
                 ↓
         改善且多样性未退化才采用
                 ↓
  精英编码中心附近采样 + 标准正态全局采样
                 ↓
              进入下一个外周期
```

所有性质分数都是计算预测，最终候选仍需通过 MIC、溶血性、毒性等湿实验验证。

## 模型与三个目标

### 小型 Transformer-VAE

结构参考 ApexGO 的 Transformer-VAE 思路，包括氨基酸与位置编码、Transformer
编码/解码模块、Gaussian 潜变量和重参数化。考虑到本项目最长只有 60 aa，正式配置
使用 2 个 Encoder block、2 个 Decoder block、4 个注意力头和 64 维隐藏状态，
没有照搬 ApexGO 的 6 层大配置。

UniRef 预训练损失为：

```text
L_pretrain = L_reconstruction + beta × L_KL
```

其中 KL 是编码器得到的 `q(z|x)` 与标准正态分布 `N(0,I)` 之间的散度。

### 冻结的正式性质预测器

NSGA-II 同时最小化：

| 目标 | 工具 | 含义 |
| --- | --- | --- |
| F1 | 菌种条件化 MIC-CNN | `-BroadSpectrumActivity`，越小越好 |
| F2 | HemoPI2 | `-log10(HC50_μM)`，越小表示预测溶血性越低 |
| F3 | Sol-RNN | `1-P(soluble)`，越小表示预测溶解性越好 |

MIC-CNN 分别预测 EC、EF、ES、KP、PA、SA，再聚合为一个广谱抗菌效力目标。
ToxinPred3 是硬性过滤条件，不作为第四个目标。正式预测器在整个生成过程中保持冻结。

### 潜空间性质代理模型 g(z)

正式预测器接收离散序列，无法把梯度传回 VAE。`g(z)` 是一个小型三输出 MLP，
学习近似正式预测器的三个结果：

```text
g(z) → [BroadSpectrumActivity, log10(HC50), P(soluble)]
```

三个性质分别计算标准化 MSE，再取平均：

```text
L_property = (L_MIC + L_HC50 + L_solubility) / 3
```

每次更新前先冻结 VAE 训练 `g(z)`，再小步联合更新 Encoder、Decoder 和 `g(z)`：

```text
L_update = L_reconstruction + beta × L_KL + lambda × L_property
```

`g(z)` 的标签来自冻结的 MIC-CNN、HemoPI2 和 Sol-RNN，不是真实实验标签。训练与验证
按氨基酸 k-mer 相似组拆分，防止近似重复序列同时出现在两边；保存 MAE、RMSE、
Pearson 和 Spearman 指标。代理模型只用于提供可求梯度的性质损失，不参与正式排序。

## 一个外周期的完整步骤

1. 当前 VAE 生成候选。第一次只从 `N(0,I)` 采样；采用过新 VAE 后，同时在上一批
   精英的编码中心附近局部扰动，并保留标准正态全局采样。
2. 所有新序列经过长度、标准氨基酸、复杂度、重复、疏水比例、净电荷、ToxinPred3
   和 Sol-RNN 适用范围检查。
3. 可评分序列由三个冻结预测器计算正式性质。
4. 以 64 条序列为种群运行 10 代离散 NSGA-II。每一代都执行交叉、突变、正式评分、
   非支配排序和拥挤距离选择。
5. 保存本周期 Pareto 集，并从中选择唯一一种“范围较宽的精英序列”。
6. 本周期和历史周期中所有具有完整三性质预测的序列用于训练 `g(z)`。
7. 达到更新条件时，以约 40% 精英序列和 60% UniRef 回放序列计算 VAE 重构损失；
   精英按相似簇平衡采样，避免单一 motif 被重复放大。
8. 候选 VAE 通过重构、KL、唯一率、低复杂度、编辑距离、簇数量和代理模型验证后，
   再与旧 VAE 使用相同潜向量、长度和采样随机数生成序列，并由正式预测器比较。
9. 只有正式性质改善且多样性、创新性没有明显下降时，才采用候选 VAE 与配套 `g(z)`。

进度条覆盖 UniRef VAE 训练、MIC-CNN 训练、外周期、每周期 10 代 NSGA-II、`g(z)`
训练和 VAE 更新。详细结果仍写入 JSON、CSV 和训练日志。

## 范围较宽的精英序列

序列首先必须属于本周期正式 NSGA-II 的 Pareto 集，并通过全部硬性过滤。性质方面满足
以下任一种情况：

- MIC、HC50、溶解性三个正式阈值全部达到；
- 达到其中两个，第三个只允许在配置规定的临近范围内。

正式阈值为：

```text
BroadSpectrumActivity >= 0
HC50 >= 100 μM
P(soluble) >= 0.5
```

当前临近范围是 MIC 0.25、`log10(HC50)` 0.30、溶解概率 0.10。这些是第一版工程参数，
应在获得更多预测误差或实验数据后重新校准，不能理解为生物学确定边界。

同一批精英用于更新条件判断、VAE 微调、下一周期潜空间中心和最终候选汇总，不再区分
“严格精英”和“更新池”。

## 外周期停止条件

- 每个外周期固定运行 10 代 NSGA-II；
- 至少运行 3 个外周期，最多 10 个；
- 达到基本候选数量后，如果连续 3 个周期中 VAE 原始样本达到目标性质与过滤条件的
  比例、跨周期 Pareto 超体积和模型采用情况都没有明显改善，则提前停止；
- 最后一个允许周期不再训练无法由后续周期验证的新 VAE。

## 数据和配置

```text
configs/
├── pretrain_uniref.json   # Transformer-VAE 预训练
├── mic_cnn.json           # 六菌种 MIC-CNN 训练
├── iterative_nsga2.json   # 正式外周期、NSGA-II、精英、g(z) 与 VAE 更新
└── smoke.json             # 可选小规模流程检查
```

- `data/uniref-cropped.csv`：约 450 万条短蛋白片段，仅用于 VAE 无监督预训练和更新回放。
- `data/{EC,EF,ES,KP,PA,SA}.csv`：用于训练菌种条件化 MIC-CNN。
- UniRef 文件超过 GitHub 单文件限制，不随仓库上传，运行前需自行放到上述路径。

## 环境准备

```bash
conda activate iter
python -m pip install -r ./requirements-iter.txt

python ./external/setup_external_predictors.py --create-venvs
```

外部模型下载位置：

```text
external/hemopi2/Model/HemoPI2_reg.sav
external/peptide_dashboard/sol-rnn/model_weights.h5
external/toxinpred3/model/toxinpred3.0_model.pkl
```

## 运行方式

完整运行：

```bash
conda activate iter
./run.sh
```

脚本自动扫描已有实验并选择下一个编号。例如已有 `experiment_01` 和
`experiment_02` 时，本次结果写入 `outputs/experiment_03/`。也可以手动指定：

```bash
./run.sh --experiment experiment_05
```

指定目录中已有结果时，脚本会停止，避免覆盖。

分步运行：

```bash
./run_stage.sh vae experiment_05       # UniRef 预训练 Transformer-VAE
./run_stage.sh mic experiment_05       # 训练六菌种 MIC-CNN
./run_stage.sh generate experiment_05  # 正式外周期生成
```

指定 GPU：

```bash
CUDA_VISIBLE_DEVICES=1 ./run.sh
```

当前流程按单个 TensorFlow 进程运行，默认使用一块 GPU；没有实现多 GPU 数据并行。
一键脚本会设置随机种子和 TensorFlow 确定性选项，并拒绝写入非空正式输出目录。

可选检查：

```bash
./run.sh --with-tests
./run.sh --with-smoke
./run.sh --with-audit
./run.sh --dry-run
```

## 输出

新流程写入：

```text
outputs/experiment_NN/
├── training/                         # 训练结果
│   ├── vae/
│   │   ├── encoder.keras
│   │   ├── decoder.keras
│   │   ├── vae_training_log.csv
│   │   └── vae_metadata.json
│   └── mic/
│       ├── mic_cnn.keras
│       ├── metadata.json
│       ├── training_log.csv
│       └── split_manifest.csv
├── generation/                       # 最终生成结果
│   ├── final_candidates.fasta
│   ├── final_candidates.csv
│   └── run_summary.json
└── intermediate/                     # 中间计算结果
    ├── reproducibility/
    ├── resolved_config.json
    ├── predictions.sqlite
    └── cycles/
        └── cycle_NNN/
            ├── generation_000.csv
            ├── generation_history.json
            ├── pareto_candidates.csv
            ├── elite_selection.json
            ├── vae_update_elites.fasta
            ├── property_surrogate_training_data.csv
            ├── vae_candidate/
            └── vae_update_result.json
```

`intermediate/cycles/` 中的 Pareto 序列是各周期的阶段性结果。
`generation/final_candidates.fasta` 是跨周期汇总、去重并重新保留非支配关系后的最终候选；
`generation/run_summary.json` 给出最终采用的 Encoder、Decoder、`g(z)`、实际周期数和停止原因。

## 代码结构

```text
./
├── run.sh / run_stage.sh
├── train.py / train_mic.py / gen_iter.py
├── configs/                  # 输入配置
├── predictors/               # MIC-CNN 与三个外部预测器适配器
├── vae/
│   ├── seq_vae.py            # 小型 Transformer-VAE
│   ├── property_surrogate.py # 三输出 g(z)、相似组拆分与验证
│   ├── vae_update.py         # 精英选择、性质感知更新与模型比较
│   └── decoder_utils.py
├── nsga2/                    # 离散 NSGA-II、评分、进度与缓存
├── sequence/                 # 序列编解码、特征、约束和修复
├── external/                 # 外部预测器源码、权重与安装脚本
└── validation/               # 可选审查、测试与 Smoke
```
