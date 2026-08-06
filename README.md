# 可迭代短抗菌肽生成

本项目生成 11–19 aa、推荐长度约 15 aa 的短抗菌肽，以多菌种 MIC 和连续 HC50
为两个优化目标。Transformer-VAE、可微分性质预测器和平滑 Tchebycheff 引导构成
一个周期性更新流程。

所有输出都是计算候选，必须通过 MIC 和溶血实验确认。

## 方法

```text
11–19 aa UniRef ─┐
                 ├─去除完全重复序列─> short_peptides.csv ─> 预训练 Transformer-VAE
11–19 aa AMPSphere┘

11–19 aa AMPSphere ─> 掩码氨基酸预训练 ─> 性质 Transformer Encoder
                                             ├─六菌种 MIC 标签 ─> MIC 模型组合
                                             └─连续 HC50 标签 ─> HC50 模型组合

每个外周期：
VAE 采样 z
  ↓
5 个偏好方向的平滑 Tchebycheff 梯度调整 z
  ↓
Decoder 生成序列，MIC/HC50 模型评分
  ↓
筛选满足性质、可靠性和多样性要求的候选
  ↓
50% 本周期候选 + 30% 历史优质候选 + 20% 短肽回放，小步更新 VAE
  ↓
进入下一外周期
```

性质 Encoder 的无监督预训练只使用 AMPSphere 短肽。MIC 和 HC50 模型分别加载同一
份预训练权重，再用各自标签独立训练；两类模型都训练 3 个不同随机种子的成员。
它们接收 Decoder 的氨基酸概率矩阵，因此梯度可以传回潜变量和 VAE。

MIC 使用菌种条件回归，标签满足：

```text
log10(MIC/μM) = -Activity
```

HC50 使用 HemoPI2 的连续标签。优化时采用保守的模型组合预测，并让 MIC 和 HC50
达到目标后收益逐渐饱和，减少对极端预测值的追逐。当前性质目标为
`MIC ≤ 16 μM`、`HC50 ≥ 100 μM`；结果同时记录模型分歧和训练数据支持距离。

## Tchebycheff 引导

两个目标统一为越小越好，并使用 5 个偏好方向：

```text
(MIC, HC50) = (0.20, 0.80), (0.35, 0.65), (0.50, 0.50),
              (0.65, 0.35), (0.80, 0.20)
```

不同方向覆盖“更重视低 MIC”到“更重视高 HC50”的折中。每次只调整 `z`，Decoder
和性质模型权重保持不变；得到候选后再进行正式评分和筛选。

外周期监测使用固定的 1,024 个潜变量。只有通过基础规则、实际得到性质预测值的序列
进入监测；候选筛选使用的约 1,000 硬性惩罚不计入监测损失。每条监测序列分别按 5 个
偏好计算 Tchebycheff 损失，5 个结果等权平均。该损失越低，表示低 MIC 与高 HC50 的
综合折中越好；同时单独记录 MIC 和 HC50 目标均值，便于判断两项性质各自的变化。

每个外周期按以下规则生成：

- 每批提出 2,048 条序列；
- 潜空间引导固定按 128 条分片，并分配到全部可见 GPU；
- 目标保留 1,000 条合格、唯一且多样的候选；
- 最多提出 20,000 条；不足 1,000 条时保留实际合格数量，不降低标准、不复制补数。

## VAE 更新与停止

VAE 预训练损失：

```text
L_pretrain = L_reconstruction + beta × L_KL
```

外周期更新损失：

```text
L_update = L_reconstruction + beta × L_KL
           + lambda × L_smooth_Tchebycheff
```

正常更新数据由 50% 本周期候选、30% 历史优质候选和 20%
`short_peptides.csv` 回放组成。历史候选是同一次运行中较早周期产生、通过筛选并按
5 个偏好方向保持多样性的计算候选；它们不代表实验确认的 AMP。首周期或没有可用
历史候选时，使用 60% 本周期候选和 40% 回放。
历史候选不足目标数量时不重复凑数，缺额由本周期候选补足。

本周期和历史候选均计算完整更新损失，并沿用筛选时的偏好方向；回放样本只计算重构
与 KL。这些比例表示训练样本构成，不是损失权重。每次更新的实际数量、比例和各偏好
数量记录在 `vae_update/update_metadata.json`。

流程至少运行 3 个、最多运行 20 个外周期。固定样本的 Tchebycheff 损失单周期下降
不足 0.002 时记为一次未明显改善，连续 3 个周期未明显改善则提前停止。目标达标率、
基础可行率和独立 CNN 结果继续记录，但不参与停止判断。

## 准备数据

下载固定版本的 AMPSphere，并构建短肽数据：

```bash
conda activate iter
python prepare_data.py download-ampsphere
python prepare_data.py build
```

生成：

```text
data/pretraining/
├── ampsphere_short.csv   # 性质 Encoder 无监督预训练
├── short_peptides.csv    # VAE 预训练与外周期回放
└── short_peptides.json   # 数据量、长度分布、版本和校验信息
```

`short_peptides.csv` 是有效 UniRef 和 AMPSphere 短肽的直接合并结果，只删除跨来源的
完全重复序列，不按来源降采样。

其他标签数据：

- `data/{EC,EF,ES,KP,PA,SA}.csv`：六菌种 MIC；
- `external/hemopi2/Dataset/`：连续 HC50 训练与独立测试。

## 运行

安装依赖后执行完整流程：

```bash
conda activate iter
python -m pip install -r requirements-iter.txt
CUDA_VISIBLE_DEVICES=1 ./run.sh
```

需要多卡时直接列出任意数量的 GPU，例如：

```bash
CUDA_VISIBLE_DEVICES=1,3 ./run.sh
CUDA_VISIBLE_DEVICES=0,1,2,3 ./run.sh
```

生成阶段会自动使用可见 GPU，实际并行数是“可见 GPU 数”和“当前批次分片数”的
较小值。当前配置的 128 条引导分片不会随 GPU 数改变：一张卡顺序处理，多张卡
并行处理，因此无需在配置中填写 GPU 编号。VAE 和性质模型训练仍使用 TensorFlow
的主逻辑 GPU；多卡加速主要作用于计算量最大的潜空间引导。
若单卡显存仍不足，只需降低 `generation.guidance_batch_size`，无需改变每批候选总数。

脚本自动创建下一个 `outputs/experiment_NN/`。也可以指定名称：

```bash
CUDA_VISIBLE_DEVICES=1 ./run.sh --experiment experiment_05
```

分步运行：

```bash
./run_stage.sh data experiment_05
./run_stage.sh vae experiment_05
./run_stage.sh property-pretrain experiment_05
./run_stage.sh properties experiment_05
./run_stage.sh generate experiment_05
```

固定随机种子和 TensorFlow 确定性设置由程序与配置统一处理。

## 输出

```text
outputs/experiment_NN/
├── training/
│   ├── vae/
│   ├── property_pretraining/
│   └── properties/
├── intermediate/
│   ├── cycles/cycle_NNN/
│   ├── predictions.sqlite
│   └── reproducibility/
└── generation/
    ├── all_candidates.fasta
    ├── all_candidates.csv
    ├── all_candidates_audited.csv
    ├── final_candidates.fasta
    ├── final_candidates.csv
    └── run_summary.json
```

- `training/`：VAE、性质 Encoder、MIC 和 HC50 模型及训练指标；
- `intermediate/`：各周期候选、评分、VAE 更新记录和预测缓存；
- `generation/all_candidates.*`：跨周期去重后的全部候选及独立 CNN 复核；
- `generation/final_candidates.*`：主模型保守预测与独立 CNN 均满足
  MIC ≤ 16 μM、HC50 ≥ 100 μM 的最终计算候选；
- `generation/run_summary.json`：运行摘要。所有预测候选仍需湿实验确认。

## 代码结构

```text
./
├── prepare_data.py          # 构建 11–19 aa 预训练数据
├── train.py                 # Transformer-VAE 预训练
├── train_properties.py      # MIC 与 HC50 模型训练
├── gen_iter.py              # 外周期生成与 VAE 更新
├── generation/              # 候选评分、筛选、缓存和停止判断
├── predictors/              # 性质 Encoder 与可微分性质模型
├── vae/                     # Transformer-VAE 和 Tchebycheff 引导
├── sequence/                # 序列编解码、约束和相似性处理
├── configs/                 # 输入配置
└── validation/              # 单元测试与可选验证
```
