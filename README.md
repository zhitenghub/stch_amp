# 可迭代短抗菌肽生成

本项目不预设某个固定目标肽长。预训练输入保留自然长度不超过 40 aa 的序列，
Transformer-VAE 从其终止位置学习输出长度；40 aa 同时是 Decoder 张量宽度和
生成上限，不是期望生成长度。项目同时优化：

- 多菌种 MIC：越低越好；
- HC50：越高越好。

核心由 Transformer-VAE、可微分性质预测器和平滑 Tchebycheff 引导组成。
所有输出都是计算候选，必须通过 MIC 和溶血实验确认。

## 全流程

```text
UniRef短肽 + AMPSphere短肽 ─> 预训练 Transformer-VAE

AMPSphere短肽 ─> 无监督预训练性质 Encoder
QMAP + 本地MIC标签 ──────────> 菌种条件 MIC 模型组合
QMAP + HemoPI2 HC50 ─────────> HC50 模型组合

每个外周期：
VAE采样z
  ↓
5个偏好方向的平滑Tchebycheff梯度调整z
  ↓
Decoder生成序列，MIC/HC50模型评分
  ↓
分别选择最终候选与质量—多样性反馈候选
  ↓
25%本周期反馈 + 25%历史反馈 + 50%真实AMP回放，更新VAE
  ↓
进入下一外周期
```

性质 Encoder 的无监督预训练只使用 AMPSphere 短肽。MIC 和 HC50 模型各自从同一
份预训练 Encoder 开始训练，并分别使用 3 个随机种子组成模型组合。模型可直接接收
Decoder 的氨基酸概率，因此梯度能够传回潜变量和 VAE。

## 性质数据与评估

QMAP 与原有数据先经过统一整理，再用于监督训练：

- MIC：15,682 个唯一“序列—菌种”标签；
- HC50：2,151 条唯一序列标签；
- 精确重叠时优先采用 QMAP 共识值，本地数据只补充 QMAP 缺少的标签；
- 所有冲突保存在 `data/reports/label_conflicts.csv`，不混合求平均。

MIC 使用菌种条件回归，目标为 `log10(MIC/μM)`。训练和广谱评分均覆盖 9 个数据量
较充分的菌种：

```text
Acinetobacter baumannii, Enterococcus faecalis, Enterococcus faecium,
Enterobacter cloacae, Escherichia coli, Klebsiella pneumoniae,
Pseudomonas aeruginosa, Staphylococcus aureus,
Staphylococcus epidermidis
```

不能把 QMAP 的全部菌种直接混成一个无菌种 MIC 标签：同一条肽对不同菌种的 MIC
本来就可能不同，直接合并会制造互相矛盾的监督信号。其他稀疏菌种仍保留在 QMAP
原始文件中，但不进入当前模型。

默认使用 `qmap_split_0.csv` 作为固定测试集。与测试序列全局序列一致性达到 60%
及以上的候选会从开发集排除，剩余开发数据再按序列相似性分为训练集和验证集。
QMAP 提供的 5 份测试集彼此重叠，并不是五折交叉验证；论文正式报告时应使用相同
配置分别训练 5 次并汇总结果。

当前性质阈值为 `MIC ≤ 10 μM`、`HC50 ≥ 100 μM`。达到阈值后收益逐渐饱和，避免
优化器继续追逐不可信的极端预测值。模型还记录组合分歧和训练数据支持距离。

## Tchebycheff 引导

两个目标统一为越小越好，并使用 5 个偏好方向：

```text
(MIC, HC50) = (0.20, 0.80), (0.35, 0.65), (0.50, 0.50),
              (0.65, 0.35), (0.80, 0.20)
```

它们覆盖“更重视低 MIC”到“更重视高 HC50”的折中。每次只调整 `z`，Decoder 和
性质模型参数保持不变；解码后再进行正式评分和筛选。

每个外周期：

- 每批提出 2,048 条序列；
- 每个外周期至少提出 4,096 条，再从更大的候选池中选择；
- 潜空间引导按 512 条分片，可分配到全部可见 GPU；
- 目标保留 1,000 条合格、唯一且多样的最终候选，并从完整评分池中独立
  选择 1,000 条质量—多样性反馈候选；
- 最终候选仍以严格双目标候选优先；反馈候选则在既有质量门槛内按
  DBAASP 固定组成簇轮换，并在每个簇内部优先严格双目标候选；
- 仍然排除序列一致性达到 80% 及以上的近重复候选；
- 最多提出 20,000 条，不降低标准，也不用重复序列补数。

## VAE 更新与停止

Decoder 将填充类别作为终止信号。预训练和外周期更新都同时学习氨基酸区域与终止
区域，生成时以首个预测终止位置确定长度，不再从人工区间均匀抽取长度，也不会为了
满足长度区间而随机补长或截短。Decoder 始终在完整 40 位张量上自然终止；所有原始
输出（包括重复和空序列）先写入批次评分表并纳入长度统计。

`1–40 aa` 是预训练、真实 AMP 回放、MIC/HC50 评分和最终候选的共同适用域。
反馈选择在 `11–20 aa`、`21–30 aa`、`31–40 aa` 三个长度层中按 60%/30%/10%
设置软目标；长度 1–10 aa 的严格达标序列仍可保存为最终候选，但不反馈训练，因为
预训练数据在这一范围极少。每周期同时报告长度层实际数量、覆盖缺口和撞到 40 aa
Decoder 上限的比例。旧版 VAE 没有学习终止区域，或使用了其他训练长度域，不能用于
这一生成方式；修改后必须先重新运行 VAE 与性质 Encoder 预训练。

```text
L_pretrain = L_reconstruction + beta × L_KL

L_update = L_reconstruction + beta × L_KL
           + lambda × L_smooth_Tchebycheff
```

正常更新数据由 25% 本周期候选、25% 历史候选和 50% `ampsphere_short.csv` 回放组成。
首周期没有历史候选时，使用 50% 本周期候选和 50% 回放。本周期和历史候选计算完整
更新损失；回放样本只计算重构与 KL。历史候选按 5 个性质偏好方向均衡缩减，并优先
保留各方向中组成多样性排序靠前的候选。下一周期使用的 256 个潜空间中心也按 5 个
偏好方向均衡选择，不再随机抽取。

生成开始前，从固定版本 DBAASP 中筛选 1–40 aa、线性、未修饰、标准氨基酸且具有
目标活性记录的序列，拟合 8 个固定组成参考簇。DBAASP 只定义参考簇，不参与 VAE
大规模预训练或真实序列回放。反馈候选先满足既有基础约束、MIC/HC50 近阈值、
不确定性和 OOD 门槛，再按长度层及固定簇轮换抽取；每个簇内部严格达标候选优先。
缺少合格候选的长度层或簇不会触发降标或重复填充，其空缺由其他合格候选软回填并
记录覆盖缺口。

流程至少运行 3 个、最多运行 20 个外周期。固定 1,024 个潜变量的 Tchebycheff
损失单周期下降不足 0.002 时记为一次未明显改善，连续 3 个周期未明显改善则停止。

## 数据目录

`data/` 包含不同阶段的数据，并非所有文件都会直接送入训练：

```text
data/
├── raw/                         # 原始来源，只用于重建训练表
│   ├── pretraining/             # UniRef、AMPSphere
│   └── properties/
│       ├── current_mic/         # 原有六菌种标签
│       ├── hemopi2/             # HemoPI2连续HC50与许可证
│       └── qmap/                # 固定版本QMAP，自动下载
├── processed/                   # 模型直接读取的数据
│   ├── pretraining/             # VAE和性质Encoder预训练表
│   └── properties/              # 统一去重后的MIC、HC50表
├── splits/                      # QMAP固定测试集与同源排除结果
└── reports/                     # 数据量、冲突和来源报告
```

`external/` 不再存放训练数据，只保留第三方来源说明。详细目录说明见
`data/README.md`。

大型原始数据和可重建的派生表不上传 Git。首次运行前需自行放置：

```text
data/raw/pretraining/uniref-cropped.csv
```

安装依赖并准备全部数据：

```bash
conda activate iter
python -m pip install -r requirements-iter.txt

python prepare_data.py download-ampsphere
python prepare_data.py build
./run_stage.sh property-data experiment_00
```

`prepare_property_data.py` 固定 QMAP 版本与 SHA256，不覆盖已有文件。`run.sh` 在 QMAP
完全缺失时会自动下载并构建；如果只缺少部分文件，则停止并提示，避免混用不同版本。

## 运行

在项目根目录执行：

```bash
conda activate iter
CUDA_VISIBLE_DEVICES=1 ./run.sh
```

指定多张 GPU 或实验名称：

```bash
CUDA_VISIBLE_DEVICES=1,3 ./run.sh
CUDA_VISIBLE_DEVICES=0,1,2,3 ./run.sh --experiment experiment_05
```

分步运行：

```bash
./run_stage.sh data experiment_05
./run_stage.sh property-data experiment_05
./run_stage.sh vae experiment_05
./run_stage.sh property-pretrain experiment_05
./run_stage.sh properties experiment_05
./run_stage.sh generate experiment_05
```

## 输出

```text
outputs/experiment_NN/
├── training/                    # VAE、性质Encoder、MIC和HC50模型
├── intermediate/                # 各周期候选、更新记录和复现信息
└── generation/
    ├── all_candidates.csv
    ├── final_candidates.csv
    ├── final_candidates.fasta
    └── run_summary.json
```

`final_candidates.*` 保存主模型和独立复核模型均满足 MIC 与 HC50 阈值的最终计算候选。

## 代码结构

```text
prepare_data.py                  # 构建短肽预训练数据
prepare_property_data.py         # 下载QMAP并统一MIC/HC50数据
train.py                         # Transformer-VAE预训练
train_properties.py              # MIC与HC50模型训练
gen_iter.py                      # 外周期生成与VAE更新
generation/                      # 候选评分、筛选、缓存和停止判断
predictors/                      # 可微分性质模型
vae/                             # Transformer-VAE和Tchebycheff引导
sequence/                        # 序列编码、约束和相似性处理
configs/                         # 输入配置
validation/                      # 单元测试
```
