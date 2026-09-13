# SCTH-AMP 数据集概述

本文件面向论文撰写与结果复核，概述 SCTH-AMP 在当前项目快照中使用的序列、性质标签、基准划分及比较参考数据。所有数量均来自本目录的处理结果或报告；若论文使用其他实验快照，应以对应快照的 `data/reports/` 文件为准。

## 一句话概述

SCTH-AMP 使用大规模天然短肽序列预训练 Transformer-VAE 和性质编码器；以整合后的 MIC 与 HC50 标签训练双性质预测器；以 QMAP 固定测试集及 60% 序列同一性屏蔽建立独立评估；在外周期中仅将通过预测、质量与多样性选择的生成候选反馈用于 VAE 更新。

## 目录与数据流

```text
data/
├── raw/                         原始或固定版本的上游数据
│   ├── pretraining/             UniRef 裁剪序列与 AMPSphere v2021-03
│   └── properties/              QMAP/DBAASP、本地 MIC、HemoPI2、real-AMP
├── processed/                   清洗、去重后供模型直接读取的表
│   ├── pretraining/             VAE 与性质 Encoder 预训练序列
│   └── properties/              统一的 MIC 与 HC50 标签
├── splits/                      QMAP 测试集、开发集与同源排除清单
└── reports/                     来源、样本量、冲突与校验记录
```

核心处理脚本：

- 预训练数据构建：[prepare_data.py](/data/zzt/t233/0-amp_clad/amp_iterative_gen/prepare_data.py)
- 性质标签整合与划分：[prepare_property_data.py](/data/zzt/t233/0-amp_clad/amp_iterative_gen/prepare_property_data.py)
- VAE 预训练配置：[pretrain_vae.json](/data/zzt/t233/0-amp_clad/amp_iterative_gen/configs/pretrain_vae.json)
- 性质 Encoder 预训练配置：[pretrain_properties.json](/data/zzt/t233/0-amp_clad/amp_iterative_gen/configs/pretrain_properties.json)
- 外周期生成与 VAE 更新配置：[iterative_generation.json](/data/zzt/t233/0-amp_clad/amp_iterative_gen/configs/iterative_generation.json)

## 数据集总表

| 数据集/文件 | 当前规模 | 用途 | 是否直接用于监督性质训练 |
| --- | ---: | --- | --- |
| `processed/pretraining/short_peptides.csv` | 4,134,697 条去重序列 | Transformer-VAE 预训练 | 否 |
| `processed/pretraining/ampsphere_short.csv` | 592,082 条去重序列 | 性质 Encoder 无监督预训练；外周期 replay 序列池 | 否 |
| `processed/properties/mic.csv` | 15,682 条唯一“序列—菌种” MIC 标签 | 菌种条件 MIC 回归模型 | 是 |
| `processed/properties/hc50.csv` | 2,151 条唯一序列 HC50 标签 | HC50 回归模型 | 是 |
| `splits/qmap_split_0.csv` | 5,832 开发 / 1,270 测试 / 382 同源排除 | 当前默认 QMAP 基准划分 | 是，按角色使用 |
| `raw/properties/real_amp/` | APD 3,307 条原始记录；DRAMP 13,537 条原始记录 | 已知天然 AMP 参照，用于结果图中的新颖性与性质比较 | 否 |

表中“当前规模”指文件中的数据行数或报告中的唯一标签数，不等同于每次模型训练实际读入的批次数。MIC 的一条标签由“序列 + 指定菌种”定义；同一序列对不同菌种可保留多个 MIC 标签。

## 1. 无监督预训练序列

### 数据来源与构建

VAE 预训练集由本地裁剪 UniRef 序列和固定版本 AMPSphere 序列合并而成：

- `raw/pretraining/uniref-cropped.csv`：本地提供的 UniRef 裁剪序列。当前处理元数据记录其文件哈希，但**没有记录原始 UniRef 发布版本或检索日期**；论文中不得将其描述为某个未经核实的 UniRef release。
- `raw/pretraining/AMPSphere_v.2021-03.faa.gz`：AMPSphere v2021-03 固定发布版。下载地址与 MD5 固定在 [prepare_data.py](/data/zzt/t233/0-amp_clad/amp_iterative_gen/prepare_data.py) 中。

构建规则如下：

1. 仅接受 20 种标准氨基酸 `ACDEFGHIKLMNPQRSTVWY`；
2. 仅保留长度 1–40 aa 的序列；
3. 不补长、不截断；
4. 在各来源内部去重，并在合并后再次去重。

当前构建报告为 [short_peptides.json](/data/zzt/t233/0-amp_clad/amp_iterative_gen/data/processed/pretraining/short_peptides.json)：

- UniRef：读取 4,500,000 条记录，接受 3,543,633 条记录；去重后为 3,542,649 条唯一序列；
- AMPSphere：读取 863,498 条记录，接受并去重后为 592,082 条唯一序列；
- 两来源有 34 条交叉重复；最终合并得到 4,134,697 条唯一序列。

### 在模型中的角色

- `short_peptides.csv`：用于 Transformer-VAE 预训练。当前配置使用 1–40 aa、2% 验证集比例与固定随机种子 7。
- `ampsphere_short.csv`：用于性质 Encoder 的掩码式无监督预训练；当前配置的验证集比例为 5%、掩码比例为 15%、随机种子为 23。
- 外周期 VAE 更新时，从 `ampsphere_short.csv` 构造容量为 4,096 的 replay pool，以减轻仅微调反馈候选造成的分布遗忘。它不是 MIC 或 HC50 的监督标签来源。

## 2. MIC 与 HC50 监督标签

### 上游来源

性质标签通过 [prepare_property_data.py](/data/zzt/t233/0-amp_clad/amp_iterative_gen/prepare_property_data.py) 整合，原始来源为：

- `raw/properties/qmap/`：固定 revision `cf5ff24fd963f293ff4bc24e5933b411bec1bf33` 的 QMAP Benchmark 2025 文件，包括 `dbaasp.json` 与 5 个 `benchmark_split_*.json`；构建过程对文件 SHA256 进行验证。
- `raw/properties/current_mic/`：本地 MIC 扩展数据，覆盖 *E. faecium*、*E. coli*、*K. pneumoniae*、*P. aeruginosa*、*S. aureus* 和 *S. epidermidis*。其扩展报告记录了 DRAMP 3.0 与当前 DBAASP 记录的补充情况。
- `raw/properties/hemopi2/`：固定提交 `2b67a5c85422b25ae847100ebaa81ad586950928` 的 HemoPI2 数据，用于 HC50 标签补充；许可证为 GPL-3.0。

### 标准化、过滤与冲突处理

性质数据构建遵循下列规则：

1. 保留长度 5–60 aa、线性、未修饰、仅含标准大写氨基酸的单体肽；带有非标准残基、端基修饰、键连/无效键或超出长度范围的记录被排除。
2. MIC 的训练目标为 `log10(MIC_uM)`；存储表保留统一后的 `MIC_uM`。重复的本地观测在对数尺度上取中位数后转换回 µM。
3. HC50 以 `HC50_uM` 存储；本地重复记录也按正值共识规则整合。
4. QMAP 与本地来源存在精确重叠时，优先采用 QMAP 共识标签；本地来源仅补充 QMAP 缺失的键。不同来源的冲突值不会直接平均，而是完整写入 `reports/label_conflicts.csv`。

当前整合结果见 [property_data.json](/data/zzt/t233/0-amp_clad/amp_iterative_gen/data/reports/property_data.json)：

- MIC：12,350 条 QMAP 标签与 3,332 条新增本地标签，合计 15,682 条；共有 3,662 条来源冲突被记录。
- HC50：644 条 QMAP 标签与 1,507 条新增 HemoPI2 标签，合计 2,151 条；共有 118 条来源冲突被记录。
- 全部属性冲突记录数为 3,780。

当前 MIC 模型覆盖 9 个菌种：*Acinetobacter baumannii*、*Enterobacter cloacae*、*Enterococcus faecalis*、*Enterococcus faecium*、*Escherichia coli*、*Klebsiella pneumoniae*、*Pseudomonas aeruginosa*、*Staphylococcus aureus* 和 *Staphylococcus epidermidis*。因此，论文中应明确 MIC 是**菌种条件性**预测任务，不应将不同菌种的 MIC 标签混为单一序列标签。

## 3. 基准划分与独立性控制

每个 `splits/qmap_split_N.csv` 为序列角色清单，包含：

- `test`：固定 QMAP 测试序列；
- `development`：可用于训练与验证的序列；
- `excluded_similar`：不进入开发集的序列，因为其与相应测试集的全局序列同一性达到或超过 0.60。

QMAP 提供的 5 个 `benchmark_split_N.json` 是**五份独立的基准测试集，而不是五折交叉验证折**。当前各划分的角色数量为：

| QMAP 划分 | development | test | excluded_similar |
| --- | ---: | ---: | ---: |
| split 0（当前默认） | 5,832 | 1,270 | 382 |
| split 1 | 5,809 | 1,202 | 339 |
| split 2 | 5,624 | 1,442 | 353 |
| split 3 | 5,693 | 1,519 | 275 |
| split 4 | 5,454 | 1,419 | 487 |

模型训练应仅使用所选划分中的 `development` 角色；`test` 只能用于最终报告；`excluded_similar` 不得回流到开发集。若论文声称结果跨划分稳健，应分别在五份 QMAP 测试集上按相同流程训练和评估，而不是将它们当作五折交叉验证的不同折。

## 4. 外周期反馈与生成阶段的数据使用

外周期并不直接将全部生成序列用于 VAE 更新。生成候选首先经过 MIC/HC50 预测、预测不确定性与支持域检查、序列规则和多样性控制；仅被选择为 feedback candidates 的肽用于 VAE 更新。当前配置还规定：

- 候选生成长度为 1–40 aa；
- 优化目标的阈值为 MIC 10 µM 与 HC50 100 µM；
- VAE 更新混合当前反馈候选、历史反馈候选和 AMPSphere replay 序列；
- 当前/历史反馈候选的目标比例各为 0.25；当无历史候选时，当前候选比例为 0.50。

这些规则是生成与模型更新流程的一部分，不应被描述为额外的独立湿实验标签。

## 5. real-AMP 与 DBAASP 参考集合

`raw/properties/real_amp/` 保存 APD 2024 natural AMPs 与 DRAMP 3.0 natural AMPs 的 FASTA 快照，来源与 SHA256 记录在 [SOURCE_INFO.json](/data/zzt/t233/0-amp_clad/amp_iterative_gen/data/raw/properties/real_amp/SOURCE_INFO.json)。该数据用于结果与讨论中的已知 AMP 参照，例如：

- 最终候选的序列新颖性（最近邻序列差异）；
- 肽长、电荷、等电点、疏水性、疏水比例和疏水矩分布比较；
- 二肽组成差异分析。

real-AMP 参照集不是当前 VAE、MIC 或 HC50 预测器的监督训练标签。用于作图时会按图脚本的规定进行标准氨基酸过滤、长度限制与去重；因此，图中的有效 `n` 可能小于两个原始 FASTA 文件的记录总数。DBAASP 亦可作为单独参考，但其与 real-AMP 合并参考集存在来源重叠，二者不能被视为相互独立的验证集合。

## 6. 供论文写作模型使用的表述边界

可据本 README 撰写“数据集”“数据预处理”或“模型训练数据”小节，但应遵守以下边界：

- 可以陈述数据来源、版本、处理规则、标签数、QMAP 划分与同源排除阈值。
- 不应把模型预测值或筛选阈值写成实验测定结果。
- 不应把 APD/DRAMP real-AMP 参考比较描述为独立外部活性验证；它们用于序列空间和理化性质参照。
- 不应将本地 `uniref-cropped.csv` 指定为某个 UniRef 版本，除非补充可核验的上游元数据。
- MIC 与 HC50 的训练样本量、预测器性能及最终候选数量应对应具体实验快照；本文列出的是当前项目数据快照的处理规模。

## 7. 可追溯性文件

论文写作或复核时，优先读取以下文件：

- [预训练集构建元数据](/data/zzt/t233/0-amp_clad/amp_iterative_gen/data/processed/pretraining/short_peptides.json)
- [性质数据构建报告](/data/zzt/t233/0-amp_clad/amp_iterative_gen/data/reports/property_data.json)
- [MIC 扩展来源报告](/data/zzt/t233/0-amp_clad/amp_iterative_gen/data/reports/mic_expansion_report.json)
- [标签冲突清单](/data/zzt/t233/0-amp_clad/amp_iterative_gen/data/reports/label_conflicts.csv)
- [real-AMP 来源元数据](/data/zzt/t233/0-amp_clad/amp_iterative_gen/data/raw/properties/real_amp/SOURCE_INFO.json)
- [HemoPI2 来源与许可证元数据](/data/zzt/t233/0-amp_clad/amp_iterative_gen/data/raw/properties/hemopi2/SOURCE_INFO.json)
