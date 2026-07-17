# 可迭代的抗菌肽生成项目

本项目使用 UniRef 短蛋白序列预训练 VAE，再用冻结的性质预测模型和
NSGA-II 搜索抗菌效力、低溶血性及高溶解性兼顾的候选序列。NSGA-II
筛出的优质序列可用于小步更新 VAE，使后续周期的原始生成结果逐渐改善。

```text
UniRef-cropped ──→ 预训练 VAE ──→ 生成候选序列
                                      ↓
                     基本规则与 ToxinPred3 过滤
                                      ↓
                 MIC-CNN、HemoPI2、Sol-RNN 评分
                                      ↓
                       每周期运行 10 代 NSGA-II
                                      ↓
                     合并各周期的合格非支配序列
                         ↙                         ↘
            条件合适时小步更新 VAE             最终候选
                         ↓
                新旧 VAE 公平比较
                         ↓
              更好才用于下一周期
```

性质预测模型在整个生成过程中保持冻结，VAE 是唯一可能被更新的模型。
所有评分都是计算预测，最终序列仍需通过 MIC、溶血性、毒性等湿实验验证。

## 项目代码结构

入口脚本保留在项目根目录，内部实现按照功能分类。`configs/` 只保存运行配置，
`outputs/` 只保存可重新生成的运行结果，不存放项目源码。

```text
amp_iterative_gen/
├── run.sh                         # 一键执行完整流程
├── run_stage.sh                   # 分步执行 VAE、MIC 或生成阶段
├── train.py                       # UniRef VAE 预训练入口
├── train_mic.py                   # MIC-CNN 监督训练入口
├── gen_iter.py                    # 迭代生成总入口
├── config_io.py                   # JSON 配置读取与路径解析
├── reproducibility.py             # 随机种子与确定性计算设置
├── configs/                       # 正式配置与可选 Smoke 配置
├── data/                          # UniRef 与六类菌种训练数据
├── outputs/                       # 模型、候选序列、日志与预测缓存
├── external/                      # 外部预测器源码、权重与安装脚本
├── predictors/
│   ├── mic_model.py               # MIC-CNN 模型、数据处理与推理
│   ├── hemopi2.py                 # 溶血性预测适配器
│   ├── solrnn.py                  # 溶解性预测适配器
│   └── toxinpred3.py              # 毒性预测适配器
├── vae/
│   ├── seq_vae.py                 # 序列 VAE 结构与损失
│   ├── decoder_utils.py           # Decoder 氨基酸采样
│   └── vae_update.py              # 周期性小步更新与新旧 VAE 比较
├── nsga2/
│   ├── nsga2_search.py            # 离散 NSGA-II 搜索
│   ├── candidate_evaluator.py     # 三目标预测与过滤的统一入口
│   ├── iteration_progress.py      # 跨周期候选汇总和停止判断
│   └── prediction_cache.py        # SQLite 预测结果缓存
├── sequence/
│   ├── fasta_utils.py             # 序列读写与 token 编解码
│   ├── peptide_features.py        # 序列特征与低复杂度检查
│   └── sequence_constraints.py    # NSGA-II 序列规则与修复
└── validation/
    ├── audit_uniref.py            # 可选的 UniRef 数据质量审查
    ├── run_tests.sh               # 可选单元测试入口
    ├── run_smoke.sh               # 可选小规模流程验证
    └── test_*.py                  # 测试代码
```

## 优化目标与过滤

NSGA-II 同时最小化三个目标：

| 目标 | 预测工具 | 含义 |
| --- | --- | --- |
| F1 | 菌种条件化 MIC-CNN | `-BroadSpectrumActivity`，越小表示预测广谱抗菌效力越强 |
| F2 | HemoPI2 | `-log10(HC50_μM)`，越小表示预测溶血性越低 |
| F3 | MahLooL / Sol-RNN | `1 - P(soluble)`，越小表示预测溶解性越好 |

MIC-CNN 分别预测候选序列对 EC、EF、ES、KP、PA、SA 六类菌种的活性，再聚合为：

```text
BroadSpectrumActivity = 0.7 × 六类菌种标准化预测值的均值
                      + 0.3 × 六类菌种中的最低值
```

ToxinPred3 和基本序列规则用于过滤，不作为第四个优化目标。正式搜索限制为
19–40 aa，并检查标准氨基酸、复杂度、重复、疏水比例和净电荷等基本性质。

## 数据与配置

- `data/uniref-cropped.csv`：约 450 万条、长度 11–48 aa 的短蛋白片段，
  用于 VAE 无监督预训练；该数据已完成质量审计，正常复现时不必重复审计。
- `data/{EC,EF,ES,KP,PA,SA}.csv`：用于训练菌种条件化 MIC-CNN。
  其中 `Activity` 按“越大表示抗菌效力越强”的 pMIC-like 标签处理。
  原始数据缺少统一实验单位和完整菌株信息，因此 MIC-CNN 主要用于相对排序。

所有当前配置直接位于 `configs/`：

```text
configs/
├── pretrain_uniref.json  # VAE结构与预训练参数
├── mic_cnn.json          # MIC-CNN训练参数
├── iterative_nsga2.json  # NSGA-II、停止条件和VAE更新参数
└── smoke.json            # 可选的两周期小规模验证
```

## 环境准备

从仓库根目录执行：

```bash
cd /data/zzt/t233/0-amp_clad

conda run -n iter python -m pip install -r amp_iterative_gen/requirements-iter.txt

# 首次运行时下载并校验 HemoPI2、ToxinPred3 和 Sol-RNN，
# 同时创建两个版本隔离的预测环境
conda run -n iter python \
  amp_iterative_gen/external/setup_external_predictors.py --create-venvs
```

HemoPI2 与 ToxinPred3 的官方模型依赖不同版本的 scikit-learn，因此通过独立
Python 子进程运行。首次安装需要网络；安装脚本会固定并校验源码、模型和依赖
版本。第三方来源与许可证见 `THIRD_PARTY_NOTICES.md`。

下载并校验后的官方权重位于：

```text
amp_iterative_gen/external/hemopi2/Model/HemoPI2_reg.sav
amp_iterative_gen/external/peptide_dashboard/sol-rnn/model_weights.h5
amp_iterative_gen/external/toxinpred3/model/toxinpred3.0_model.pkl
```

## 一键完整运行

推荐使用一键脚本。它会依次训练 VAE、训练 MIC-CNN、运行正式迭代生成，
并保存依赖清单、输入校验值和配置快照：

```bash
cd /data/zzt/t233/0-amp_clad
amp_iterative_gen/run.sh
```

运行前必须保证 `amp_iterative_gen/outputs/full_repro_20260716/` 不存在或为空。
脚本不会覆盖或混用旧结果。

可选参数：

```bash
# 只显示将执行的命令，不开始训练
amp_iterative_gen/run.sh --dry-run

# 按需增加测试、两周期 Smoke 或 UniRef 审计
amp_iterative_gen/run.sh --with-tests
amp_iterative_gen/run.sh --with-smoke
amp_iterative_gen/run.sh --with-audit

# 示例：指定物理 GPU 1
CUDA_VISIBLE_DEVICES=1 amp_iterative_gen/run.sh
```

测试、Smoke 和重复审计都不是正式训练的必需步骤。多个可选参数可以组合使用。

## 分步运行

需要逐步观察结果时，按顺序执行：

```bash
cd /data/zzt/t233/0-amp_clad

# 1. 使用 UniRef 预训练 VAE
amp_iterative_gen/run_stage.sh vae

# 2. 使用六类菌种数据训练 MIC-CNN
amp_iterative_gen/run_stage.sh mic

# 3. 运行 VAE + NSGA-II 迭代生成
amp_iterative_gen/run_stage.sh generate
```

`run_stage.sh` 会自动使用 `iter` 环境，并在 Python 启动前设置固定随机性所需的
环境变量。一键运行和分步运行二选一，不要对同一输出目录重复执行两套流程。
分步脚本不会统一检查整个输出根目录，因此开始前也应确认目标目录为空；需要完整
保存复现信息时优先使用一键脚本。

## 每个迭代周期做什么

1. 当前 VAE 生成初始候选池，记录 NSGA-II 前的原始合格率。
2. 当前 VAE 使用固定潜向量、长度和随机种子额外生成 256 条监测样本，用于公平
   比较不同周期的 VAE 原始生成能力。
3. 以 64 条序列为种群运行 10 代离散 NSGA-II；每一代的新序列都重新经过过滤、
   三目标预测、非支配排序和拥挤距离选择。
4. 将本周期达到三个性质阈值的非支配序列与之前周期合并、去重，再保留跨周期
   非支配候选。
5. 如果本周期候选的数量、合格比例、目标改善、多样性和适用范围达到配置要求，
   则尝试更新 VAE；否则保留现有 VAE 并进入下一周期。

预测结果缓存在 `predictions.sqlite` 中。同一序列和同一预测器配置不必重复计算，
但缓存不会代替每一代的选择过程。

## VAE 如何更新

正式配置要求本周期供更新的非支配候选至少有 12 条，合格比例至少为 30%。单条
合格候选还需满足：

```text
BroadSpectrumActivity >= 0
HC50 >= 100 μM
P(soluble) >= 0.5
```

达到要求后，程序加载当前 VAE 权重，以约 20% 合格精英和 80% UniRef 回放样本
继续训练 3 个 epoch，同时更新 Encoder 和 Decoder。这属于小步微调，不会从随机
权重重新训练；损失仍为 VAE 的重建损失与 KL 损失。

更新首先检查独立 UniRef 留出集上的重建质量、生成唯一率和低复杂度比例。通过后，
新旧 VAE 使用相同的潜向量、目标长度和采样随机数各生成 256 条序列，再由冻结的
预测器评分。只有新 VAE 的合格率或三目标整体表现确实改善，且没有明显退化时，
才会替换当前 VAE；否则继续使用旧模型。

详细阈值以 `configs/iterative_nsga2.json` 为准。

## 何时停止

- 每个外层周期固定运行 10 代 NSGA-II。
- 外层至少运行 3 个周期，最多运行 10 个周期。
- 提前停止前，跨周期最终候选必须不少于 12 条。
- 从第二个周期开始与前一周期比较。如果连续 3 次同时出现以下情况，则停止：
  - 固定 256 条监测样本的合格率提升不足 1 个百分点；
  - 跨周期候选的三目标整体改善不足 1%；
  - 本周期没有采用新的 VAE。
- 一旦采用新 VAE，连续无进步次数清零，并至少再运行一个周期验证更新效果。
- 第 10 个周期后强制结束；第 10 个周期不会再更新 VAE，因为没有后续周期验证。

达到第 10 个周期时，即使最终候选不足 12 条也会结束，因此 12 条是提前停止的
必要条件，不是最终数量保证。

“三目标整体改善”由非支配候选集合的超体积衡量，只用于比较搜索进展，不代表
真实实验活性。

## 输出结果

正式运行结果写入：

```text
outputs/full_repro_20260716/
├── reproducibility/       # 环境、配置快照和输入校验值
├── pretrain_uniref/       # VAE预训练模型与日志
├── mic_cnn/               # MIC-CNN模型、测试指标与元数据
└── nsga2/
    ├── cycle_NNN/         # 各周期候选、评分、NSGA-II和VAE更新记录
    ├── predictions.sqlite # 冻结预测器的评分缓存
    ├── final_candidates.fasta
    ├── final_candidates.csv
    └── run_summary.json
```

最重要的文件：

- `final_candidates.fasta`：所有周期合并后的最终候选序列，不只是最后一个周期。
- `final_candidates.csv`：同一批序列的三个目标预测值及相关信息。
- `run_summary.json`：实际周期数、停止原因、最终 VAE 路径和各周期摘要。
- `cycle_NNN/vae_proposals.fasta`：该周期 NSGA-II 前的 VAE 原始候选。
- `cycle_NNN/pareto_candidates.csv`：该周期 NSGA-II 得到的非支配候选。
- `cycle_NNN/vae_update_result.json`：如果尝试更新 VAE，记录是否采用及原因。

这些序列是计算候选，不是已经实验确认的 AMP。

## 复现与注意事项

- 运行脚本会设置 Python、NumPy、Keras 和各阶段随机种子，并启用 TensorFlow
  确定性计算；相同代码、依赖和硬件下应可复现。
- 不同 GPU、CUDA 或 TensorFlow 版本之间不保证模型文件逐字节一致。
- 如果运行中断，应先将不完整的 `outputs/full_repro_20260716/` 改名保存或清空，
  再重新开始；程序会拒绝在非空正式目录中继续运行。
- 可选单元测试入口为 `amp_iterative_gen/validation/run_tests.sh`。
- UniRef 数据需要重新核实时，可使用 `run.sh --with-audit`；正常训练无需重复审计。
