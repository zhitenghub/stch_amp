# MIC 与 HC50 冻结评分管线

本目录仅负责在候选序列已经生成后，以相同的第三方冻结模型评价各方法。预测值不参与候选序列的重新筛选、排序或优化，也不把 MIC 与 HC50 合成为单一分数。

## 采用的模型

- MIC：Chung 等人的 esAMPMIC。ProtT5 残基嵌入与目标菌株的 84 维基因组特征共同输入 CNN、BiLSTM 和多分支模型，最终按 `0.3 × CNN + 0.4 × BiLSTM + 0.3 × multi-branch` 组合。分别报告 *S. aureus* ATCC 25923、*E. coli* ATCC 25922 和 *P. aeruginosa* ATCC 27853 的预测 MIC，单位为 μM；越低表示预测抗菌活性越强。
- HC50：HemoPI2 定量回归模型，报告预测 HC50（μM）；越高表示达到 50% 红细胞溶血所需浓度越高，即预测溶血安全性越好。

两者均为统一的计算评分器，不等同于新的、数据完全独立的湿实验验证。尤其是本项目的 HC50 训练标签曾整合 HemoPI2 相关数据，因此论文中应表述为“第三方冻结模型评分”，不能表述为“完全独立验证”。

## 环境

已创建的环境为：

```bash
source /data/zzt/app/miniconda3/etc/profile.d/conda.sh
conda activate mic_hc50
```

在另一台机器重建环境时执行：

```bash
conda create -n mic_hc50 python=3.8
conda activate mic_hc50
pip install -r compare/results/mic_hc50/analysis/requirements.txt
```

esAMPMIC、HemoPI2 与 ProtT5 的本地路径及固定版本写在 `config.json`。模型哈希会记录到每次运行的 `run.json`。PyTorch/ProtT5 与 TensorFlow/esAMPMIC 由入口脚本在两个独立进程中运行，以规避二者在当前服务器同一进程中的运行库冲突。

## 运行

在项目根目录运行当前实验：

```bash
python -m compare.results.mic_hc50.analysis.run --experiment experiment_15
```

若 `--experiment` 省略，默认使用 `config.json` 中的 `experiment_10`。建议始终显式
指定实验名。对后续实验，例如 `experiment_16`，只需保证存在：

```text
outputs/experiment_16/generation/final_candidates.csv
```

该文件至少应有 2,000 行，并包含 `sequence` 与 `tchebycheff_score`。程序按 `tchebycheff_score` 从小到大取本方法的前 2,000 条；第三方方法继续使用配置中固定的 2,000 条原生比较队列。若需要更换第三方队列，必须显式修改 `config.json`，不应静默混用不同重复实验。

同一实验目录已存在时，程序默认拒绝覆盖。确认需要重新生成这四个文件时使用：

```bash
python -m compare.results.mic_hc50.analysis.run --experiment experiment_15 --overwrite
```

## 输入边界

### experiment_05 全量 10000 条比较

在 `/data/zzt/t233/0-amp_clad` 运行以下单条命令，执行冻结模型评分及图4绘制：

```bash
conda run --no-capture-output -n iter python -m amp_iterative_gen.analysis.figure4_experiment05 all10000
```

该入口使用 `config_10000.json`，核对每组原始输入恰好 10000 条，并以
`use_all_eligible=true` 保留过滤后的全部序列，不排序、不补抽。超过 40 aa
直接舍弃；同时按 `minimum_length=3` 舍弃无法完整计算 HemoPI2 二肽和
三肽特征的序列（本次为 PepZOO 的 R、C、LC）。排除 HMAMP 和
SoftPrompt-MCLAMP，保留 Random 基线。LSTM 评价 9909 条、PepGAN 8932 条、
PepZOO 9997 条，其余六组各 10000 条，共 88838 条。
达标率的分母为各组实际评价数量。

新图及过滤统计位于 `outputs/experiment_05/analysis/figure_04_10000/`；
该目录的 `scoring/experiment_05/` 保存逐序列预测、MIC/HC50 汇总和模型校验。
原来的 2000 条比较结果保留。以下默认输入说明适用于旧固定队列配置。

只有由 20 种标准氨基酸组成且长度不超过 40 aa 的非空序列进入评分。超过 40 aa 的序列直接排除，不截断；排除数只记录在 `run.json`，不增加到最终结果表。当前队列中 LSTM 排除 26 条、PepGAN 排除 458 条。HMAMP 因现有本地重建输出不可信，未纳入本轮 MIC/HC50 比较。

## 输出

每个实验独立保存在：

```text
compare/results/mic_hc50/output/<experiment>/
├── predictions.csv
├── mic_summary.csv
├── hc50_summary.csv
└── run.json
```

- `predictions.csv`：必要的逐序列结果，列为 `method`、`sequence`、三个菌株的 MIC 和 `hc50_um`。
- `mic_summary.csv`：每种方法、每个菌株的样本数、中位数 MIC 与 IQR。
- `hc50_summary.csv`：每种方法的样本数、中位数 HC50 与 IQR。
- `run.json`：输入数量、排除数量、固定模型版本与 SHA-256、嵌入一致性校验和软件版本。

IQR 为第 75 百分位数减去第 25 百分位数。汇总表不计算三菌种 MIC 的平均值或最大值，也不计算 MIC/HC50 综合指标。

`compare/results/mic_hc50/analysis/cache/` 仅缓存由相同模型、预处理代码、配置和软件版本产生的逐序列结果，序列本身是逐行缓存键，便于新实验复用完全相同序列的预测；它不是论文输出。当模型资产、评分代码、配置或关键软件版本变化时，资产指纹会变化，旧缓存不会被调用。

## 绘图

使用冻结评分产生的 `predictions.csv` 绘制三组三种菌株 MIC 与 HC50 的方法比较图：

```bash
conda run -n iter python -m compare.results.mic_hc50.analysis.figures \
  --experiment experiment_15
```

输出保存在 `compare/results/mic_hc50/figures/<experiment>/`，每组同时提供矢量
PDF 和 450 dpi PNG：

- `mic_hc50_distributions`：纵向 letter-value（boxen）图，方法位于横坐标，纵坐标
  为 `log10(预测浓度/μM)`，刻度直接显示为 −1、0、1、2、3 等；多层箱体展示从
  四分位数逐步延伸到尾部的分位数；该图不绘制浓度阈值线；
- `mic_hc50_threshold_curves`：MIC 的经验累积分布与 HC50 的经验生存曲线，圆点
  表示 MIC ≤ 10 μM 或 HC50 ≥ 100 μM 的达标比例；STCH-AMP 使用更粗曲线并直接
  标注其达标率。
- `mic_hc50_threshold_rates`：三个 MIC 和一个 HC50 阈值的达标率，按性质分为四个面板；
  圆点为达标率，误差线为 95% Wilson 置信区间。
图中各性质分别报告，不计算 MIC 平均值、最差值或 MIC/HC50 综合分数。默认拒绝
覆盖已有图片；确认需要更新同一实验图片时添加 `--overwrite`。

SoftPrompt-MCLAMP 的序列与冻结预测值继续保存在输入、缓存和数值输出中，但其配置项
`show_in_figures` 当前设为 `false`，因此不出现在默认主图中。该安排用于将主图范围限定
为非预训练大语言模型的 AMP 生成方法；若以后需要补充展示，只需将该值改为 `true` 后
重新绘图，不需要重新计算 MIC 或 HC50。

## 测试

## Figure 4 独立子图

最新排版：独立子图轴标题19 pt、刻度/热图数字15 pt、标题17 pt，Arial；
热图色标0–50%，每10%一格，保留实际百分比。分布纵轴去除Predicted前缀，
图注需统一注明为预测值。HC50标题为HC50。
`create_joint_curve_stack(output_dir, overwrite=False)`可从两个现有阈值CSV生成
`joint_threshold_curves_combined.pdf/png/tiff`，上下布局共享顶部图例，不加子图编号，
两个纵轴均为0–100%。所有新图TIFF为500 DPI。

```bash
python -m compare.results.mic_hc50.analysis.figures --experiment experiment_16 --figure4-panels
```

此入口不改变旧组合图。输出为 `mic_sa_distribution`、`mic_ec_distribution`、
`mic_pa_distribution`、`hc50_distribution`、`joint_pass_rates`、
`joint_threshold_curve`，均提供矢量PDF及500 DPI PNG/TIFF。Arial字体来自项目根目录，
轴标题16 pt、刻度12 pt、四边框1.5 pt、刻度向内。分布图不增加阈值参考线。

热图逐序列计算各菌种MIC≤10 μM且HC50≥100 μM的比例。曲线固定HC50≥100 μM，
计算三个菌种MIC均≤横轴阈值的比例（0–100 μM，步长0.5 μM）。分母均为各方法
实际纳入评分的全部候选数，而非仅HC50通过者。两项数值CSV与图片同目录保存。
这些是冻结模型预测的联合达标率，不是湿实验验证或生成器原始输出的比较。
当前展示范围按config.json排除SoftPrompt-MCLAMP，保留其原预测数据。
分布图沿用letter-value分位数箱体，不绘制均值或阈值参考线。

以下测试针对既有评分管线：

HC50联合阈值曲线可单独生成，不改动此前图片：

```bash
python -m compare.results.mic_hc50.analysis.figures --experiment experiment_16 --hc50-joint-curve
```

`joint_hc50_threshold_curve.pdf/png/tiff/csv`固定三个菌种预测MIC均≤10 μM，
扫描HC50下限0–300 μM（步长1 μM）。分母为各方法全部受评候选，曲线为经验比例，
不是模型重复运行的均值或置信区间。HC50=100 μM处必须与原MIC联合曲线的
MIC=10 μM处一致。样式及展示方法范围沿用Figure 4，TIFF为500 DPI。

```bash
pytest -q compare/validation/test_mic_hc50.py
```

参考文献：Chung et al., *iScience* 27, 110718 (2024), <https://doi.org/10.1016/j.isci.2024.110718>；Rathore et al., *Communications Biology* 8, 176 (2025), <https://doi.org/10.1038/s42003-025-07615-w>。
