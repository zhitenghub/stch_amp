# AMP pipeline comparison

> **中文：AMP 流程比较**

This directory compares the **complete AMP design pipelines**. Every method
retains its own generation, optimization, and native ranking procedure. For the
main statistical comparison, each procedure contributes exactly 3,000
candidates selected by its own ranking. The common evaluator only annotates
these fixed-size cohorts; it does not apply the main project's selection rules
to other methods.

> 中文：本目录比较的是**完整的 AMP 设计流程**。每种方法保留自己的生成、优化和原生排序方式；主统计比较中，每种流程都按照自身排序提供恰好3,000条候选序列。统一评价器只给这些固定大小的队列补充评价信息，不会把本项目的筛选规则强加给其他方法。

The 3,000-row contract above documents the original phased comparison runner.
The current manuscript analyses and the new MOFormer/PepZOO adapters use the
separately configured 2,000-row contract in `multiobjective_baselines`.

> 中文：上面的3,000条约定用于记录旧版分阶段比较流程。当前手稿分析以及新增的 MOFormer/PepZOO 适配器采用 `multiobjective_baselines` 中独立配置的2,000条约定。

The fixed 3,000-sequence contract is distinct from the small showcase sets in
the original papers. For example, PepGAN's native top 6,
SoftPrompt-MCLAMP's reported top 9, and HMAMP's knee candidates are preserved
in `native_top_candidates.csv`, while `final_sequences.csv` always contains
the 3,000-sequence comparison cohort.
The main project's complete final set is ranked by its native smooth
Tchebycheff score and truncated to the same size; the full untruncated table is
preserved as `original_output.csv`.

> 中文：固定3,000条的比较约定不同于论文中用于重点展示的少量候选。例如，PepGAN 的原生 Top-6、SoftPrompt-MCLAMP 论文式的 Top-9 和 HMAMP 的膝点候选会另存为 `native_top_candidates.csv`，而 `final_sequences.csv` 始终保存3,000条比较队列。本项目完整流程的最终集合按照自身的 smooth Tchebycheff 分数排序并截取相同数量，未截取的完整表保存在 `original_output.csv`。

## Recommended one-command runner

> **中文：推荐的一键运行脚本**

Use `run_compare.sh` for repeat runs. It creates a new immutable run directory,
builds a resolved comparison config for the selected completed experiment,
runs the required phases in the correct environments, creates figures, and
runs the comparison tests. The script can be called from any working directory.
The commands in this README assume that the current working directory is
`amp_iterative_gen`:

> 中文：重复运行时请使用 `run_compare.sh`。它会创建一个新的、不可覆盖的运行目录，为选定且已经完成的实验构建解析后的比较配置，在正确的环境中运行所需阶段、生成图片并执行比较测试。该脚本可以从任意工作目录调用。本 README 中的命令统一假定当前工作目录为 `amp_iterative_gen`：

```bash
cd /data/zzt/t233/0-amp_clad/amp_iterative_gen
```

The selected main experiment must already contain all of the following:

> 中文：选定的主实验必须已经包含以下全部文件：

- `generation/run_summary.json` with a non-empty stop reason;
  中文：包含非空停止原因的 `generation/run_summary.json`；
- `generation/final_candidates.csv` and `final_candidates.fasta`;
  中文：`generation/final_candidates.csv` 和 `final_candidates.fasta`；
- the complete all-candidate audit table and summary;
  中文：完整的全候选序列审计表及其汇总；
- `intermediate/resolved_config.json`.
  中文：`intermediate/resolved_config.json`。

The script refuses to run against an incomplete experiment. It also refuses to
replace an existing `compare/runs/<run-id>` directory; use a new run ID for
every repeat.

> 中文：脚本会拒绝针对未完成的实验运行，也会拒绝替换已经存在的 `compare/runs/<run-id>` 目录；每次重复运行都必须使用新的运行 ID。

### Rescore mode

> **中文：重新评分模式**

`rescore` is the recommended mode when a new main experiment has completed but
the third-party model checkpoints and native generation procedures have not
changed. It reuses the existing LSTM, PepGAN, HydrAMP, PepCVAE, BasicCVAE,
SoftPrompt-MCLAMP, and retrained HMAMP comparison cohorts, imports the selected
experiment's final sequences, regenerates the inexpensive Random baseline, and
evaluates all nine methods with the selected experiment's frozen primary and
audit MIC/HC50 predictors.

> 中文：当新的主实验已经完成，而第三方模型检查点及其原生生成流程没有变化时，推荐使用 `rescore` 模式。该模式会复用现有的 LSTM、PepGAN、HydrAMP、PepCVAE、BasicCVAE、SoftPrompt-MCLAMP 和重训练 HMAMP 比较队列，导入所选实验的最终序列，重新生成计算成本较低的 Random 基线，然后使用所选实验冻结的主 MIC/HC50 预测器和审计预测器评价全部九种方法。

From the `amp_iterative_gen` directory:

> 中文：在 `amp_iterative_gen` 目录中执行：

```bash
bash versions/baseline/analysis/compare/run_compare.sh \
  --mode rescore \
  --experiment experiment_09 \
  --run-id exp09_rescore \
  --source-run-id exp09_full_repeat00
```

This mode does not rerun the 30,000-sequence SoftPrompt generation. It should be
used when changing the completed main experiment or its frozen common
evaluators while keeping a completed full run's third-party sequences fixed.

> 中文：该模式不会重新运行 SoftPrompt 的30,000条序列生成。当需要更换已经完成的主实验或其冻结统一评价器，同时保持某次已完成 full 运行的第三方序列不变时，可以使用该模式。

`--source-run-id` must identify an earlier completed `full` run that produced
3,000-sequence cohorts for all seven learned third-party methods, including
HMAMP. If that run is missing or contains an old size such as 9 or 5,000, run
`full` first; the script deliberately refuses a mixed-size comparison.

> 中文：`--source-run-id` 必须指向此前已经完成的 full 运行，而且该运行已为七种学习型第三方方法（包括 HMAMP）生成3,000条比较队列。若该运行缺失，或仍包含9条、5,000条等旧规模，应先执行 `full`；脚本会主动拒绝混合样本量比较。

### Full mode

> **中文：完整运行模式**

`full` creates new outputs for Random, LSTM, PepGAN, HydrAMP, PepCVAE,
BasicCVAE, SoftPrompt-MCLAMP, and HMAMP before applying the common evaluator.
LSTM, PepGAN, and HMAMP are retrained from released source data in this mode,
so a full run is much more expensive than a rescore run.

> 中文：`full` 模式会为 Random、LSTM、PepGAN、HydrAMP、PepCVAE、BasicCVAE、SoftPrompt-MCLAMP 和 HMAMP 重新生成输出，然后再应用统一评价器。该模式会使用发布的源数据重新训练 LSTM、PepGAN 和 HMAMP，因此计算开销显著高于 `rescore`。

Configured-seed repeat:

> 中文：使用配置中原始随机种子进行重复运行：

```bash
bash versions/baseline/analysis/compare/run_compare.sh \
  --mode full \
  --experiment experiment_09 \
  --run-id exp09_full_repeat00
```

Independent replicate with one added to every baseline generation seed and to
the equal-size HV sampling seed:

> 中文：进行独立重复实验，将每个基线的生成随机种子以及等样本量 HV 的采样随机种子全部加一：

```bash
bash versions/baseline/analysis/compare/run_compare.sh \
  --mode full \
  --experiment experiment_09 \
  --run-id exp09_full_repeat01 \
  --seed-offset 1
```

`--seed-offset` is deliberately unavailable in `rescore` mode because that
mode reuses third-party outputs produced with their recorded original seeds.

> 中文：`rescore` 模式有意不支持 `--seed-offset`，因为该模式复用的是按照各自已记录原始随机种子生成的第三方输出。

Seeds and software versions are recorded, but GPU kernels and legacy
TensorFlow dependencies can prevent bit-for-bit identity across different
hardware or environments. Treat repeats as seeded experimental replicates,
not guaranteed byte-identical reruns.

> 中文：流程会记录随机种子和软件版本，但 GPU 内核及旧版 TensorFlow 依赖可能使不同硬件或环境之间无法逐位一致。因此应把重复运行视为固定种子的实验重复，而不能保证输出文件逐字节相同。

### Validate before running

> **中文：运行前验证**

Add `--dry-run` to perform experiment, environment, model-asset, output, and
argument checks and print the exact planned commands. A dry run creates no
files or directories.

> 中文：添加 `--dry-run` 可以检查实验、运行环境、模型资产、输出路径和命令参数，并打印实际计划执行的命令。试运行不会创建任何文件或目录。

```bash
bash versions/baseline/analysis/compare/run_compare.sh \
  --mode full \
  --experiment experiment_09 \
  --run-id exp09_full_check \
  --seed-offset 1 \
  --dry-run
```

Show the complete command help with:

> 中文：使用以下命令查看完整帮助：

```bash
bash versions/baseline/analysis/compare/run_compare.sh --help
```

### Per-run outputs

> **中文：每次运行的输出**

Every successful invocation writes only below its unique run directory:

> 中文：每次成功运行都只会把文件写入其独立的运行目录：

```text
compare/runs/<run-id>/
├── config.json
├── run_status.json
├── logs/
│   └── run.log
├── native_outputs/
│   ├── our_method/
│   ├── random_peptide/
│   ├── lstm/                    # full-mode training and generation / full 模式训练与生成
│   ├── pepgan/                  # full-mode training and generation / full 模式训练与生成
│   ├── hydramp/                 # full mode / full 模式
│   ├── pepcvae/                 # full mode / full 模式
│   ├── basic_cvae/              # full mode / full 模式
│   ├── softprompt_mclamp/       # full mode / full 模式
│   └── hmamp/                   # full-mode training and generation / full 模式训练与生成
└── results/
    ├── final_sequences.csv
    ├── summary.csv
    └── figures/
```

In `rescore` mode, the seven reused third-party comparison cohorts remain in the
selected source full run; the new resolved `config.json` records those paths.
`run_status.json` is written only after output validation succeeds. All content
under `compare/` is locally excluded from Git tracking.

> 中文：在 `rescore` 模式中，七种被复用的第三方比较队列仍保留在所选的源 full 运行目录中，新生成的 `config.json` 会记录这些路径。只有在输出验证成功后才会写入 `run_status.json`。`compare/` 下的全部内容均已通过本地规则排除在 Git 跟踪之外。

The commands below are the lower-level manual phase entry points. The wrapper
above is preferred for new comparisons because it preserves earlier outputs
and enforces the intended execution order.

> 中文：下面的命令是较底层的手动阶段入口。新的比较任务应优先使用上方的一键脚本，因为它能够保留旧输出，并强制采用预期的执行顺序。

## Phase one

> **中文：第一阶段**

Phase one imports the main experiment selected by the comparison config,
generates a no-learning Random baseline, recalculates the same physicochemical
properties, and applies the same frozen primary and audit MIC/HC50 predictors.
The canonical `compare/config.json` currently points to `experiment_09`;
per-run configs created by `run_compare.sh` point to the requested experiment.

> 中文：第一阶段会导入比较配置所选主实验的最终序列，生成一个不使用机器学习的 Random 基线，按照统一定义重新计算理化性质，并应用同一组冻结的主 MIC/HC50 预测器和审计预测器。标准 `compare/config.json` 当前指向 `experiment_09`；由 `run_compare.sh` 创建的每次运行配置则会指向用户指定的实验。

Run from the `amp_iterative_gen` directory:

> 中文：在 `amp_iterative_gen` 目录中执行：

```bash
conda run -n iter python -m compare.run_phase1 \
  --config compare/config.json
```

Pass `--overwrite` only when deliberately replacing the explicit comparison
outputs from an earlier run.

> 中文：只有明确希望替换之前运行产生的比较输出时，才应传入 `--overwrite`。

## Phase two

> **中文：第二阶段**

HydrAMP, PepCVAE, and Basic/CVAE share the authors' released model family but
run in an isolated Python 3.8 environment because their checkpoints require
TensorFlow 2.2 and standalone Keras 2.3. HydrAMP uses 64 stochastic decoder
attempts per latent point; the two deterministic Softmax ablations use one.

> 中文：HydrAMP、PepCVAE 和 Basic/CVAE 属于作者发布的同一模型系列，但由于其检查点依赖 TensorFlow 2.2 和独立版 Keras 2.3，因此需要在隔离的 Python 3.8 环境中运行。HydrAMP 对每个潜在空间点进行64次随机解码尝试，另外两个确定性的 Softmax 消融模型各进行1次解码。

```bash
conda run -n iter python -m compare.run_phase2 \
  --config compare/config.json --overwrite
```

## Phase three

> **中文：第三阶段**

SoftPrompt-MCLAMP generates 30,000 candidates and ranks them with its released
ESM-2 ensemble discriminator. The top 3,000 form the comparison cohort and the
paper-style top 9 are retained separately. HMAMP reconstructs the paper-sized
DAMP/DMIC/DHEMO splits, trains the reported LSTM and two BiGRU discriminators
with a hypervolume-driven policy-gradient objective, generates 3,000 unique
candidates for comparison from a paper-sized 5,000-sequence pool, and records
nondominated fronts and knee candidates.

> 中文：SoftPrompt-MCLAMP 首先生成30,000条候选序列，再使用作者发布的 ESM-2 集成判别器排序；前3,000条组成比较队列，论文式 Top-9 另行保留。HMAMP 会重建论文规模的 DAMP/DMIC/DHEMO 划分，训练论文所述的 LSTM 生成器和两个 BiGRU 判别器，并采用超体积驱动的策略梯度；之后按论文规模生成5,000条唯一候选，从中选出3,000条用于比较，并记录非支配前沿和膝点候选。

```bash
conda run -n iter python -m compare.run_phase3 \
  --config compare/config.json \
  --stage all --hmamp-stage all --overwrite
```

The released HMAMP archive contains source code and the three source sequence
sets, but not the authors' final generator checkpoint, exact split files, or
Prot-BERT attribute-predictor implementation. Therefore this repository
performs a documented **method reproduction**: deterministic 6:2:2 data splits
with the paper's exact counts, modern PyTorch training with the reported
architecture and schedule, native discriminator objectives, nondominated
sorting, and knee selection. Figures label the method `HMAMP`, while
`training_metadata.json` and `metadata.json` disclose the reconstruction and
checkpoint hashes. These results must not be described as inference from the
authors' original checkpoint.

> 中文：发布的 HMAMP 压缩包包含源代码和三组源序列，但没有作者最终生成器检查点、精确划分文件和 Prot-BERT 属性预测器实现。因此，本仓库执行的是有记录的**方法复现**：以确定性方式进行6:2:2划分并满足论文的精确样本数，使用现代 PyTorch 按论文报告的架构和训练日程重新训练，再用原生判别器目标进行非支配排序与膝点选择。图中方法直接标为 `HMAMP`，但 `training_metadata.json` 和 `metadata.json` 会披露重建方式与检查点哈希；结果不能表述为使用作者原始检查点得到的推理结果。

The comparison supports the claim that the **complete proposed pipeline** is
better or worse than complete baseline pipelines. It does not, by itself,
isolate whether smooth Tchebycheff is superior to HMAMP's hypervolume
optimization; that narrower claim would require a controlled ablation with
the same generator, data, predictors, and training budget.

> 中文：该比较能够支撑“本项目完整流程相对于其他完整流程更优或更差”这一主张；它本身不能单独证明 smooth Tchebycheff 优于 HMAMP 的超体积优化。若要提出后一种更窄的结论，还需要固定生成器、数据、预测器和训练预算的控制变量消融实验。

## Phase four

> **中文：第四阶段**

Phase four adds two de novo sequence-model baselines. `LSTM` reproduces the
released two-layer character LSTM using the authors' 1,554-sequence training
set, then keeps the first 3,000 fixed-seed unique canonical samples in the
released sampler's 7--49-residue domain. `PepGAN` trains the released activity-aware GAN,
ranks unique generated peptides with its bundled AMP activity predictor, keeps
the top 3,000 for comparison, and also records the native top 6 separately.

> 中文：第四阶段增加两个从零生成的序列模型基线。`LSTM` 使用作者发布的1,554条训练序列复现双层字符级 LSTM，然后在发布代码采样器的7--49残基长度范围内，按固定随机种子保留最先得到的3,000条唯一标准氨基酸序列。`PepGAN` 训练作者发布的活性感知 GAN，使用仓库自带的 AMP 活性预测器对唯一生成肽排序，取前3,000条进入比较，并额外保存原生 Top-6。

The released LSTM file contains 1,554 records but 1,125 unique sequences. The
adapter intentionally preserves all duplicate records, matching the upstream
training behavior and therefore preserving their sampling weights. The total,
unique, duplicated-identity, and excess-duplicate counts are recorded in
`metadata.json`.

> 中文：发布的 LSTM 文件包含1,554条记录，其中有1,125种唯一序列。适配器会有意保留全部重复记录，与上游训练行为保持一致，从而保留这些序列的训练权重。总记录数、唯一序列数、发生重复的序列种类数和额外重复记录数都会写入 `metadata.json`。

The upstream repositories are pinned to exact commits. On a new machine,
obtain them once from the `amp_iterative_gen` directory:

> 中文：上游仓库被固定到精确提交。在新机器上，可从 `amp_iterative_gen` 目录执行一次以下命令进行准备：

```bash
git clone https://github.com/alexarnimueller/LSTM_peptides.git ../LSTM_peptides
git -C ../LSTM_peptides checkout ccc4a5b53f5614b14100c56fe1326cad473d131b
git clone https://github.com/tsudalab/PepGAN.git ../PepGAN
git -C ../PepGAN checkout 1f11e9f6fe571f8b2fd8b5f3e07ee06ce67bd1d8
```

The LSTM adapter uses the existing `iter` environment; its minimum package
record is in `compare/environments/lstm-requirements.txt`. PepGAN requires its
legacy TensorFlow 1 environment, which can be created once with:

> 中文：LSTM 适配器使用现有的 `iter` 环境，最低依赖记录在 `compare/environments/lstm-requirements.txt`。PepGAN 需要独立的旧版 TensorFlow 1 环境，可用以下命令创建一次：

```bash
conda env create -f compare/environments/pepgan-environment.yml
```

Run both methods manually with:

> 中文：手动运行这两种方法可使用：

```bash
conda run -n iter python -m compare.run_phase4 \
  --config compare/config.json
```

Use `--method lstm` or `--method pepgan` to run only one. The phase runner
automatically enters `pepgan_compare` for PepGAN, so the outer command still
uses `iter` only to orchestrate the two subprocesses.

> 中文：可添加 `--method lstm` 或 `--method pepgan` 只运行其中一种。阶段入口会自动让 PepGAN 进入 `pepgan_compare` 环境，因此外层命令使用 `iter` 只是为了编排两个子进程。

Both adapters force CPU execution for reproducibility and to avoid binding
legacy TensorFlow 1 to the project's GPUs. The full run is therefore expected
to be slow; use `rescore` after one successful full run whenever the saved
third-party cohorts have not changed.

> 中文：两个适配器都强制使用 CPU，以提高复现稳定性，并避免旧版 TensorFlow 1 占用本项目 GPU。因此 full 运行预计会较慢；成功完成一次 full 后，只要保存的第三方队列未改变，就应优先使用 `rescore`。

Neither released repository contains the authors' final generator checkpoint.
The LSTM is therefore a documented modern-`tf.keras` method reproduction.
PepGAN is retrained from its pinned TensorFlow 1 source with the small recorded
patch at `compare/methods/pepgan/generator/compatibility.patch`: it replaces an
author-specific absolute predictor path, removes an unused MPI import, restores
the released 80-epoch generator-pretraining call that is defined but omitted
from the published entry point, writes the final generated pool, and saves the
checkpoint. Metadata records source, patch, data, predictor, and checkpoint
hashes. These results must not be described as inference from original author
checkpoints.

> 中文：这两个发布仓库都不包含作者最终的生成器检查点。因此，LSTM 属于有记录的现代 `tf.keras` 方法复现。PepGAN 则从固定版本的 TensorFlow 1 源码重新训练，并应用 `compare/methods/pepgan/generator/compatibility.patch` 中记录的小型补丁：替换作者机器上的绝对预测器路径、移除未使用的 MPI 导入、恢复源码中已经定义但发布入口漏掉的80轮生成器预训练调用、写出最终生成池并保存检查点。元数据会记录源码、补丁、数据、预测器和检查点哈希；结果不能表述为使用作者原始检查点进行推理。

Patch application is isolated from any parent Git repository and validated by
checking every required and forbidden source marker before training starts. A
successful `git apply` return code alone is not treated as sufficient.

> 中文：补丁应用过程与任何父级 Git 仓库隔离，并在训练开始前逐项检查必须出现和必须消失的源码标记；仅有 `git apply` 成功返回码不会被视为补丁已经生效。

## Multi-objective baselines: MOFormer and PepZOO

> **中文：多目标基线 MOFormer 与 PepZOO**

The independent entry point is `compare/run_multiobjective_baselines.py`. It
supports `--method moformer|pepzoo|all`,
`--stage prepare|train|generate|select|all`, and `--resume`. It creates only
the method-native sequence cohorts; common MIC/HC50 scoring and manuscript
figures are run later, after output validation.

> 中文：独立入口为 `compare/run_multiobjective_baselines.py`，支持
> `--method moformer|pepzoo|all`、
> `--stage prepare|train|generate|select|all` 和 `--resume`。该入口只生成方法原生比较队列；统一 MIC/HC50 评分和手稿图片必须在输出验证通过后另行运行。

PepZOO uses the authors' three complete DRAMP AMP/MIC trajectory files. Their
SHA-256 values are pinned to the official repository revision. The final point
accepted for every prototype is retained, followed by fixed-seed quotas of
667/667/666 for cases 1/2/3. Because these are released outputs, PepZOO does
not need retraining or a model-runtime environment; its `train` stage is an
explicit no-op and the deterministic CSV adapter runs in the orchestrator
environment.

> 中文：PepZOO 使用作者发布的三个 DRAMP AMP/MIC 完整优化轨迹文件，并以官方仓库固定版本的 SHA-256 校验。每个原型保留最后一个被接受的轨迹点，再按固定随机种子从 case 1/2/3 分别抽取667/667/666条。由于使用的是作者发布结果，PepZOO 不需要重新训练或模型运行环境，其 `train` 阶段会明确报告 `not_required`，确定性 CSV 适配器直接在编排环境中运行。

Run PepZOO from the parent directory:

```bash
cd /data/zzt/t233/0-amp_clad
/data/zzt/app/miniconda3/envs/iter/bin/python \
  -m amp_iterative_gen.versions.baseline.analysis.compare.run_multiobjective_baselines \
  --method pepzoo --stage all --resume
```

MOFormer does not release the final conditional-generator checkpoint, so it is
a documented method reproduction. Preparation clones the exact upstream
revision and restores the missing `model/Embed.py` from the upstream
Transformer implementation that MOFormer imports, then applies isolated path,
seed, save-directory, output-path, and inference-memory fixes. The latter run
the unchanged beam search under `torch.inference_mode()` and load the released
property scaler once per generation process rather than once per sequence. A
sparse sampler replaces the release's dense `100^5` condition histogram while
preserving its count-weighted occupied-bin sampling distribution. The
release includes native MIC and HEMO weights but omits their model class. The adapter reconstructs the
checkpoint-compatible ESM-2 8M + MLP
architecture and requires Pearson correlations of at least 0.85 (MIC) and 0.90
(HEMO) against the released training-property table before Pareto selection is
allowed. Empty, noncanonical, duplicate, and over-40-aa candidates are excluded
before native scoring so the final cohort remains inside the shared MIC/HC50
scoring domain. Lower MIC and lower HEMO are both minimized; fronts are ordered
first, and NSGA-II crowding distance resolves membership at a front boundary.

> 中文：MOFormer 没有发布最终条件生成器检查点，因此这里属于有记录的方法复现。准备阶段会克隆固定的上游提交，并在隔离副本中补回其导入、但未发布的 `model/Embed.py`；该文件来自 MOFormer 所采用的上游 Transformer 实现。随后仅修复硬编码路径、随机种子、保存目录、输出路径和推理内存问题。推理修复不改变作者的 beam search，而是使用 `torch.inference_mode()`、将性质缩放器改为每个生成进程仅加载一次，并以稀疏采样替代发布代码占用巨大内存的 `100^5` 稠密条件直方图，同时保留按已占用直方图区间计数加权的采样分布。如果 beam search 立即输出 `<eos>`，空序列会被拒绝并在有限尝试预算内补生成，以确保原始队列包含配置数量的非空序列。作者发布了原生 MIC/HEMO 权重，但没有发布其模型类；本适配器重建与权重兼容的 ESM-2 8M + MLP，并要求其在作者发布训练性质表上的 Pearson 相关系数至少达到 MIC 0.85、HEMO 0.90，验证通过后才允许执行 Pareto 筛选。筛选前会排除空序列、非标准氨基酸、重复序列和超过40 aa 的序列，使最终队列处于统一 MIC/HC50 评分器的适用域内。MIC 和 HEMO 均按越低越好处理，先按 Pareto 前沿排序，仅在前沿边界处使用 NSGA-II 拥挤距离决定入选序列。

Prepare the pinned source and create the MOFormer environment once. The runner
uses `compare/environments/moformer-environment.yml`, a minimal environment
containing only dependencies needed by training, generation, and native
scoring; it does not install the many unrelated analysis packages pinned in
the upstream environment dump.

> 中文：首次运行时准备固定源码并创建 MOFormer 环境。入口使用
> `compare/environments/moformer-environment.yml`，其中只保留训练、生成和原生评分需要的依赖，不安装作者环境导出文件中大量与本比较无关的分析软件包。

```bash
cd /data/zzt/t233/0-amp_clad
/data/zzt/app/miniconda3/envs/iter/bin/python \
  -m amp_iterative_gen.versions.baseline.analysis.compare.run_multiobjective_baselines \
  --method moformer --stage prepare --create-environments
```

Then run or resume the long reproduction:

```bash
/data/zzt/app/miniconda3/envs/iter/bin/python \
  -m amp_iterative_gen.versions.baseline.analysis.compare.run_multiobjective_baselines \
  --method moformer --stage all --resume
```

Both methods produce only three necessary deliverables under their respective
`compare/methods/<method>/output/` directory:

```text
candidate_pool.csv
final_sequences.csv
metadata.json
```

`final_sequences.csv` must contain exactly 2,000 unique sequences before the
method is added to the common scoring configuration or figures. MOFormer must
be described as a method reproduction; PepZOO is based on the authors'
released precomputed trajectories.

> 中文：两种方法均只在各自的 `compare/methods/<method>/output/` 下保留三个必要文件：候选池、最终序列和元数据。只有当 `final_sequences.csv` 通过“恰好2,000条唯一序列”验证后，才能加入统一评分配置和图片。MOFormer 必须表述为“方法复现”，PepZOO 则使用作者发布的预计算优化轨迹。

## Main results

> **中文：主要结果**

- `results/final_sequences.csv`: one row per fixed-cohort sequence, with common
  physicochemical and predicted MIC/HC50 properties.
  中文：每条固定比较队列序列对应一行，包含统一计算的理化性质以及预测 MIC/HC50。
- `results/summary.csv`: one row per method, including final-set size, exact
  novelty against the configured training reference, common target pass rates,
  and post-hoc Pareto/HV metrics.
  中文：每种方法对应一行，包括最终集合大小、相对于配置训练参考集的精确新颖性、统一目标通过率，以及事后 Pareto/HV 指标。
- `results/figures`: physicochemical distributions, the raw predicted MIC/HC50
  space, the target-relative two-minimization space, final-set pass rates, and
  equal-size post-hoc hypervolume in PNG and PDF formats.
  中文：包含理化性质分布、原始预测 MIC/HC50 空间、目标相对的双最小化空间、最终集合通过率和等样本量事后超体积图，同时提供 PNG 与 PDF 格式。

The raw scatter retains the physical axes: predicted MIC is better when lower,
whereas predicted HC50 is better when higher. In the target-relative scatter,
the x-axis is labeled `Target-relative antibacterial-activity objective` and
uses `robust broad MIC / 16 µM`; the y-axis is labeled `Target-relative
hemolysis-risk objective` and uses `100 µM / robust HC50`. Both are
dimensionless objective ratios and both are minimized, so the lower-left corner
is best and `(1, 1)` is the joint threshold point. The y-axis is not HC50 itself
and is not a calibrated hemolysis probability.

> 中文：原始散点图保留物理量方向：预测 MIC 越低越好，而预测 HC50 越高越好。目标相对散点图的 x 轴标为“目标相对抗菌活性目标”，取值为 `robust broad MIC / 16 µM`；y 轴标为“目标相对溶血风险目标”，取值为 `100 µM / robust HC50`。二者都是无量纲且都需要最小化，因此左下角最好，`(1, 1)` 是两个阈值同时达到的位置。y 轴不是 HC50 本身，也不是经过校准的溶血概率。

All MIC and HC50 values are computational predictions, not experimental
measurements.

> 中文：所有 MIC 和 HC50 数值均为计算预测结果，不是实验测量值。

## Descriptor definitions

> **中文：描述符定义**

- `molecular_weight_da`: average residue masses plus one water molecule; no
  terminal modifications or disulfide correction.
  中文：平均残基质量之和再加一个水分子的质量；不考虑末端修饰，也不进行二硫键校正。
- `charge_ph7`: Henderson-Hasselbalch estimate at pH 7 using the documented pKa
  constants in `evaluation/properties.py`.
  中文：使用 `evaluation/properties.py` 中记录的 pKa 常数，通过 Henderson-Hasselbalch 方程估算 pH 7 时的净电荷。
- `isoelectric_point`: bisection root of the same charge model.
  中文：使用同一电荷模型，通过二分法求得的等电点。
- `hydrophobicity_eisenberg`: mean Eisenberg consensus hydrophobicity.
  中文：Eisenberg 共识疏水性标度的平均值。
- `hydrophobic_moment_eisenberg`: Eisenberg hydrophobic moment with a 100-degree
  alpha-helical residue angle.
  中文：采用相邻残基夹角为100度的 α 螺旋假设计算的 Eisenberg 疏水矩。

`evaluated_pareto_size` and the HV columns are post-hoc common-evaluator metrics.
They do not imply that Random, HydrAMP, or another native pipeline performs
Pareto optimization internally. Pareto/HV uses continuous target-relative
coordinates `log10(robust MIC / 16)` and `log10(100 / robust HC50)`. The
target-saturating F1/F2 columns are retained for interpretation but are not used
for HV because one `(0, 0)` candidate would otherwise saturate the whole-set
metric. HV uses the fixed reference point in `config.json`; equal-size HV uses
deterministic repeated subsampling.

> 中文：`evaluated_pareto_size` 和各个 HV 列是统一评价器计算的事后指标，并不表示 Random、HydrAMP 或其他原生流程在内部执行了 Pareto 优化。Pareto/HV 使用相对于目标的连续坐标 `log10(robust MIC / 16)` 和 `log10(100 / robust HC50)`。达到目标后饱和的 F1/F2 列仍被保留用于解释，但不用于计算 HV，因为只要存在一个 `(0, 0)` 候选，就会使整个集合的该指标饱和。HV 使用 `config.json` 中固定的参考点；等样本量 HV 使用确定性的重复子采样。

Generate the figures after the common evaluator has completed:

> 中文：统一评价器运行完成后，使用以下命令生成图片：

```bash
conda run -n iter python -m compare.make_figures \
  --config compare/config.json
```

bash versions/baseline/analysis/compare/run_compare.sh \
  --mode full \
  --experiment experiment_10 \
  --run-id exp10_full_repeat00
