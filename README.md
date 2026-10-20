# STCH-AMP

STCH-AMP is an iterative framework for antimicrobial peptide generation. It combines a Transformer-based generator with smooth Tchebycheff-guided latent optimization and feedback training to improve predicted antimicrobial activity and reduce hemolytic toxicity.

## How to Run

Prepare the `iter` and `mic_hc50` Conda environments and the required datasets and pretrained models. See [SETUP.md](SETUP.md) for environment setup instructions.

```bash
cd <redacted-local-path>
source <redacted-local-path>
conda activate iter
export CUDA_VISIBLE_DEVICES=0,1

# Check inputs and preview the pipeline.
bash stch_amp/run.sh --seed 17 --dry-run

# Run the complete pipeline.
bash stch_amp/run.sh --seed 17
```

Each run automatically creates a new experiment under `outputs/experiment_NN/`. Configuration files are in `stch_amp/configs/`.

This node has two RTX 5070 Ti GPUs. The run and test scripts automatically add
the active environment's NVIDIA shared libraries to `LD_LIBRARY_PATH`.
To run validation after activating `iter`:

```bash
bash stch_amp/validation/run_tests.sh
```

GPU memory growth is initialized before test collection. Tests disable TF32
for the strict gradient comparisons.

To resume an interrupted experiment after activating `iter` and selecting the
same GPUs as the original run:

```bash
bash stch_amp/run.sh --resume --experiment experiment_02 --dry-run
bash stch_amp/run.sh --resume --experiment experiment_02
```

The saved seed is reused. Recovery retains completed cycles, restores candidate
history and stopping counters, archives the incomplete cycle, and restarts that
cycle before continuing fine-tuning and final sampling. It does not repeat VAE
pretraining or predictor training. Complete cycle checkpoints are saved under
`intermediate/resume/`. Older runs rebuild and verify their full history from
the ordered prediction cache; batches with cache hits are replayed with their
original seeds. Recovery refuses changed or inconsistent inputs.
If a verified historical kernel was preserved for an older experiment, it is
used only for that historical replay; new cycles use the current code.

## 固定万条候选与模型留存

新配置通过 `generation.fixed_candidate_count=10000` 启用固定候选流程。
每轮按生成顺序收满一万条基础合规、去重且满足入池相似性要求的序列；
`max_proposals` 仅用于旧流程，不限制新流程的原始生成数量。
五组偏好各选当前200、历史200条用于反馈；历史不足由同组当前候选补齐。
已启动微调的序列永久消耗，即使模型未采用也不再次用于反馈。

每轮保存 `candidates_10000.csv`（11列）、`feedback_1000.csv`（当前反馈，13列）、
`feedback_2000.csv`（完整反馈，13列）和持续更新的 `summary.json`。
首轮及历史补缺时，`feedback_1000.csv` 的实际行数可能超过1000。
实际微调轮次的 `vae_update/encoder.keras`、`decoder.keras` 均保留；
未采用的模型也保留，未执行微调的轮次记录其沿用的模型路径。
原有实验和模型不清理、不覆盖。完整预测保存在SQLite缓存中，精简CSV依赖该缓存恢复完整属性。

基础列为 `sequence,length,mic_ec_um,mic_pa_um,mic_sa_um,hc50_um,pref_group,F1,F2,stch_score,mean_stch_score`。
MIC和HC50单位为μM，偏好组为0–4；反馈表追加 `feedback_source,source_cycle`。
`stch_score` 用于所属组择优，`mean_stch_score` 是同一候选按全部偏好计算后的均分，供统一评价。

正式最终流程保持“最佳迭代模型 → 实测活性数据额外微调6个epoch → epoch_006采样”。
终末训练保留第1、3、6个epoch的encoder/decoder快照，迭代最佳模型指针保持独立。
最终结果位于 `analysis/measured_activity/full_10000/`：`cohorts.csv`、`cohorts.fasta`、
`generation.json` 及必要输入签名、预测缓存和恢复状态。
最终无偏好引导，CSV去掉 `pref_group,stch_score` 后为9列；先确定全部序列，再预测和评分，
不按分数筛选、重排或去掉最终采样中的重复序列。新策略不另行导出累计候选大表和直接采样万条表。

以下命令由用户手动运行，先激活 `iter` 环境：

```bash
# 自动选择新实验编号，复用已有预测器；仍按现有流程预训练本次VAE。
bash stch_amp/run.sh --seed 17 --predictor-run outputs/experiment_01/training/properties --dry-run
bash stch_amp/run.sh --seed 17 --predictor-run outputs/experiment_01/training/properties
# 将编号换成上一步实际创建的实验编号。
# 仅在实验中断、需要恢复时执行。
bash stch_amp/run.sh --resume --experiment experiment_02
python analysis/plot_stch_score.py --experiment 02
```

复制项目后，预测器复用会将保存配置中的旧项目根目录映射到当前项目，
并继续校验模型和 LoRA 权重。原实验文件不改写。
当前复制的 `experiment_01` 已完成34轮迭代并收敛，可按上述命令复用其预测器。
`--resume` 用于恢复未完成的实验；跨节点迁移旧实验的完整恢复状态仍需单独校验。
