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

The run and test scripts automatically add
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
bash stch_amp/run.sh --resume --experiment experiment_01 --dry-run
bash stch_amp/run.sh --resume --experiment experiment_01
```

The saved seed is reused. Recovery retains completed cycles, restores candidate
history and stopping counters, archives the incomplete cycle, and restarts that
cycle before continuing iteration and final sampling. It does not repeat VAE
pretraining or predictor training. Complete cycle checkpoints are saved under
`intermediate/resume/`. Older runs rebuild and verify their full history from
the ordered prediction cache; batches with cache hits are replayed with their
original seeds. Recovery refuses changed or inconsistent inputs.
If iteration already completed, `--resume` continues final sampling directly.
Runs without an explicit master seed retain the saved stage configuration and
the original default final-sampling seed.
If a verified historical kernel was preserved for an older experiment, it is
used only for that historical replay; new cycles use the current code.

When reusing predictors from a copied project, recorded artifact paths are
relocated to the current project and their checksums are verified.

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

正式最终流程为“VAE预训练 → 内部预测器训练 → 迭代更新 → 最佳迭代模型直接采样”。
正常运行和续跑均跳过额外终末微调，按 `generation/best_checkpoint.json` 中的实际路径和指纹加载模型。
最终结果位于 `analysis/final_10000/`：`final_10000.csv`、`final_10000.fasta`、
`generation.json` 及必要输入签名、预测缓存和恢复状态。
局部中心及内部预测缓存集中放在该目录的 `.cache/`。
最终无偏好引导，CSV去掉 `pref_group,stch_score` 后为9列；先确定全部序列，再预测和评分，
不按分数筛选、重排或去掉最终采样中的重复序列。新策略不另行导出累计候选大表和直接采样万条表。

## 内部预测器与连续迭代目标

新实验使用冻结的原始 ProtT5 残基特征 `[N,40,1024]`，不降维，接三层 Transformer
（1024维、4头、前馈2048维、dropout 0.1）。16维菌种嵌入投影为注意力查询，
对有效残基池化后与菌种嵌入拼接，经128维全连接回归。注意力、池化和 OOD 表示均排除补齐位置。
MIC 的 OOD 表示使用 Transformer 有效残基的均值并归一化；HC50 保留原有特征表示。
两者均由各自训练集建立参考库，使用验证序列到参考库的近邻距离95%分位数确定扣分线，每个集成成员分别校准。
校准按序列去重，排除与相应训练集或任一测试集重叠的序列；验证集兼用于早停和校准，不作为独立最终评估数据。
扣分线在生成迭代前冻结。支持域元数据记录 `train_reference_validation_v1` 协议、序列／划分指纹和各成员阈值，资源变化使相关缓存失效。
新实验通过 `--predictor-run` 复用时要求符合该协议；旧预测器可通过 `--prott5-mic` 在新目录训练 MIC 预测头并重建支持域，HC50 复用原有权重。
历史实验仍按原协议读取，不修改其文件。OOD 距离只用于约束偏离训练数据的程度，不保证预测准确性或与外部模型一致。
MIC 仅用实测标签和官方划分，标准化统计仅拟合训练集；缓存冻结特征，
以原始 `log10(MIC/μM)` 上的样本加权 MSE 训练预测头。
三个随机种子的 log10 预测等权平均，不确定性为成员标准差。
Adam 学习率 `3e-4`，batch size 128，最多100轮，早停 patience=12、min_delta=`1e-4`，恢复最佳验证权重。
普通入口与 `--prott5-mic` 使用相同训练实现，工件默认在 `training/properties/prott5_mic/`。
HC50 模型训练保持原样；esAMPMIC 只作确定模型后的外部评估。

新配置显式选择 `continuous_mic_v2`：保守逐菌 log10 MIC 为均值加不确定性裕量，
三菌平滑最差值为 `M=τ·(logsumexp(MIC_log/τ)-log(3))`，τ=0.05。
`F1=(M-c_M+P_M)/s_M`；`c_M` 是独立验证序列上 M 的中位数，`s_M` 是其 IQR（最低0.1）。
保守 HC50 的 log10 值 H 为均值减不确定性裕量，`F2=(max(0,2-H)+P_H)/s_H`，
`s_H` 是相应验证预测的 IQR（最低0.1）。这些校准量在首次迭代前固定，排除训练和测试重叠序列。
MIC 达到10 μM仍持续优化；HC50恰好100 μM保留向上梯度，超过后性质缺口为零，跌回后恢复，OOD惩罚一直保留。
内部 HC50 达标统计用 `>100 μM`；外部图4仍用 `≥100 μM`。

全部排序、潜变量/VAE性质损失、固定监控及导出统一为
`STCH=τ·logsumexp(w·F/τ)+ρ·sum(w·F)`，ρ由 `tchebycheff.augmentation_weight` 配置，默认0.05。
新实验默认使用5000次固定采样进行监控；更新前后沿用相同监控数量和随机种子，决定是否采用更新及选择最优模型。

VAE反馈微调保留有效训练批次256，`vae_update.gradient_accumulation_steps=4` 将每次更新分成4次计算；
四卡时每次每卡处理16条，累计整批梯度后统一裁剪并更新一次Adam。尾批按实际样本数加权，
潜变量噪声和离散序列采样种子在整批生成后再切分。Dropout和浮点求和顺序仍可能造成结果差异。
旧配置未指定该字段时默认不累积；使用新配置启动实验才能启用这项设置。
F1和STCH允许负值；MIC阈值只用于统计。偏好、配额、多样性及无改善/轮数停止规则保持原配置。
模型、实现、配置及目标版本均写入缓存指纹；已有实验的配置和结果不改写。

以下命令由用户手动运行，先激活 `iter` 环境：

```bash
# 自动选择新实验编号，完整训练新的VAE、MIC和HC50预测器。
bash stch_amp/run.sh --dry-run
bash stch_amp/run.sh
# 仅在确认要复用预测器时使用其已完成训练目录。
bash stch_amp/run.sh --predictor-run outputs/experiment_01
# 将编号换成上一步实际创建的实验编号。
bash stch_amp/run.sh --resume --experiment experiment_02
python analysis/plot_stch_score.py --experiment 02
# 已完成迭代后，单独生成/续跑最终万条（实验编号按实际结果替换）。
python -m stch_amp.gen_iter --activity-from outputs/experiment_02
# 外部评分和图4，切换到 mic_hc50 环境。
conda run --no-capture-output -n mic_hc50 python -m analysis.stch_eval --experiment experiment_02 --cycle final
conda run --no-capture-output -n mic_hc50 python analysis/plot_mic_hc50.py --experiment experiment_02
```

### 手动检查真实 ProtT5 显存和梯度

在项目根目录、`iter` 环境执行下面命令。它加载真实冻结 ProtT5，使用随机初始化的预测头和项目VAE，
只计算一次前向/反向，不训练、不保存模型。先用1条确认梯度链，再将 `AMP_SMOKE_BATCH` 改为16检查本机显存。
显示的 PyTorch 和 TensorFlow 峰值属于各自进程，整卡使用量可同时用 `nvidia-smi` 观察。

```bash
CUDA_VISIBLE_DEVICES=0 AMP_SMOKE_BATCH=1 python - <<'PY'
import json
import os
from pathlib import Path
import tensorflow as tf
from stch_amp.predictors.prott5 import build_mic_head, get_client, tensorflow_embeddings
from stch_amp.predictors.property_model import smooth_worst_log_gap
from stch_amp.vae.seq_vae import build_sequence_vae
from stch_amp.vae.tchebycheff import smooth_tchebycheff_loss
from stch_amp.sequence.fasta_utils import encode_sequences

for gpu in tf.config.list_physical_devices("GPU"):
    tf.config.experimental.set_memory_growth(gpu, True)
root = Path.cwd()
batch = int(os.environ.get("AMP_SMOKE_BATCH", "1"))
settings = {"model_path": str(root / "external/esampmic/prot_t5_xl_half_uniref50_enc"),
            "python_executable": "<redacted-local-path>",
            "dtype": "float32", "microbatch": 16, "matmul_precision": "highest"}
worker = get_client(settings, os.environ["CUDA_VISIBLE_DEVICES"].split(",")[0])
try:
    heads = [build_mic_head(3) for _ in range(3)]
    for head in heads:
        head.trainable = False
    parameters = json.loads((root / "stch_amp/configs/pretrain_vae.json").read_text())["model"]
    vae, encoder, decoder = build_sequence_vae(**parameters)
    tokens = tf.constant(encode_sequences(["ACDEFGHIKLMNPQRSTVWY"] * batch, 40))
    lengths = tf.fill([batch], 40)

    @tf.function(autograph=False)
    def check():
        with tf.GradientTape() as tape:
            latent = encoder(tokens, training=False)[2]
            tape.watch(latent)
            probabilities = tf.nn.softmax(decoder(latent, training=False), axis=-1)
            features = tensorflow_embeddings(worker, probabilities, lengths)
            inputs = [tf.repeat(features, 3, axis=0), tf.repeat(lengths, 3),
                      tf.tile(tf.range(3), [batch])]
            member_logs = tf.stack([tf.reshape(head(inputs, training=False), [batch, 3]) for head in heads])
            worst = smooth_worst_log_gap(tf.reduce_mean(member_logs, axis=0), temperature=.05)
            objectives = tf.stack([worst, tf.zeros_like(worst)], axis=1)
            loss = smooth_tchebycheff_loss(objectives, tf.fill([batch, 2], .5),
                ideal_point=(0., 0.), temperature=.1, augmentation_weight=.05)
        gradients = tape.gradient(loss, [latent, *encoder.trainable_weights, *decoder.trainable_weights])
        for gradient in gradients:
            if gradient is None:
                raise RuntimeError("Missing VAE/latent gradient")
            tf.debugging.assert_all_finite(tf.convert_to_tensor(gradient), "Nonfinite gradient")
        norm = tf.linalg.global_norm(gradients)
        tf.debugging.assert_positive(norm)
        return loss, norm

    loss, norm = check()
    print("loss / VAE+latent gradient norm:", float(loss), float(norm))
    print("ProtT5 peak GiB:", worker.request("stats")["peak_bytes"] / 1024**3)
    print("TensorFlow memory:", tf.config.experimental.get_memory_info("GPU:0"))
    assert all(not head.trainable_weights for head in heads)
finally:
    worker.close()
PY
```
