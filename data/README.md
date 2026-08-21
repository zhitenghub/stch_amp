# 数据目录

本目录按数据阶段分类：

- `raw/`：下载或人工收集的原始来源，只供数据构建程序读取；
- `processed/`：清洗、统一单位、去重和解决来源冲突后的直接训练输入；
- `splits/`：固定测试集以及因与测试集过于相似而排除的序列；
- `reports/`：数据量、来源、校验值和标签冲突记录。

## 预训练数据

```text
raw/pretraining/uniref-cropped.csv
raw/pretraining/AMPSphere_v.2021-03.faa.gz
                    ↓ prepare_data.py
processed/pretraining/ampsphere_short.csv
processed/pretraining/short_peptides.csv
processed/pretraining/short_peptides.json
```

两个派生表只保留标准氨基酸且长度不超过 20 aa 的自然序列，不补长也不截短。
`ampsphere_short.csv` 用于性质 Encoder 的无监督预训练和外周期真实 AMP 回放；
`short_peptides.csv` 用于 VAE 预训练。

## 性质数据

```text
raw/properties/qmap/
raw/properties/current_mic/
raw/properties/hemopi2/
                    ↓ prepare_property_data.py
processed/properties/mic.csv
processed/properties/hc50.csv
splits/qmap_split_0.csv ... qmap_split_4.csv
reports/property_data.json
reports/label_conflicts.csv
```

模型只读取 `processed/properties/` 和所选 `splits/qmap_split_N.csv`。原始表不会被
训练器直接拼接。QMAP 与本地标签冲突时使用 QMAP 共识值，并把差异写入冲突报告。
