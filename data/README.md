# 数据目录

本目录只保留当前生成流程实际使用的数据，按用途分为预训练数据和性质预测器数据。

```text
data/
├── pretraining/
│   └── uniref-cropped.csv
└── property_predictor/
    ├── qmap/
    ├── hemopi2/
    ├── labels/
    ├── splits/
    ├── reports/
    └── reference_amp/
```

## `pretraining/`

`uniref-cropped.csv` 是 VAE 预训练和迭代微调中回放序列的唯一输入来源。训练加载时会筛选 1–40 aa 的标准氨基酸序列并去重；文件本身不需要预先按长度裁剪。

## `property_predictor/`

- `qmap/`：固定版本的 QMAP/DBAASP 原始数据。MIC 预测器只使用这里的 MIC 标签；当前训练目标为 *Escherichia coli*、*Staphylococcus aureus* 和 *Pseudomonas aeruginosa*。
- `hemopi2/`：HemoPI2 发布的连续 HC50 标签及其来源、许可证信息。项目训练自己的 HC50 预测器，不调用 HemoPI2 的发布模型参与生成。
- `labels/`：由 `stch_amp.prepare_property_data build` 生成的 `mic.csv` 和 `hc50.csv`，是性质预测器的直接训练输入。`hc50.csv` 仅含 HemoPI2 标签；`DatasetRole=development` 来自官方 cross_val_dataset.csv，`DatasetRole=test` 来自 independent_dataset.csv。独立测试不参与训练、早停或标准化。
- `splits/`：QMAP 的同源性感知数据划分清单，仅用于 MIC 的固定测试和同源排除；HC50 不读取这些清单。
- `reports/`：标签构建报告和空冲突表（两种性质分别采用单一来源）。
- `reference_amp/`：APD 与 DRAMP 的天然 AMP 参考序列，仅用于结果与讨论中的比较分析，不参与 VAE 或性质预测器训练。

当前流程不使用 `CurrentMIC`。其历史文件已归档到项目根目录的 `backup/`。

旧 HC50 混合数据及对照代码位于 `backup/hc50_qmap_retired_20260918_105656/`。QMAP 原始 JSON 同时包含 MIC 和 HC50 字段，因此保留原始文件用于 MIC 可复现性，但当前代码不提取 HC50 字段。
