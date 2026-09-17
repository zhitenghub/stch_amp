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
- `labels/`：由 `stch_amp.prepare_property_data build` 生成的 `mic.csv` 和 `hc50.csv`，是性质预测器的直接训练输入。`hc50.csv` 同时保留 QMAP 与 HemoPI2 的可用标签：development 的重叠序列使用 HemoPI2，QMAP 测试序列在具有 QMAP 标签时使用 QMAP 值。
- `splits/`：QMAP 的同源性感知数据划分清单，用于固定训练、验证和测试角色。
- `reports/`：标签构建报告和跨来源标签冲突审计表。
- `reference_amp/`：APD 与 DRAMP 的天然 AMP 参考序列，仅用于结果与讨论中的比较分析，不参与 VAE 或性质预测器训练。

当前流程不使用 `CurrentMIC`。其历史文件已归档到项目根目录的 `backup/`。
