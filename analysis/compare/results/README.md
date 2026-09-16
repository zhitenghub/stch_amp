# 结果与讨论分析目录

路径说明（2026-09-13）：根目录兼容链接已移除，本目录位于 versions/baseline/analysis/ 下。当前代码和配置已改为直接访问新位置；历史输出中的旧路径仅作运行记录。

当前正式比较均以实验名隔离数值输出和图片。最新完整生成结果为 `experiment_16`；当前
统一比较队列为每种方法 2,000 条序列。

```text
compare/results/
├── mic_hc50/
│   ├── analysis/
│   ├── output/<experiment>/
│   └── figures/<experiment>/
├── physicochemical/
│   ├── analysis/
│   ├── output/<experiment>/
│   └── figures/<experiment>/
├── sequence_novelty/
│   ├── analysis/
│   ├── output/<experiment>/
│   └── figures/<experiment>/
└── umap/
    ├── analysis/
    ├── output/<experiment>/
    └── figures/<experiment>/
```

- `mic_hc50`：八种生成方法的三菌种冻结 MIC 与 HC50 评分；
- `physicochemical`：八方法理化性质主比较，以及 OurMethod–DBAASP 参考比较；
- `sequence_novelty`：八方法相对 AMPSphere 的最近邻、内部相似性和 k-mer 新颖性；
- `umap`：DBAASP 与 OurMethod 的冻结 ESM-2/PCA–UMAP 序列空间图。

数值结果、运行参数、输入指纹和软件版本保存在各自的 `output/<experiment>/`；正式
PDF/PNG 保存在同模块的 `figures/<experiment>/`。`picture/` 不再承担结果输出职责。

完整生成比较的逐次运行记录仍位于 `compare/runs/<run-id>/`。各既有实验实际使用的
队列大小以其 `output/<experiment>/run.json` 为准。旧版结果和旧的 `experiment_09`
验证运行，位于
`backup/compare_legacy_20260819/`，不用于当前结果与讨论。
