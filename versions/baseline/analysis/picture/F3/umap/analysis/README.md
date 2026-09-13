# DBAASP/real-AMP–SCTH-AMP UMAP序列空间图

本分析将DBAASP或real-AMP参考序列与SCTH-AMP序列用同一个冻结ESM-2模型编码，并在
合并后的嵌入上一次性进行PCA–UMAP降维。二维坐标用于可视化局部序列邻域，不能单独
定量证明新颖性、活性或方法优越性。

输入包括：

- `data/raw/properties/qmap/dbaasp.json` 中的 DBAASP 已知肽序列；该文件是项目固定的
  QMAP/DBAASP 快照（revision `cf5ff24fd963f293ff4bc24e5933b411bec1bf33`），
  不是联网实时更新的 DBAASP 全库；
- `outputs/<experiment>/generation/final_candidates.csv`中按`tchebycheff_score`
  排序后的前2,000条SCTH-AMP序列。

DBAASP 参考集仅保留 5–40 aa、完全由 20 种标准氨基酸组成、使用大写字母表示、
无 N/C 端修饰且没有二硫键或其他共价键记录的线性肽，然后按序列去重。该范围覆盖
当前SCTH-AMP的12–40 aa输出，避免使用旧的11–19 aa参考范围造成明显的长度
不匹配。小写字母所代表的 D-氨基酸、非标准残基和修饰信息无法由当前 ESM-2 流程
忠实编码，因此不纳入。具体筛选数量与排除原因记录在 `run.json`。

ESM-2 checkpoint 固定为 `/data/zzt/t233/model/esm2_t36_3B_UR50D.pt`。模型仅用于
半精度 GPU 推理；对最后层有效残基嵌入作平均池化。随后进行 L2 标准化、PCA(50) 与
二维 UMAP。全部参数、输入与 checkpoint 指纹写入 `run.json`。

运行：

```bash
source /data/zzt/app/miniconda3/etc/profile.d/conda.sh
conda activate mic_hc50
python -m compare.results.umap.analysis.run --experiment experiment_15
```

输出：

```text
compare/results/umap/
├── output/<experiment>/
│   ├── coordinates.csv
│   └── run.json
└── figures/<experiment>/
    ├── umap.pdf
    └── umap.png
```

同一实验默认拒绝覆盖；确认重算时使用 `--overwrite`。

默认的 `--reference dbaasp` 输出DBAASP–SCTH-AMP图。使用
`--reference real_amp` 时，参考序列复用理化性质模块已定义的 DBAASP、APD 和 DRAMP
去重并集，另行写入 `real_amp_coordinates.csv`、`real_amp_run.json` 和
`real_amp_umap.pdf/png`，不覆盖 DBAASP 图。

## 跨迭代原始输出与DBAASP

正文候选图`dbaasp_raw_umap.pdf/tiff`使用整个`experiment_16`迭代搜索过程中产生的
259,264条未经筛选的Decoder原始输出。为了与DBAASP二肽偏移图采用完全一致的数据
范围，分析首先在经过相同规则过滤的DBAASP与周期内候选之间建立最大逐长度匹配队列，
再从原始输出中按照该长度分布进行固定随机抽样。最终DBAASP和SCTH-AMP各包含4,539条
唯一序列，每一个长度对应的样本数均相同。DBAASP抽样种子为2027，原始输出抽样种子为
2029。

两组序列在合并后由同一个冻结ESM-2模型编码，并进行L2标准化、PCA(50)和二维UMAP。
因此图中的相对位置来自一次联合降维，而不是将两个独立UMAP坐标系进行拼接。图例仅标记
`DBAASP`和`SCTH-AMP`，不在图面中显示样本数量；完整数量和数据阶段记录在本README及
`raw_dbaasp_run.json`中。散点采用天蓝色（DBAASP）和玫瑰粉（SCTH-AMP）配色，并以固定随机种子交错绘制；
该处理仅用于减轻两组点的相互遮挡，不改变UMAP坐标或任何分析结果。

新图显示SCTH-AMP原始输出主要分布于DBAASP表征空间右侧的多个相邻区域，并有少量序列
延伸至其他局部邻域。该结果表明跨迭代原始输出在ESM-2表征空间中形成了具有明确方向的
局部覆盖。UMAP只保留高维邻域结构的近似二维投影，因此正文应结合最近邻NED、簇保留率
和二肽组成结果解释序列多样性，不宜依据图面面积定量比较两组覆盖度。

运行命令：

```bash
source /data/zzt/app/miniconda3/etc/profile.d/conda.sh
conda activate mic_hc50
cd /data/zzt/t233/0-amp_clad
python -m amp_iterative_gen.versions.baseline.analysis.compare.results.umap.analysis.run \
  --experiment experiment_16 \
  --reference dbaasp \
  --candidate-stage raw
```

新增输出：

- `output/experiment_16/raw_dbaasp_coordinates.csv`：9,078条序列的联合UMAP坐标；
- `output/experiment_16/raw_dbaasp_run.json`：输入队列、模型和降维参数；
- `figures/experiment_16/dbaasp_raw_umap.pdf`：矢量排版版本；
- `figures/experiment_16/dbaasp_raw_umap.tiff`：500 DPI栅格版本。

绘图和分析代码的绝对路径：

`/data/zzt/t233/0-amp_clad/amp_iterative_gen/compare/results/umap/analysis/run.py`
