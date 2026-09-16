# 图8：筛选前后候选的二肽Shannon entropy shift

本目录用Shannon entropy shift比较SCTH-AMP与已知AMP参考集合的二肽（2-mer）组成，
分别展示整个迭代过程中未经筛选的Decoder原始输出，以及经过周期内选择的候选。正文以
real-AMP为主要参照，DBAASP结果作为单一数据库参照下的补充分析。

## 四张图片

- `output/real_amp_raw_2mer_shift.pdf/tiff`：real-AMP与Decoder原始输出；
- `output/real_amp_selected_2mer_shift.pdf/tiff`：real-AMP与周期内筛选候选；
- `output/dbaasp_raw_2mer_shift.pdf/tiff`：DBAASP与Decoder原始输出；
- `output/dbaasp_selected_2mer_shift.pdf/tiff`：DBAASP与周期内筛选候选。

图面顶部的\(\Phi_{\mathrm{avg}}\)统一保留一位小数；下表和程序日志继续保留更高精度的
计算值。所有TIFF和PNG文件均以500 DPI输出，PDF保留为矢量排版版本。

图面内部统一将生成数据标记为`SCTH-AMP`，不额外添加`raw`或`selected`。四张图的数据
阶段通过文件名、本README和论文图注明确区分。

## SCTH-AMP数据范围

### Decoder原始输出

从`experiment_16`的20个外周期、128个`proposal_batches/*.csv`文件中读取全部
259,264条Decoder提案。读取发生在基础序列约束、MIC/HC50预测筛选和周期内选择之前，
不依据任何规则字段或预测分数删除序列。259,264条提案均为非空且彼此不重复，精确唯一率
为100%。

该集合汇总了整个迭代搜索过程中实际解码的所有提案。因此，它用于评价SCTH-AMP完整迭代
过程探索过的序列空间，而不是某一个固定迭代或最终一轮VAE生成器的输出分布。各周期按照
实际生成的提案数贡献样本，没有执行迭代间等量重采样。

### 周期内筛选候选

筛选候选为`experiment_16`汇总得到的16,670条唯一序列。这些序列已经过基础约束、主预测
模型评价和周期内选择，但尚未经过最终独立CNN审计。它们用于考察多目标选择后保留下来的
局部组成模式，不等同于最终2,460条双模型共同通过序列。

## 参考集合

real-AMP由DBAASP、APD和DRAMP中的序列在11–40 aa、仅含20种标准氨基酸等共同规则下
过滤，并跨来源去重得到，共14,670条。DBAASP参照集为其中经过相同规则过滤的5,416条
唯一序列。

## 三队列长度匹配

为了使筛选前后结果能够直接比较，每个参考体系先在参考集与16,670条筛选候选之间建立最大
精确长度匹配队列。对于每个长度\(l\)：

\[
n_l=\min\left(n_{l,\mathrm{reference}},n_{l,\mathrm{selected}}\right).
\]

随后从Decoder原始输出中按相同的\(n_l\)逐层无放回抽样。由此，每个参考体系下的参考
集、Decoder原始输出和筛选候选不仅总样本量相同，而且每一个长度对应的序列数也完全相同：

- real-AMP体系：三组均为8,308条，参考与筛选候选使用随机种子2026，原始输出使用2028；
- DBAASP体系：三组均为4,539条，参考与筛选候选使用随机种子2027，原始输出使用2029。

相同长度分布也意味着每个体系内三组的二肽总数相同，降低了序列长度差异对二肽分布比较
的影响。real-AMP和DBAASP体系的匹配规模不同，因此两个参考体系间的绝对数值不宜作严格
的直接比较。

## Shannon entropy shift的计算

对每组序列统计全部重叠二肽。设二肽\(t\)在参考集和SCTH-AMP中的相对频率分别为
\(p_t^{\mathrm{ref}}\)和\(p_t^{\mathrm{SCTH}}\)。每组二肽分布的base-2 Shannon熵为：

\[
\Phi_{\mathrm{avg}}=H(P)=\sum_t p_t\log_2\frac{1}{p_t}.
\]

二肽\(t\)对两组Shannon熵差异的原始贡献为：

\[
\delta\Phi_t=
p_t^{\mathrm{SCTH}}\log_2\frac{1}{p_t^{\mathrm{SCTH}}}
-p_t^{\mathrm{ref}}\log_2\frac{1}{p_t^{\mathrm{ref}}}.
\]

绘图时将全部二肽贡献按总绝对偏移归一化为百分数：

\[
\delta\Phi_t(\%)=
100\times\frac{\delta\Phi_t}{\sum_j|\delta\Phi_j|}.
\]

该计算与Shifterator的Shannon entropy word-shift定义一致，但代码直接实现公开公式，没有
新增Shifterator软件依赖。代码还计算base-2 Jensen–Shannon divergence（JSD）作为总体
分布差异的补充指标，但JSD不作为图中横轴。

参考：

- Shifterator Shannon entropy shifts：<https://shifterator.readthedocs.io/en/latest/cookbook/frequency_shifts.html>
- Gallagher等，Generalized word shift graphs：<https://doi.org/10.1140/epjds/s13688-021-00260-3>

## 图形元素

- 横轴为归一化的`Score shift`，即\(\delta\Phi_t(\%)\)；
- 黄色、向右（\(\delta\Phi_t>0\)）表示该二肽对SCTH-AMP总体二肽熵的贡献更大；
- 紫色、向左（\(\delta\Phi_t<0\)）表示该二肽对相应参考集总体二肽熵的贡献更大；
- 纵轴按照\(|\delta\Phi_t|\)从大到小排列，仅展示前50个二肽；
- 顶部彩色长条汇总全部正向与负向绝对贡献，灰色`Σ`条表示净熵差方向；
- 左下角小窗横轴为归一化累计绝对贡献（0–100），纵轴为按照
  \(|\delta\Phi_t|\)从大到小排列的二肽排名（对数刻度，排名向下增大）；
- 小窗中的水平线位于Rank 50，对应主图展示前50个二肽的截止位置。横轴标签遵循
  Shifterator式写法，仅标记为\(\sum_t|\delta\Phi_t|\)，0–100刻度已经隐含百分制含义。

正、负方向表示对Shannon熵差异的贡献方向，不直接等同于二肽对抗菌活性、HC50或其他
实验性质的正负作用。正文若使用“富集”或“耗减”，仍应结合原始频率进行表述。

## 绘图样式

图8使用项目根目录的`Arial.ttf`，与图2和图3保持一致。主坐标轴标题为16 pt，刻度标签
为12 pt，刻度方向向内、长度为6、宽度为1.5；主图和顶部汇总框使用1.5 pt黑色框线。
由于word-shift图需要完整矩形边界，图8保留上、右框线，但其字体、主线宽和刻度样式与
图2、图3统一。

顶部汇总框与下方主框不留垂直间隙，并共用一条边界线，避免重叠绘制造成局部加粗。左下
角累计贡献插图向上移动并适度缩窄；插图框线为1.0 pt，刻度为8 pt，从而避免与主框、
主纵轴刻度及二肽标签发生遮挡。插图采用“累计贡献—二肽排名”坐标，而不是以单个二肽
贡献幅度作为纵轴，因此纵轴显示\(10^0\)、\(10^1\)和\(10^2\)等正指数。图8保留
word-shift展示所需的纵向长高比。

## 结果

| 参考体系 | SCTH-AMP阶段 | 参考熵（bits） | SCTH-AMP熵（bits） | JSD（bits） |
|---|---|---:|---:|---:|
| real-AMP | Decoder原始输出 | 8.179 | 8.007 | 0.057 |
| real-AMP | 周期内筛选候选 | 8.179 | 7.581 | 0.111 |
| DBAASP | Decoder原始输出 | 7.905 | 8.002 | 0.056 |
| DBAASP | 周期内筛选候选 | 7.905 | 7.554 | 0.093 |

在real-AMP参照下，Decoder原始输出的二肽熵为8.007 bits，与real-AMP的8.179 bits接近，
JSD为0.057 bits。在DBAASP参照下，原始输出的二肽熵为8.002 bits，略高于DBAASP的
7.905 bits，JSD同样较低（0.056 bits）。结合全部259,264条原始提案的100%精确唯一率，
这些结果表明SCTH-AMP在整个迭代搜索过程中覆盖了较广的局部序列组成空间。这里评价的是
跨迭代的总体探索覆盖，不能替代对最终一轮生成器的单独评估。

周期内选择后，real-AMP和DBAASP体系中的SCTH-AMP二肽熵分别降至7.581和7.554 bits，
相应JSD增至0.111和0.093 bits。`RV`、`VR`、`RI`、`IR`、`VV`以及部分含K的组合在
筛选候选中形成更加突出的SCTH-AMP方向贡献。该变化支持“广泛探索—定向富集”的解释：
原始生成库保持较广的二肽组成覆盖，而多目标选择将保留候选进一步集中到R/V/I/K相关的
局部序列模式。

上述熵和JSD只描述二肽组成分布，不能判断某个二肽对活性或HC50的因果作用，也不能单独
证明候选的实验活性、结构、作用机制或集合内序列距离。

## 文件与复现

绘图代码的绝对路径：

`/data/zzt/t233/0-amp_clad/amp_iterative_gen/picture/F3/figure_08_2mer_distribution_shift/plot.py`

主要输入的绝对路径：

- `/data/zzt/t233/0-amp_clad/amp_iterative_gen/compare/results/physicochemical/output/experiment_16/real_amp_values.csv`
- `/data/zzt/t233/0-amp_clad/amp_iterative_gen/outputs/experiment_16/intermediate/cycles/cycle_*/proposal_batches/*.csv`

运行命令：

```bash
python versions/baseline/analysis/picture/F3/figure_08_2mer_distribution_shift/plot.py
```
