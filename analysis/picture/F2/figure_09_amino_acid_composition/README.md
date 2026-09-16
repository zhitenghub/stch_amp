# 图9：长度匹配后real-AMP与SCTH-AMP的氨基酸组成

本目录分别比较SCTH-AMP筛选前Decoder原始输出和周期内筛选候选与real-AMP的20种标准
氨基酸组成（AAC）。两张图均采用单序列等权统计，横轴按照
`ACDEFGHIKLMNPQRSTVWY`排列，纵轴以0–1小数表示平均占比。real-AMP使用中性灰色
（`#999999`），SCTH-AMP使用柔和紫红色（`#CC79A7`）。

## 两张图片

- `output/amino_acid_composition.pdf/tiff`：8,308条周期内筛选候选与8,308条real-AMP；
- `output/amino_acid_composition_raw_decoder.pdf/tiff`：14,670条筛选前Decoder原始输出
  与全部14,670条real-AMP。

两张图的图例均只写`SCTH-AMP`。具体数据阶段由文件名、本README和论文图注明确区分。

## SCTH-AMP数据范围

### 周期内筛选候选

现有图中的`SCTH-AMP`对应`experiment_16`的16,670条唯一候选，数据来自
`outputs/experiment_16/generation/all_candidates.csv`。这些序列已经过基础约束、主预测
模型评价与周期内选择，但尚未经过最终独立CNN审计。因此，该图分析的是独立审计前候选
集合，而不是全部解码提案或最终2,460条共同通过序列。

### Decoder原始输出

新增图从20个外周期、128个`proposal_batches/*.csv`中读取全部259,264条Decoder提案。
读取发生在基础序列约束、MIC/HC50预测筛选和周期内选择之前，不依据规则字段或预测分数
删除序列。全部提案均为非空、仅含20种标准氨基酸且彼此不重复，精确唯一率为100%。

该集合汇总了整个SCTH-AMP迭代搜索过程实际探索的序列，而不是某一个固定迭代或最终一轮
生成器的输出。各轮按照实际生成的提案数贡献样本，没有执行迭代间等量重采样。

## real-AMP参考集合

real-AMP不是单一数据库，而是以下三个已知AMP来源经过统一过滤与跨来源精确去重后得到的
参考集合：

- DBAASP：由18,033条记录过滤得到5,416条唯一序列；
- APD 2024 natural AMPs：2,400条序列通过过滤，其中599条已存在于DBAASP，新增
  1,801条；
- DRAMP 3.0 natural AMPs：得到9,171条来源内唯一序列，其中1,718条已存在于前两个
  来源，新增7,453条。

所有来源均限制为11–40 aa、大写且完全由20种标准氨基酸组成。DBAASP还排除了N/C端
修饰及存在成键信息的记录；APD和DRAMP的FASTA快照不含完整的修饰与成键元数据，因此
仅执行序列层面的共同过滤。最终并集包含14,670条唯一real-AMP序列。real-AMP在本图中
仅作为已知AMP的组成参照，不能视为独立实验验证集。

## 长度匹配

### 筛选候选图

对于每一个长度\(l\)，分别统计real-AMP与筛选候选的可用序列数，并令该层匹配数为：

\[
n_l=\min\left(n_{l,\mathrm{real}},n_{l,\mathrm{selected}}\right).
\]

使用固定随机种子2026，从两个集合的相应长度层分别无放回抽取\(n_l\)条序列，最终每组
得到8,308条。两组在11–40 aa范围内每个长度对应的序列数完全相同。

### Decoder原始输出图

原始提案池在每个长度层均可覆盖real-AMP的全部序列，因此保留全部14,670条real-AMP，
并使用固定随机种子2030，从259,264条原始提案的相应长度层中无放回抽取完全相同的数量。
匹配后两组均为14,670条，逐长度分布完全一致。

两张图的匹配队列规模和长度分布不同，因此各自适用于与图内real-AMP作比较；不能把两张
图中SCTH-AMP组成的变化全部归因于筛选，严格的筛选前后差异还会受到匹配队列差异影响。

## AAC计算

对于长度为\(L_i\)的第\(i\)条序列，残基\(a\)的占比为：

\[
f_{i,a}=\frac{n_{i,a}}{L_i},\qquad
\bar f_a=\frac{1}{N}\sum_{i=1}^{N}f_{i,a},
\]

其中\(n_{i,a}\)为残基\(a\)在该序列中的出现次数，柱高为组内所有序列的\(\bar f_a\)。
先在每条序列内计算占比，再进行组内平均，可避免较长序列因包含更多残基而获得更高权重。

本图用于描述生成过程和筛选候选的残基组成偏好，并解释两组理化性质差异的组成基础；它
不用于证明序列多样性或实验抗菌活性。

## 结果

### Decoder原始输出

长度匹配后，原始输出中R、K、V和I的平均占比分别为9.87%、10.53%、10.50%和8.57%，
real-AMP中分别为8.08%、8.88%、5.57%和6.19%，对应差值为+1.79、+1.64、+4.93和
+2.38个百分点。原始输出还保留了较广的残基组成：D为2.58%、E为3.26%，没有出现筛选
候选中酸性残基接近耗尽的情况。该结果表明，SCTH-AMP在整个迭代搜索过程中已形成一定的
阳离子和支链疏水残基偏好，但总体组成偏移弱于周期内选择后的候选。

### 周期内筛选候选

筛选候选中R、K、V和I的平均占比分别为15.47%、13.46%、12.09%和10.51%，匹配的
real-AMP中分别为8.14%、10.90%、5.79%和6.43%，对应差值为+7.33、+2.56、+6.30和
+4.08个百分点。D和E在筛选候选中分别为0.63%和0.61%，低于real-AMP中的2.50%和
2.26%。

与原始输出图共同观察时，周期内候选表现出更强的R/K/V/I偏移以及更低的D/E占比。这与
图8的二肽结果一致，支持“广泛探索—定向富集”的解释：Decoder提案覆盖相对广泛的组成
空间，而多目标选择将候选进一步集中到阳离子及部分疏水残基相关的序列区域。这仍是组成
层面的计算观察，不能单独证明实验活性、选择性或作用机制。

## 文件与复现

绘图代码的绝对路径：

`/data/zzt/t233/0-amp_clad/amp_iterative_gen/picture/figure_09_amino_acid_composition/plot.py`

主要输入的绝对路径：

- `/data/zzt/t233/0-amp_clad/amp_iterative_gen/compare/results/physicochemical/output/experiment_16/real_amp_values.csv`
- `/data/zzt/t233/0-amp_clad/amp_iterative_gen/outputs/experiment_16/intermediate/cycles/cycle_*/proposal_batches/*.csv`

运行命令：

```bash
python versions/baseline/analysis/picture/figure_09_amino_acid_composition/plot.py
```
