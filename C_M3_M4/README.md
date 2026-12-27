# CoCo C 组 · M3、M4 单视角消融（固定参数版）

[实验汇总表](C_summary.csv) 记录四个数据集上 M3 和 M4 的均值与总体标准差。ACC、NMI、ARI、宏平均 F1 均乘以 100。[逐次结果](results/) 含 8 份 CSV，每份 5 个随机种子（0–4），共 40 条记录。

## 直接运行

使用 Python 3.13.5 和 CPU。在解压后的本目录中执行下列命令，将 --data 后的路径换成原始 CoCo 项目的 dataset 路径。

```powershell
python -m pip install -r code/requirements.txt
python -B code/run_c.py --data "../CoCo-main/dataset"
```

数据目录需包含 cora、amap、eat、uat 四个子目录。每个子目录有邻接矩阵、特征和标签三个文件，例如 cora/cora_adj.npy、cora/cora_feat.npy、cora/cora_label.npy。数据集需另备。

程序只读取原始数据和源码，固定参数保存在 [code/run_c.py](code/run_c.py) 的 PRESETS 中。运行后在当前目录新建带时间戳的 C_results_… 文件夹，输出 C_summary.csv、results/ 和 supplement/。可用 --out 指定新目录。已有目录不会被覆盖。

## 固定配置

| 数据集 | 配置 | 滤波层数 | 投影前处理 |
| --- | --- | ---: | --- |
| Cora | unit_source | 2 | 滤波前 PCA 至 500 维，滤波后逐行 L2 归一化 |
| AMAP | paper3 | 3 | 保留滤波输出 |
| EAT | center_unit3 | 3 | 特征中心化后逐行 L2 归一化 |
| UAT | unit_source | 3 | 逐行 L2 归一化 |

同一数据集的 M3 和 M4 使用同一套参数。M3 使用局部原图，M4 使用全局 PPR 扩散图。各自使用带偏置的固定随机投影，执行 10 步 EM 低秩重构，子空间维度为 64。重构与原投影相加后逐行 L2 归一化。K-means++ 每个种子运行 20 次初始化，按簇内平方和选解。聚类完成后才读取真实标签评分。

## 已有记录与复跑输出

[supplement](supplement/) 保存之前按数据集调参的日志、配置排名和对照表。当时使用种子 10–12 比较 10 套配置，按每个数据集两个变体共 8 项评分与论文图 2 估读值的平均绝对偏差选择参数。选参用过相同数据集的评价结果，因此属于探索性调参，不能当作独立验证。

[历史对照表](supplement/comparison.csv) 中 new_mean 和 new_std 为本组实测统计，fig2_estimate 为图中估读值。原始日志中的源码校验值对应当时的程序。本版沿用已选参数，省去选参和论文对照步骤。历史对照表和配置排名仅供查阅，新运行的日志记录本版源码校验值。不同硬件或数值库可能造成结果波动。
