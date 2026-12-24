# CoCo B 部分环境配置与运行说明

## 实验范围

M1 使用原图的局部滤波特征，M2 使用 PPR 扩散图的全局滤波特征。两者都直接对滤波特征做 K-means。M1、M2 的正式实验覆盖 Cora、AMAP、EAT、UAT 四个数据集，每个组合运行 5 个随机种子。B 还负责 EAT、UAT 上的 M5，并在小组报告和汇报中讲解主结果。

## 测试环境

Windows 11（构建号 26300），Python 3.14.6，Intel Core i5-1340P CPU。M1、M2 的线性代数和聚类线程数上限为 4。依赖版本见 `requirements-m1-m2.txt`。M5 的 PyTorch 环境、设备和运行命令随实测记录补充。

在 `part_b` 目录打开 PowerShell。新环境可以用下列命令创建，已有相同依赖时可以直接用现有 Python。

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r .\requirements-m1-m2.txt
```

## 数据与参数

使用 ICLR 2026 论文 *Compactness and Consistency: A Conjoint Framework for Deep Graph Clustering* 的 [CoCo 官方实现](https://github.com/juweipku/CoCo)及课程工作区中提供的 `CoCo-main.zip`。脚本默认先查找 `part_b` 上一级的 `CoCo-main.zip`，然后查找小组仓库里的 `CoCo-main/dataset/`。也可用 `--archive` 指定数据包，或用 `--data-dir` 指定已经解压的数据目录。数据集包含带数据集前缀的 `adj.npy`、`feat.npy`、`label.npy`。小组仓库含 Cora、EAT、UAT，AMAP 需使用本地数据包或自行准备解压目录。

本机数据包 SHA-256 为 `db7dfdd0ad53ded238838bcb0a4b47e6222b346fa461e05f62b1e2c8f96c1367`。

| 数据集 | 原始特征维数 | PCA 后维数 | 滤波次数 | 簇数 |
| --- | ---: | ---: | ---: | ---: |
| Cora | 1433 | 500 | 2 | 7 |
| AMAP | 745 | 745 | 3 | 8 |
| EAT | 203 | 203 | 3 | 4 |
| UAT | 239 | 239 | 3 | 4 |

PPR 的传送概率 α 为 0.2。脚本用 NumPy 和 SciPy 实现官方代码中的归一化与滤波，用 scikit-learn 的 K-means 做 CPU 聚类。每个种子使用 `init="random"`、`n_init=20`。scikit-learn 完成 20 次聚类后按簇内平方和选结果。官方代码先比较 20 组初始中心与样本间的距离之和，再从选出的初始中心执行一次聚类。PPR 线性求解使用 float32。初始化、数值精度和软件版本是和论文图 2 比较时需要记录的差异。

## Cora 验证

在 `part_b` 目录执行，得到同一随机种子下的两行记录。使用现有环境时可将解释器路径换成 `python`。

```powershell
.\.venv\Scripts\python.exe .\run_m1_m2.py --datasets cora --seeds 0 --output .\results\cora_seed0.csv
```

CSV 记录数据集、变体、种子及 ACC、NMI、ARI、macro-F1，所有指标均乘以 100。ACC 和 macro-F1 使用匈牙利算法对齐标签。控制台记录各数据集的准备时间和整条命令的用时。将实际执行时间、环境和遇到的问题填入 `复现日志.md`。

## 四个数据集的五种子实验

下面的命令在 `part_b` 目录运行，假设课程的 `CoCo-main.zip` 位于小组仓库目录旁边。数据包放在其他位置时，修改 `--archive` 后面的路径。新建虚拟环境后运行时，将 `python` 替换成 `.\.venv\Scripts\python.exe`。

```powershell
python -X utf8 .\run_m1_m2.py --archive ..\..\CoCo-main.zip --datasets cora amap eat uat --seeds 0 1 2 3 4 --output .\results\m1_m2_runs.csv
python -X utf8 .\summarize_m1_m2.py .\results\m1_m2_runs.csv .\results\m1_m2_summary.csv
```

第一条命令写入 40 行[逐种子结果](results/m1_m2_runs.csv)。第二条命令先核对每个数据集和变体是否恰好有种子 0–4 的五行，再对每个指标单独计算均值和总体标准差，输出 8 行[汇总数据](results/m1_m2_summary.csv)。计算时保留原始精度，表格展示时保留两位小数。

设某组某个指标的五次分数为 $x_0,\ldots,x_4$。均值是 $\bar{x}=\sum_{i=0}^{4}x_i/5$，标准差是 $\sigma=\sqrt{\sum_{i=0}^{4}(x_i-\bar{x})^2/5}$。代码里的 `mean(axis=0)` 和 `std(axis=0, ddof=0)` 分别按列计算这两个值。分母取 5，与 CoCo 官方训练脚本中 NumPy 的 `std()` 默认设置一致。在 Excel 中可用 `AVERAGE` 和 `STDEV.P` 对同一组的五个分数计算。

## 主结果与 M5

小组已有的 Table 1 主结果在仓库根目录的 `old_logs/`，对应的环境和超参数见根目录的 `环境配置说明.md`。已有 M5 日志对应 Cora。B 部分后续在同一套小组训练环境下用 `CoCo-main/train.py` 的 `--no_compact` 跑 EAT、UAT。
