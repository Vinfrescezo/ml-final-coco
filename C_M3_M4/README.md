# CoCo 复现 · C 部分单视角消融实验

本目录复现论文 *Compactness and Consistency: A Conjoint Framework for Deep Graph Clustering* 第 3.3 节、图 2 中的两个变体。代码基于小组使用的 [CoCo 源码](https://github.com/juweipku/CoCo) 修改。

| 变体 | 输入视角 | 共同处理步骤 |
| --- | --- | --- |
| M3 | 在原图上做局部滤波 | 固定投影、低秩重构、残差相加、行归一化、K-means |
| M4 | 在个性化 PageRank 扩散图上做全局滤波 | 同 M3 |

Cora、AMAP、EAT、UAT 各运行两个变体，每组使用种子 0 至 4，共 40 次。查看 [复现日志](reproduction_log.md) 了解实现假设、实验参数和实测结果，也可以直接查看 [逐次记录](results/C_runs.csv) 和 [分组汇总](results/C_summary.csv)。

## 1. 配置环境

实测环境为 Windows 11 x64、CPython 3.13.5、AMD Ryzen 9 7940HX。程序使用 CPU，线程数设为 6，无需配置 CUDA。AMAP 会计算稠密扩散矩阵，运行时需预留数 GB 可用内存。

在 `C_M3_M4/` 目录中打开 PowerShell。安装 64 位 Python 3.13 后执行以下命令。

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

[requirements.txt](requirements.txt) 固定了实验使用的 NumPy、SciPy、PyTorch、scikit-learn、threadpoolctl 和 joblib 版本。PyTorch 安装包版本为 `2.14.1`，实测运行时显示 `2.14.1+cpu`。本目录的 `setup.py` 是数据集参数配置模块，运行入口为 [run_c.py](run_c.py)。

## 2. 准备四个数据集

将 `C_M3_M4/` 放在小组仓库根目录，与 `CoCo-main/` 并列。程序会直接读取公共数据，无需把四个数据集再复制到 C 部分。

```text
ml-final-coco/
├── CoCo-main/
│   └── dataset/
│       ├── cora/
│       ├── eat/
│       ├── uat/
│       └── amap/       （需在本地补齐）
└── C_M3_M4/
    ├── run_c.py
    ├── utils.py
    └── results/        （已提交的原始实验记录）
```

**首次从小组仓库下载时，只需补齐 AMAP。** 仓库提供了 Cora、EAT 和 UAT，公共目录中的 `amap/` 被仓库的 `.gitignore` 排除。解压小组原始 `CoCo-main.zip`，将其中 `CoCo-main/dataset/amap/` 整个目录复制到小组仓库的 `CoCo-main/dataset/` 下。也可将这三个文件放在 `C_M3_M4/dataset/amap/`。数据来源见[作者仓库](https://github.com/juweipku/CoCo)。

程序以 `C_M3_M4/` 为起点，**分别为每个数据集**按顺序查找以下位置，采用第一个同时含有邻接矩阵、节点特征和标签的目录。

| 顺序 | 数据根目录 | 适用场景 |
| ---: | --- | --- |
| 1 | `../CoCo-main/dataset/` | 小组公共数据，优先使用 |
| 2 | `./dataset/` | 独立运行或补充公共目录中缺少的数据集 |
| 3 | `../CoCo-C/CoCo-main/dataset/` | 与原实验文件夹 `CoCo-C/` 并列时，直接复用已有数据 |

每个数据集的三个文件须在同一子目录中。程序启动时会打印选中的路径。如果找不到完整的一组文件，会先列出缺失项并停止，保留上次的输出。下表中的子目录均相对于上面的数据根目录。

| 子目录 | 邻接矩阵 | 节点特征 | 标签 |
| --- | --- | --- | --- |
| `cora/` | `cora_adj.npy` | `cora_feat.npy` | `cora_label.npy` |
| `amap/` | `amap_adj.npy` | `amap_feat.npy` | `amap_label.npy` |
| `eat/` | `eat_adj.npy` | `eat_feat.npy` | `eat_label.npy` |
| `uat/` | `uat_adj.npy` | `uat_feat.npy` | `uat_label.npy` |

## 3. 运行与核对

```powershell
.\.venv\Scripts\python.exe -B -u run_c.py
```

脚本依次运行四个数据集，在每个种子下先计算 M3、再计算 M4。单次输出依次为数据集、变体、种子、ACC、NMI、ARI、宏平均 F1。所有指标均乘以 100。

| 新生成的文件 | 不含表头的行数 | 记录内容 |
| --- | ---: | --- |
| `C_runs.csv` | 40 | 每个数据集、变体和种子的四项指标 |
| `C_summary.csv` | 8 | 每组 5 次结果的均值和总体标准差 |

四个数据集通过路径检查后，脚本会重写 `C_M3_M4/` 下的这两个 CSV。原始提交记录单独存放在 [results/](results/)，重跑不会覆盖。不同系统的数值库可能导致少量差异。比较时先核对数据文件、依赖版本和种子，再比较各组统计量。
