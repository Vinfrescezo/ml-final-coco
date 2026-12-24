# CoCo 单视角消融实验环境与运行说明

实验负责人为刘龙雨。实验复现

## 实验范围

本实验复现论文图 2 中的 M1、M2 单视角消融。M1 使用原图的局部滤波特征，M2 使用 PPR 扩散图的全局滤波特征。两者都直接对滤波特征做 K-means，无需模型训练。

Cora、AMAP、EAT、UAT 上的 M1 和 M2 均已完成种子 0–4 的实验，共 40 次。执行过程见[复现日志](复现日志.md)。

| 路径 | 内容 |
| --- | --- |
| `scripts/run_cora.py`、`run_eat.py`、`run_uat.py`、`run_amap.py` | 各数据集的运行入口，每次运行一个种子的 M1 和 M2 |
| `scripts/summarize_runs.py` | 核对四份日志并导出逐种子明细和统计汇总 |
| `examples/local_laplacian.py` | 三节点小图上的局部拉普拉斯滤波演示 |
| [`results/`](results/) | 四份运行日志、[逐种子明细](results/per_seed.csv)和[结果汇总](results/summary.csv) |

## 测试环境

Windows 11（构建号 26300）、Python 3.14.6、Intel Core i5-1340P CPU。依赖版本见 `requirements.txt`。

在 `coco_single_view_ablation` 目录打开 PowerShell。新环境可以用下列命令创建，已有相同依赖时可以直接用现有 Python。

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r .\requirements.txt
```

## 数据与参数

实验数据来自 CoCo 官方实现中提供的 `CoCo-main.zip`。四个运行脚本从仓库的 `CoCo-main/dataset/<数据集>/` 读取带数据集前缀的 `adj.npy`、`feat.npy`、`label.npy`。Cora、EAT、UAT 已在小组仓库中，AMAP 的三个文件需放到 `CoCo-main/dataset/amap/`。[CoCo 官方实现](https://github.com/juweipku/CoCo)

本机数据包 SHA-256 为 `db7dfdd0ad53ded238838bcb0a4b47e6222b346fa461e05f62b1e2c8f96c1367`。

| 数据集 | 原始特征维数 | PCA 后维数 | 滤波次数 | 簇数 |
| --- | ---: | ---: | ---: | ---: |
| Cora | 1433 | 500 | 2 | 7 |
| AMAP | 745 | 745 | 3 | 8 |
| EAT | 203 | 203 | 3 | 4 |
| UAT | 239 | 239 | 3 | 4 |

PPR 的传送概率 α 为 0.2。脚本用 NumPy 和 SciPy 实现官方代码中的归一化与滤波，用 scikit-learn 的 K-means 做 CPU 聚类。每个种子使用 `init="random"`、`n_init=20`。scikit-learn 完成 20 次聚类后按簇内平方和选结果。官方代码先比较 20 组初始中心与样本间的距离之和，再从选出的初始中心执行一次聚类。PPR 线性求解使用 float32。初始化、数值精度和软件版本是和论文图 2 比较时需要记录的差异。

CSV 中的 ACC、NMI、ARI 和 Macro-F1 都乘以 100。ACC 和 Macro-F1 使用匈牙利算法对齐标签。

## 运行实验

在实验目录执行。命令末尾的 `0` 是种子编号。使用虚拟环境时，将 `python` 换成 `.\.venv\Scripts\python.exe`。

```powershell
python -X utf8 .\examples\local_laplacian.py
python -X utf8 .\scripts\run_cora.py 0
```

下面的命令运行四个数据集的种子 0–4，保存四份运行日志，并生成 40 行明细和 8 行汇总。

```powershell
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
foreach ($dataset in 'cora', 'eat', 'uat', 'amap') {
    $threads = if ($dataset -in 'eat', 'uat') { '2' } else { '4' }
    $env:OMP_NUM_THREADS = $threads
    $env:MKL_NUM_THREADS = $threads
    $env:LOKY_MAX_CPU_COUNT = $threads
    & {
        foreach ($seed in 0..4) {
            Write-Output "--- $($dataset.ToUpperInvariant()) seed $seed ---"
            python -X utf8 ".\scripts\run_$dataset.py" $seed
            if ($LASTEXITCODE -ne 0) { throw "$dataset seed $seed failed" }
        }
    } | Tee-Object -FilePath ".\results\${dataset}_seeds_0-4.txt"
}
python -X utf8 .\scripts\summarize_runs.py
```

均值等于五次分数之和除以 5。总体标准差是五个平方偏差的平均值再开平方，分母同为 5（`ddof=0`）。在 Excel 中可用 `AVERAGE` 和 `STDEV.P` 计算。两张 CSV 都使用日志中保留两位小数的分数。
