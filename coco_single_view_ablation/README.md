# CoCo 单视角消融实验

刘龙雨负责 Cora、AMAP、EAT 和 UAT 上的 M1、M2 单视角消融。M1 对原图的局部滤波特征做 K-means，M2 对 PPR 扩散图的全局滤波特征做 K-means。入口直接调用 CoCo 的数据加载、滤波、聚类和评估函数。[CoCo 发布代码](https://github.com/juweipku/CoCo/tree/ba4ac161e4270a7b48e9b09c49bf8ba449e2afae)

## 仓库中的位置

| 路径 | 用途 |
| --- | --- |
| `CoCo-main/` | 小组共享的 CoCo 源码和 `dataset/` 数据 |
| [scripts/run_m1_m2.py](scripts/run_m1_m2.py) | 实验入口，负责切换源码、适配 CPU 和导出结果 |
| `coco_single_view_ablation/CoCo/` | 随实验提交的四个 CoCo 源文件，用于运行固定版本 |
| [results/per_seed.csv](results/per_seed.csv) · [results/summary.csv](results/summary.csv) | 10 个种子的总明细与总汇总 |
| [补充验证](supplementary/README.md) | 十种子与论文图 2 对照、PCA 实验记录与复跑命令 |
| [requirements.txt](requirements.txt) · [复现日志.md](复现日志.md) | 依赖版本与复现记录 |

## 配置环境

下列命令均从 `ml-final-coco` 仓库根目录运行。测试环境为 Windows 11、Python 3.14.6、Intel Core i5-1340P、PyTorch 2.9.1+cpu。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install "torch==2.9.1+cpu" --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r .\coco_single_view_ablation\requirements.txt
```

## 准备数据

默认从 `CoCo-main/dataset/<数据集>/` 读取 `<数据集>_adj.npy`、`<数据集>_feat.npy`、`<数据集>_label.npy`。Git 仓库提供 Cora、EAT 和 UAT。AMAP 数据目录受仓库的 `.gitignore` 排除，新克隆需先从链接下载 `amap.zip`，再把三个 `.npy` 文件放到 `CoCo-main/dataset/amap/`。校验值见[复现日志](复现日志.md#代码与数据来源)。[AMAP 数据包](https://drive.google.com/file/d/1qqLWPnBOPkFktHfGMrY9nu8hioyVZV31/view)

如果数据另存他处，用 `--data-root` 指向包含 `dataset/` 的目录。比如数据在 `D:/GraphData/dataset/amap/`，则传入 `--data-root D:/GraphData`。

| 数据集 | 节点 × 原始特征 | PCA | 滤波轮数 | 簇数 |
| --- | ---: | --- | ---: | ---: |
| Cora | 2708 × 1433 | 500 维 | 2 | 7 |
| AMAP | 7650 × 745 | 关闭 | 3 | 8 |
| EAT | 399 × 203 | 关闭 | 3 | 4 |
| UAT | 1190 × 239 | 关闭 | 3 | 4 |

## 运行与导出

使用同级 `CoCo-main` 的源码和数据，默认运行种子 0–9。

```powershell
.\.venv\Scripts\python.exe -B -X utf8 .\coco_single_view_ablation\scripts\run_m1_m2.py --output-dir .\m1-m2-rerun
```

使用实验目录随附的 CoCo 源码，继续读取同一份共享数据。

```powershell
.\.venv\Scripts\python.exe -B -X utf8 .\coco_single_view_ablation\scripts\run_m1_m2.py --coco-dir .\coco_single_view_ablation\CoCo --data-root .\CoCo-main --output-dir .\m1-m2-rerun-local
```

如需单独运行种子 0–4，在命令中加 `--runs 5`。例如只跑 EAT 和 UAT，并将两张表保存到单独目录。

```powershell
.\.venv\Scripts\python.exe -B -X utf8 .\coco_single_view_ablation\scripts\run_m1_m2.py --datasets eat uat --runs 5 --output-dir .\m1-m2-five-seeds
```

完整运行导出 80 行明细和 8 行汇总。每个数据集与变体独立分组，ACC、NMI、ARI 和 Macro-F1 均用百分数尺度记录。均值和总体标准差（`ddof=0`）使用逐种子原始分数计算，汇总保留两位小数。Excel 中可用 `AVERAGE` 和 `STDEV.P` 核对。

## 各数据集的五种子结果

从逐种子总表取种子 0–4 的分数，重新计算各数据集的均值与总体标准差。每份明细含 M1 和 M2 各 5 行，每份汇总含 2 行。

| 数据集 | 逐种子结果 | 均值与总体标准差 |
| --- | --- | --- |
| Cora | [明细](results/cora/per_seed.csv) | [汇总](results/cora/summary.csv) |
| AMAP | [明细](results/amap/per_seed.csv) | [汇总](results/amap/summary.csv) |
| EAT | [明细](results/eat/per_seed.csv) | [汇总](results/eat/summary.csv) |
| UAT | [明细](results/uat/per_seed.csv) | [汇总](results/uat/summary.csv) |
