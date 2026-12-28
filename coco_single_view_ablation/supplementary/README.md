# M1、M2 补充验证

这部分记录两项针对论文图 2 差距的检查。正式的五种子分表见[主 README](../README.md#各数据集的五种子结果)。补充验证使用同一批数据和相同的四项评价指标。[论文 arXiv v1 图 2](https://arxiv.org/html/2610.11506v1#S3.F2)

## 1. 十种子对照

沿用 CoCo 发布代码的数据预处理、滤波和 K-means 设置，在 Cora、AMAP、EAT、UAT 各运行 M1、M2 的种子 0–9。Cora 按发布代码预处理为 500 维，其余三个使用原始特征。逐种子分数保存在原有的[十种子明细](../results/per_seed.csv)，均值和总体标准差见[十种子汇总](../results/summary.csv)。

[十种子与图 2 对照表](ten_seed_comparison.csv)并列记录五种子和十种子的实测均值、总体标准差、图中读数及差值。差值按「实测均值减去图示读数」计算，单位为百分点。五种子统计取同一批运行的种子 0–4。图示读数来自 arXiv v1 PDF 图 2 的柱顶坐标。

- 十种子下，四个数据集的 M1、M2 相对 ACC 排序都与图 2 相符。Cora 的排序由五种子时 M2 较高变为十种子时 M1 较高。
- EAT M1 的四项十种子均值与图示读数在两位小数上一致。
- AMAP 两个变体和 EAT M2 的分数仍明显低于图示。例如 AMAP M1 的十种子平均 ACC 为 30.07%，图示为约 67.07%。把种子从五个增加到十个并未消除这些差距。

复跑命令从小组仓库根目录执行，依赖与数据准备见[主 README](../README.md#配置环境)。

```powershell
.\.venv\Scripts\python.exe -B -X utf8 .\coco_single_view_ablation\scripts\run_m1_m2.py --runs 10 --output-dir .\m1-m2-ten-seed-rerun
```

## 2. PCA 预处理对照

固定种子 0–9，和同一批无 PCA 基线配对比较。AMAP 从 745 维降到 500 维，EAT 从 203 维降到 100 维，UAT 从 239 维降到 100 维。PCA 在滤波前执行，聚类的初始候选节点抽样顺序与基线一致。Cora 在发布设置中已有 PCA，本次对照只覆盖另外三个数据集。

- [加 PCA 的逐种子明细](pca/per_seed.csv)，60 条
- [加 PCA 的均值与总体标准差](pca/summary.csv)，6 组
- [有无 PCA 的四项指标对照](pca/comparison.csv)，24 项。`gap_reduction` 为「加 PCA 前的绝对差减去加 PCA 后的绝对差」，正值表示更接近图示。

| 数据集 | PCA 维数 | M1 ACC（无 PCA → 加 PCA） | M2 ACC（无 PCA → 加 PCA） |
| --- | ---: | ---: | ---: |
| AMAP | 500 | 30.07 → 45.77 | 41.65 → 45.65 |
| EAT | 100 | 48.42 → 46.89 | 30.23 → 30.43 |
| UAT | 100 | 39.79 → 48.77 | 37.94 → 38.94 |

AMAP M1 的 ACC 提高 15.70 个百分点，与图示仍差 21.30 个百分点。UAT M1 的 ACC 与图示只差 0.16 个百分点，另外三项也更接近。EAT M1 原本已十分接近，加入 PCA 后四项都离图示更远。结果说明 PCA 能缩小部分差距，具体作用随数据集而变。

从仓库根目录运行。下面两条命令把输出写到同一个新目录。

```powershell
.\.venv\Scripts\python.exe -B -X utf8 .\coco_single_view_ablation\supplementary\pca\run_pca_comparison.py --runs 10 --coco-dir .\coco_single_view_ablation\CoCo --data-root .\CoCo-main --output-dir .\m1-m2-pca-rerun
.\.venv\Scripts\python.exe -B -X utf8 .\coco_single_view_ablation\supplementary\pca\compare_pca_results.py --output-dir .\m1-m2-pca-rerun
```

## 3. 两版 K-means 初始化

[两版 K-means 初始化对照](kmeans_initialization.md)说明了早期 scikit-learn 和正式 CoCo 复现的中心筛选差异，附有对应的历史提交和源码链接。
