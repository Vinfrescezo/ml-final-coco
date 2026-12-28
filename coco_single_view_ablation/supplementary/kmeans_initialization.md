# 两版 K-means 初始化对照

M1、M2 的早期试跑用 scikit-learn，正式复现改用 CoCo 发布的 K-means。两版都先给定簇数，再迭代分配节点和更新簇中心。它们在不同阶段筛选候选中心。

| 设置 | 早期试跑 | 正式复现 |
| --- | --- | --- |
| 实现 | scikit-learn 的 `KMeans(init="random", n_init=20, random_state=seed)` | CoCo 的 `kmeans`，在 CPU 上运行 |
| 抽样 | 每次重启随机初始化一组中心，共 20 组 | 用 NumPy 从节点中不放回抽取一组中心，共 20 组 |
| 评分 | 20 次 K-means 分别完成迭代后，计算各自最终的簇内平方和 | 开始迭代前，计算所有节点到该组**所有候选中心**的平方欧氏距离总和 |
| 输出 | 选出最终簇内平方和最小的那次聚类结果 | 选出总距离最小的一组中心，再从这一组开始运行一次 K-means |

例如 Cora 有 7 个簇，所以每组包含 7 个初始中心。早期评分只用每个节点到它**最终所属中心**的距离。CoCo 的初始化评分则包含每个节点到该组 7 个**候选中心**的距离。

- 早期复现的设置可在提交 `0054429` 的 [Cora 试跑脚本](https://github.com/Vinfrescezo/ml-final-coco/blob/0054429c3429754dad86057bf16e9922ba3f0d7b/coco_single_view_ablation/scripts/run_cora.py#L31-L40) 中核对。
- 正式复现从提交 `7c36248` 开始调用 [CoCo 中心筛选和迭代代码](https://github.com/Vinfrescezo/ml-final-coco/blob/7c36248f01a7cf1f4a9365c4dbacc599b69a245d/coco_single_view_ablation/CoCo/kmeans_gpu.py#L49-L81)，CPU 适配见[当前实验入口](../scripts/run_m1_m2.py)。
- [五种子主表](../README.md#各数据集的五种子结果)、[十种子对照](ten_seed_comparison.csv)和 [PCA 补充实验](pca/comparison.csv)都使用正式版的聚类流程。PCA 对照只改变输入特征，保留基线的初始候选节点抽样顺序。

历史试跑与正式复现还存在预处理细节、数值运算和评估实现方面的变化。两版汇总的差值只能描述流程之间的整体变化，不能直接当作更换初始中心筛选规则的单独效应。
