# C 组 · M3 和 M4 的单视角消融

## 汇总建议

请先看根目录的 [C_summary.csv](C_summary.csv)。按原分工，Cora、AMAP、EAT、UAT 各跑 M3 和 M4，每组使用种子 0–4。表中报告 ACC、NMI、ARI 和宏平均 F1 的均值与总体标准差。各项指标均已乘以 100。results 文件夹里的 8 份 CSV 各有 5 条逐次结果。

M3 使用原图的局部视角，M4 使用 PPR 扩散图的全局视角。两个变体都对各自的特征做投影、10 步 EM 低秩重构、残差相加和行归一化，再用 K-means 聚类。

本次将固定随机投影（fixed，第 0 轮）列为建议汇总结果。单视角缺少完整模型一致性损失所需的另一视角。我们在[新版论文第 3.3 节](https://arxiv.org/pdf/2610.11506v1#page=7)中没有找到这两个变体单独更新投影层的明确步骤，因此将固定投影作为一种复现假设。另外用自定义的无监督目标训练投影层 1000 轮（trained_proxy），仅供对照。两种做法与图 2 仍有差距，差距原因尚未确定。

## 如何核对

- code/run_c.py 是实际运行入口。graph.py 实现两种滤波，projection.py 实现单视角投影、低秩重构和训练对照，kmeans_gpu.py 提供聚类函数。此次 K-means 使用 CPU。
- supplement/runs.csv 保存两种做法各 10 个种子的 160 条评分。筛选 mode=fixed 且 seed 为 0–4 即可得到 results 中的 40 条记录。
- supplement/summary.csv 同时列出 5 个和 10 个种子的汇总。筛选 n_seeds=5 且 mode=fixed 即为 C_summary.csv。两组种子有重叠，请勿合并计数。
- supplement/training.csv 和 settings.json 保存训练检查点和运行配置。supplement/comparison.csv 用 10 个种子的均值做对照。code/figure2.csv 是从图 2 估读的参考值，存在读图误差。

## 复跑

在解压后的 C_M3_M4_v1 目录运行以下命令。原始数据集需另备，将 --data 后的路径替换为包含 cora、amap、eat、uat 四个子目录的 dataset 路径，每个子目录需要对应的 adj、feat、label 三个 .npy 文件。--output 需指向尚未创建的目录。

```sh
python -m pip install -r code/requirements.txt
python -B code/run_c.py --data "../CoCo-main/dataset" --device cpu --output repeat
python -B code/summarize.py repeat
```

原始入口会运行 10 个种子的两种设置，并生成含 5 个种子汇总的表。按上述筛选条件即可核对主表。实验使用 Python 3.13.5，EM 和投影训练使用 CuPy 13.6.0 与 CUDA 11.8。以上命令提供 CPU 跑法，运行较慢，数值可能受硬件与浮点运算影响。使用 GPU 时请另装匹配的 CuPy 和 CUDA，设置本机 CUDA_PATH，并将 --device cpu 改为 --device cuda。压缩包不含数据集、依赖安装目录或缓存。
