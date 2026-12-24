from pathlib import Path
import sys

import numpy as np

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
data_dir = Path(__file__).resolve().parents[2] / "CoCo-main" / "dataset" / "amap"
A = np.load(data_dir / "amap_adj.npy", allow_pickle=False)
X = np.load(data_dir / "amap_feat.npy", allow_pickle=False)

X_input = X.astype(np.float32)

# 对角线设为 1，然后按连边两端的度数计算权重
A_with_loops = A.astype(np.float32)
np.fill_diagonal(A_with_loops, 1.0)
degrees = A_with_loops.sum(axis=1)
inverse_sqrt_degree = 1 / np.sqrt(degrees)
S = A_with_loops * inverse_sqrt_degree[:, None] * inverse_sqrt_degree[None, :]

# AMAP 的实验设置使用三轮局部滤波
X_round_1 = S @ X_input
X_local = S @ (S @ X_round_1)

print("邻接矩阵", A.shape)
print("原始特征", X.shape)
print("用于滤波的特征", X_input.shape)
print("三轮滤波后的特征", X_local.shape)

from sklearn.cluster import KMeans

kmeans = KMeans(
    n_clusters=8,
    init="random",
    n_init=20,
    random_state=seed,
)

cluster_ids = kmeans.fit_predict(X_local)
cluster_sizes = np.bincount(cluster_ids, minlength=8)

print("预测标签的形状", cluster_ids.shape)
print("每个簇的节点数", cluster_sizes)
print("节点总数", cluster_sizes.sum())

from scipy.optimize import linear_sum_assignment
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    f1_score,
    normalized_mutual_info_score,
)
from sklearn.metrics.cluster import contingency_matrix

# 读取每个节点的真实类别
y = np.load(data_dir / "amap_label.npy", allow_pickle=False).reshape(-1)

# 表的行是真实类别，列是聚类簇，每格是对应的节点数
counts = contingency_matrix(y, cluster_ids)
true_rows, cluster_columns = linear_sum_assignment(counts, maximize=True)

# 把聚类簇编号映射为真实类别编号
cluster_to_label = dict(zip(
    np.unique(cluster_ids)[cluster_columns],
    np.unique(y)[true_rows],
))
aligned_labels = np.array([cluster_to_label[cluster] for cluster in cluster_ids])

print(f"\nAMAP M1 · seed {seed}")
print(f"ACC      {100 * accuracy_score(y, aligned_labels):.2f}")
print(f"NMI      {100 * normalized_mutual_info_score(y, cluster_ids):.2f}")
print(f"ARI      {100 * adjusted_rand_score(y, cluster_ids):.2f}")
print(f"Macro-F1 {100 * f1_score(y, aligned_labels, average='macro', zero_division=0):.2f}")

from scipy.linalg import solve

# 用加自环并归一化的原图计算 PPR 扩散矩阵
del A_with_loops, S
alpha = 0.2
I = np.eye(A.shape[0], dtype=np.float32)
A_ppr = A.astype(np.float32) + I
scale = 1 / np.sqrt(A_ppr.sum(axis=0))
S_ppr = A_ppr * scale[:, None] * scale[None, :]
diffusion = solve(I - (1 - alpha) * S_ppr, alpha * I, assume_a="pos").copy()

# 把扩散矩阵当作新邻接矩阵，设置自环并对称归一化
del I, A_ppr, S_ppr
np.fill_diagonal(diffusion, 1.0)
diffusion_scale = 1 / np.sqrt(diffusion.sum(axis=1))
S_global = diffusion * diffusion_scale[:, None] * diffusion_scale[None, :]

# 对同一份原始特征做三轮全局滤波，再聚类
X_global = S_global @ (S_global @ (S_global @ X_input))
global_ids = kmeans.fit_predict(X_global)

# 用 M2 的聚类结果重新匹配簇号和真实类别号
global_counts = contingency_matrix(y, global_ids)
true_rows, cluster_columns = linear_sum_assignment(global_counts, maximize=True)
global_to_label = dict(zip(
    np.unique(global_ids)[cluster_columns],
    np.unique(y)[true_rows],
))
global_aligned = np.array([global_to_label[cluster] for cluster in global_ids])

print(f"\nAMAP M2 · seed {seed}")
print(f"ACC      {100 * accuracy_score(y, global_aligned):.2f}")
print(f"NMI      {100 * normalized_mutual_info_score(y, global_ids):.2f}")
print(f"ARI      {100 * adjusted_rand_score(y, global_ids):.2f}")
print(f"Macro-F1 {100 * f1_score(y, global_aligned, average='macro', zero_division=0):.2f}")
