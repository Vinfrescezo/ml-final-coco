import numpy as np

A = np.array([
    [0, 1, 0],
    [1, 0, 1],
    [0, 1, 0],
], dtype=float)

A_with_loops = A + np.eye(A.shape[0])
degrees = A_with_loops.sum(axis=1)

print(A_with_loops)
print(degrees)

# 用连边两端的度数计算归一化权重
inverse_sqrt_degree = 1 / np.sqrt(degrees)
S = A_with_loops * inverse_sqrt_degree[:, None] * inverse_sqrt_degree[None, :]

# 三个节点各有一个特征，原始值分别是 1、2、3
X = np.array([[1.0], [2.0], [3.0]])

# 每个节点按权重汇总自己和邻居的特征
filtered_X = S @ X
print("滤波后的特征")
print(np.round(filtered_X, 6))
