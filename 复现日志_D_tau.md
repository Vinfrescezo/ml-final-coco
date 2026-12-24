# D. τ 敏感性实验复现日志

- 对应分工：成员 D（τ 敏感性扩展实验）
- 复现日期：2026-12-24
- 实验时间：2026-12-24 20:23–21:18（UTC+8）
- 代码仓库：`Vinfresco/ml-final-coco`，PR #2，分支 `part-D`
- 运行目录：`CoCo-main/`（本机：`D:\学习\CoCo-main\CoCo-main`）
- 原始日志：本机 `logs/D_tau/`；提交到 `part-D` 分支的目录为仓库根目录 `D_tau/`

## 1. 实验目标

固定其他超参数，仅改变一致性损失中的温度参数 τ，在 Cora 和 AMAP 上测试模型对 τ 的敏感性。τ 取 `0.02`、`0.10`、`0.20`，每个配置使用 3 个随机种子。

## 2. 运行环境

| 项目 | 配置 |
|:--|:--|
| 操作系统 | Windows 11（10.0.26300） |
| Python | 3.13.15 |
| Python 解释器 | `D:\python\python.exe` |
| PyTorch | 2.9.1+cu128 |
| CUDA | 12.8，`torch.cuda.is_available() == True` |
| GPU | NVIDIA GeForce RTX 5060 Laptop GPU |
| NumPy | 2.5.4 |
| scikit-learn | 1.10.0 |
| 训练设备 | CUDA |

## 3. 代码支持

- `opt.py` 提供 `--tau` 参数：`type=float`、`default=None`。
- `setup.py` 在解析完各数据集的默认超参数后，如果传入了 `--tau`，就用该值覆盖 `args.consistency_t`。
- `consistency_loss.py` 使用 `args.consistency_t` 作为相似度 logits 的温度。
- 未传 `--tau` 时，Cora、AMAP 使用默认值 `consistency_t = 0.1`；BAT 的默认值为 `0.02`。
- D 实验只在命令中改变 `--tau`，不改变 Cora/AMAP 的其他默认配置。

## 4. 固定设置

### 4.1 各数据集固定超参数

来自 `setup.py`：

| 参数 | Cora | AMAP |
|:--|--:|--:|
| `t`（Laplacian 滤波次数） | 2 | 3 |
| `lr` | 5e-3 | 1e-5 |
| `n_input` | 500 | -1 |
| `dims` | 1500 | 500 |
| `activate` | leakyrelu | ident |
| `beta` | 20 | 6 |

### 4.2 公共设置

- 随机种子：seed = 0、1、2（`--runs 3`；`train.py` 使用 `range(args.runs)` 作为 seed）
- 每个 seed 训练 1000 个 epoch（`train.py` 中固定为 `range(1000)`；`--epochs` 参数当前未实际使用）
- `k = 64`，`stage_num = 10`
- `alpha_value = 0.2`，`lamd = 0.1`
- 每个 seed 按训练过程中 ACC 最优的 epoch 记录 ACC/NMI/ARI/F1，再对 3 个 seed 取均值和标准差；标准差使用 NumPy 默认的 `ddof=0`
- 实际训练次数：6 个配置 × 3 个 seed = 18 次训练

## 5. 复现步骤

在包含 `train.py` 的项目目录中打开 PowerShell：

```powershell
cd "D:\学习\CoCo-main\CoCo-main"
New-Item -ItemType Directory -Force logs\D_tau | Out-Null
```

依次运行 6 个配置：

```powershell
D:\python\python.exe train.py --dataset cora --runs 3 --tau 0.02 --log logs/D_tau/cora_tau0.02.csv
D:\python\python.exe train.py --dataset cora --runs 3 --tau 0.10 --log logs/D_tau/cora_tau0.10.csv
D:\python\python.exe train.py --dataset cora --runs 3 --tau 0.20 --log logs/D_tau/cora_tau0.20.csv

D:\python\python.exe train.py --dataset amap --runs 3 --tau 0.02 --log logs/D_tau/amap_tau0.02.csv
D:\python\python.exe train.py --dataset amap --runs 3 --tau 0.10 --log logs/D_tau/amap_tau0.10.csv
D:\python\python.exe train.py --dataset amap --runs 3 --tau 0.20 --log logs/D_tau/amap_tau0.20.csv
```

如果换一台机器复现，将命令中的 `D:\python\python.exe` 替换为本机的 Python 解释器即可。

注意事项：

- `train.py` 以 `a+` 模式追加日志。重新运行同一个配置前，请先删除旧 CSV，或改用新的日志文件名，否则会追加出重复的 seed 行。
- 不要用 `--runs 1` 重复运行 3 次来代替 `--runs 3`；`--runs 3` 会依次使用 seed 0、1、2。
- 本次 Cora 的 τ=0.10 是重新运行的 3-seed 结果，不是 Table 1 中 10-seed 的主结果。

## 6. 日志校验

6 个配置文件均包含：

- 1 行数据集名；
- 1 行 `ACC, NMI, ARI, F1` 表头；
- 3 行 seed 结果；
- 4 行 mean/std（依次对应 ACC、NMI、ARI、F1）。

即每个日志有 3 个有效 seed 和完整的均值/标准差，没有缺行或重复 seed。

## 7. 结果

数值为 3 个 seed 的 `均值 ± 标准差`；粗体为每个数据集内该指标的最优 τ。

| 数据集 | τ | ACC | NMI | ARI | F1 |
|:--|--:|--:|--:|--:|--:|
| Cora | 0.02 | 78.02 ± 1.05 | 59.64 ± 0.73 | 59.02 ± 2.09 | 75.16 ± 2.00 |
| Cora | 0.10 | 79.05 ± 0.33 | 62.15 ± 1.34 | **60.26 ± 0.51** | 76.37 ± 1.54 |
| Cora | 0.20 | **79.21 ± 0.47** | **62.29 ± 1.55** | 59.58 ± 1.80 | **76.56 ± 1.54** |
| AMAP | 0.02 | 78.45 ± 0.87 | 68.87 ± 0.37 | 59.38 ± 0.73 | **73.00 ± 0.72** |
| AMAP | 0.10 | **78.78 ± 0.65** | **69.80 ± 1.54** | **61.23 ± 1.41** | 72.85 ± 1.74 |
| AMAP | 0.20 | 78.65 ± 0.76 | 68.35 ± 0.85 | 60.09 ± 1.00 | 72.17 ± 1.19 |

## 8. 结果分析

- **Cora**：τ=0.20 在 ACC、NMI、F1 上最优，τ=0.10 在 ARI 上最优；τ=0.02 相比 τ=0.10 的 NMI、ARI、F1 分别低 2.51、1.24、1.21。
- **AMAP**：τ=0.10 在 ACC、NMI、ARI 上最优；F1 最高为 τ=0.02 的 73.00，τ=0.10 为 72.85，两者仅差 0.15；τ=0.20 的 NMI、ARI、F1 均低于 τ=0.10。
- **整体**：τ 在 `[0.02, 0.20]` 范围内没有出现大幅性能下降，默认 τ=0.10 是较稳健的选择；Cora 略偏好 0.20，AMAP 略偏好 0.10。结合 3 个 seed 的标准差来看，多数差异在 1 个点左右，个别差异（如 Cora τ=0.02 的 NMI）较明显；但只有 3 个 seed，不宜将小幅提升表述为显著提升。

## 9. 复现结论

D 部分实验复现完成：Cora、AMAP 各 3 个 τ 配置，每个配置 3 个 seed（共 18 次训练），均得到有效日志；统计结果完整。τ 取 0.10 时整体表现稳定，可作为默认值；在 Cora 上可小幅尝试 0.20，在 AMAP 上 0.10 更均衡。

## 10. 相关文件

- `opt.py`：`--tau` 参数
- `setup.py`：`--tau` 对 `args.consistency_t` 的覆盖逻辑
- `consistency_loss.py`：温度参数的使用位置
- `D_tau/`（本地 `logs/D_tau/`）：6 个原始日志
- `README_D_tau.md`：结果表与说明
- 本文件：`复现日志_D_tau.md`

## 11. 备注

如果老师要求 Cora 的 τ=0.10 严格复用 Table 1 的 10-seed 主结果，可以将该行换成主结果中的数值，但必须在表注中写明 seed 数，不能与本次 D 实验的 3-seed 结果混用。
