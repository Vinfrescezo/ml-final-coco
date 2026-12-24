"""C 部分：在此目录运行 python run_c.py，输出 40 次测量与 8 组汇总。
依赖 numpy、scipy、torch、scikit-learn 和 threadpoolctl。默认使用 CPU。
"""
import csv
import os
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from model import SingleViewCompact
from opt import args
from setup import setup_args
from utils import diffusion_adj, laplacian_filtering, load_graph_data, phi, resolve_dataset_dir, setup_seed


DATASETS = ("cora", "amap", "eat", "uat")
SEEDS = range(5)
METRICS = ("ACC", "NMI", "ARI", "F1_macro")
HERE = Path(__file__).resolve().parent


def prepare_views():
    x, labels, adj, n, clusters = load_graph_data(args.dataset)
    assert adj.shape == (n, n) and labels.shape == (n,)
    local = laplacian_filtering(adj, x, args.t)
    ppr = diffusion_adj(adj, transport_rate=args.alpha_value)
    glob = laplacian_filtering(ppr, x, args.t)
    return {"M3": local, "M4": glob}, labels, clusters


@torch.no_grad()
def evaluate(filtered, labels, clusters, seed):
    # 同一数据集和种子下，两次重置随机数，配对投影、EM 初值和聚类初值。
    setup_seed(seed)
    model = SingleViewCompact(filtered.shape[1], args).eval()
    embedding = model(filtered)
    if embedding.shape != (len(labels), args.dims) or not torch.isfinite(embedding).all():
        raise ValueError("Invalid compact embedding")
    acc, nmi, ari, f1, pred, _ = phi(embedding, labels, clusters)
    if len(np.unique(pred)) != clusters:
        raise ValueError(f"Missing cluster: {args.dataset}, seed={seed}")
    return acc, nmi, ari, f1


def main():
    os.chdir(HERE)
    torch.set_num_threads(6)
    # 在打开输出文件前检查输入，避免缺少数据时清空上次运行记录。
    for dataset in DATASETS:
        print(f"{dataset}: {resolve_dataset_dir(dataset)}")
    with (HERE / "C_runs.csv").open("w", newline="", encoding="utf-8-sig") as raw, \
         (HERE / "C_summary.csv").open("w", newline="", encoding="utf-8-sig") as out:
        runs, summary = csv.writer(raw), csv.writer(out)
        runs.writerow(["dataset", "variant", "seed", *METRICS])
        summary.writerow(["dataset", "variant"] +
                         [f"{m}_{stat}" for m in METRICS for stat in ("mean", "std")])
        for dataset in DATASETS:
            args.dataset, args.runs = dataset, len(SEEDS)
            setup_args()
            args.device = "cpu"
            scores = {"M3": [], "M4": []}
            for seed in SEEDS:
                # Cora 的随机 PCA 随种子重算，其余数据集的滤波结果与种子无关。
                if seed == 0 or args.n_input != -1:
                    setup_seed(seed)
                    views, y, k = prepare_views()
                for variant, filtered in views.items():
                    values = evaluate(filtered, y, k, seed)
                    scores[variant].append(values)
                    runs.writerow([dataset, variant, seed, *values])
                    raw.flush()
                    print(dataset, variant, seed, *(f"{x:.2f}" for x in values), flush=True)
            for variant, records in scores.items():
                arr = np.asarray(records)
                assert arr.shape == (5, 4) and np.isfinite(arr).all()
                stats = np.column_stack((arr.mean(axis=0), arr.std(axis=0, ddof=0)))
                summary.writerow([dataset, variant, *stats.ravel()])
            out.flush()


if __name__ == "__main__":
    with threadpool_limits(limits=6):
        main()
