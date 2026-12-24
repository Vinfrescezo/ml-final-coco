"""Run CoCo's single-view ablations on CPU using the bundled datasets."""

import argparse
import csv
from contextlib import nullcontext
from io import BytesIO
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from scipy.linalg import solve
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, f1_score, normalized_mutual_info_score
from sklearn.metrics.cluster import contingency_matrix
from threadpoolctl import threadpool_limits


FILTER_STEPS = {"cora": 2, "amap": 3, "eat": 3, "uat": 3}
PPR_ALPHA = 0.2


def load_graph(source, dataset):
    arrays = []
    for suffix in ("feat", "label", "adj"):
        filename = f"{dataset}_{suffix}.npy"
        if isinstance(source, ZipFile):
            file = BytesIO(source.read(f"CoCo-main/dataset/{dataset}/{filename}"))
        else:
            file = source / dataset / filename
        arrays.append(np.load(file, allow_pickle=False))
    return arrays


def normalize(adjacency):
    """Apply symmetric degree normalization in place."""
    inverse_sqrt_degree = 1 / np.sqrt(adjacency.sum(axis=0))
    adjacency *= inverse_sqrt_degree[:, None]
    adjacency *= inverse_sqrt_degree[None, :]
    return adjacency


def build_filters(adjacency):
    diagonal = np.diag_indices_from(adjacency)
    local = adjacency.astype(np.float32)
    local[diagonal] = 1
    normalize(local)

    # S = alpha * (I - (1 - alpha) * D^(-1/2) (A + I) D^(-1/2))^(-1).
    system = adjacency.astype(np.float32, order="F")
    system[diagonal] += 1
    normalize(system)
    system *= -(1 - PPR_ALPHA)
    system[diagonal] += 1
    identity = np.zeros_like(system)
    identity[diagonal] = PPR_ALPHA
    global_view = solve(system, identity, assume_a="pos", overwrite_a=True, overwrite_b=True)
    del system, identity

    # CoCo's Laplacian filter replaces the input diagonal with unit self-loops.
    global_view = np.require(global_view, requirements=["W"])
    global_view[diagonal] = 1
    return {"M1": local, "M2": normalize(global_view)}


def cluster_scores(labels, prediction):
    counts = contingency_matrix(labels, prediction)
    true_indices, cluster_indices = linear_sum_assignment(counts, maximize=True)
    class_ids = np.unique(labels)
    predicted_ids = np.unique(prediction, return_inverse=True)[1]
    mapping = np.empty(counts.shape[1], dtype=class_ids.dtype)
    mapping[cluster_indices] = class_ids[true_indices]
    aligned = mapping[predicted_ids]
    return {
        "acc": 100 * np.mean(aligned == labels),
        "nmi": 100 * normalized_mutual_info_score(labels, prediction, average_method="arithmetic"),
        "ari": 100 * adjusted_rand_score(labels, prediction),
        "f1": 100 * f1_score(labels, aligned, average="macro", zero_division=0),
    }


def run_dataset(source, dataset, seeds):
    started = perf_counter()
    features, labels, adjacency = load_graph(source, dataset)
    filters = build_filters(adjacency)
    cluster_count = np.unique(labels).size
    print(f"{dataset.upper()}: X={features.shape}, K={cluster_count}, setup={perf_counter() - started:.2f}s", flush=True)

    rows = []
    for seed in seeds:
        # In the official configuration, only Cora reduces features to 500 columns.
        inputs = PCA(n_components=500, random_state=seed).fit_transform(features) if dataset == "cora" else features
        inputs = inputs.astype(np.float32, copy=False)
        for variant, graph_filter in filters.items():
            filtered = inputs
            for _ in range(FILTER_STEPS[dataset]):
                filtered = graph_filter @ filtered
            clusterer = KMeans(n_clusters=cluster_count, init="random", n_init=20, random_state=seed)
            scores = cluster_scores(labels, clusterer.fit_predict(filtered))
            rows.append({"dataset": dataset, "variant": variant, "seed": seed, **scores})
            metrics = "  ".join(f"{name.upper()}={value:.2f}" for name, value in scores.items())
            print(f"  {variant} seed={seed}  {metrics}", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source_args = parser.add_mutually_exclusive_group()
    source_args.add_argument("--archive", type=Path)
    source_args.add_argument("--data-dir", type=Path)
    parser.add_argument("--datasets", nargs="+", choices=FILTER_STEPS, default=["cora"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    project_dir = Path(__file__).resolve().parents[1]
    default_archive = project_dir / "CoCo-main.zip"
    archive_path = args.archive
    if archive_path is None and args.data_dir is None and default_archive.is_file():
        archive_path = default_archive
    data_dir = args.data_dir or project_dir / "CoCo-main" / "dataset"
    source = ZipFile(archive_path) if archive_path else nullcontext(data_dir)

    started = perf_counter()
    rows = []
    with source as data, threadpool_limits(limits=4):
        for dataset in args.datasets:
            rows.extend(run_dataset(data, dataset, args.seeds))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["dataset", "variant", "seed", "acc", "nmi", "ari", "f1"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows)} runs to {args.output} in {perf_counter() - started:.2f}s", flush=True)


if __name__ == "__main__":
    main()
