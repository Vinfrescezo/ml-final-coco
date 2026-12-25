"""Run the M1 and M2 ablations with functions from the CoCo release."""

import argparse
import csv
import os
import sys
from functools import partial
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits


DATASETS = ("cora", "amap", "eat", "uat")
VARIANTS = ("M1", "M2")
METRICS = ("ACC", "NMI", "ARI", "Macro-F1")


def run_dataset(dataset, runs, options, setup_args, utils):
    options.dataset = dataset
    options.runs = runs
    args = setup_args()
    args.device = "cpu"

    rows = []
    graphs = None
    shared_features = None
    for seed in range(runs):
        utils.setup_seed(seed)
        if seed == 0 or args.n_input != -1:
            features, labels, adjacency, _, clusters = utils.load_graph_data(dataset)
        # Start the two variants from the same state after any PCA randomness.
        rng_state = np.random.get_state()

        if graphs is None:
            print(f"{dataset}: preparing local graph and PPR diffusion", flush=True)
            diffusion = utils.diffusion_adj(
                adjacency, mode="ppr", transport_rate=args.alpha_value
            )
            graphs = {
                "M1": torch.tensor(adjacency).float(),
                "M2": torch.tensor(diffusion).float(),
            }
            del diffusion

        if shared_features is None:
            filtered = {
                variant: utils.laplacian_filtering(graph, features, args.t)
                for variant, graph in graphs.items()
            }
            if args.n_input == -1:
                shared_features = filtered
        else:
            filtered = shared_features

        for variant in VARIANTS:
            utils.setup_seed(seed)
            np.random.set_state(rng_state)
            with torch.inference_mode():
                *scores, predictions, centers = utils.phi(
                    filtered[variant], labels, clusters
                )
            if (
                not np.isfinite(scores).all()
                or not torch.isfinite(centers).all()
                or np.unique(predictions).size != clusters
            ):
                raise RuntimeError(f"Invalid clustering: {dataset} {variant} seed={seed}")
            rows.append((dataset, variant, seed, *scores))
            values = " ".join(f"{name}={score:.2f}" for name, score in zip(METRICS, scores))
            print(f"{dataset} {variant} seed={seed} {values}", flush=True)

    return rows


def write_results(output, rows):
    output.mkdir(parents=True, exist_ok=True)
    with (output / "per_seed.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("dataset", "variant", "seed", "acc", "nmi", "ari", "f1"))
        writer.writerows(rows)

    groups = {}
    for dataset, variant, _, *scores in rows:
        groups.setdefault((dataset, variant), []).append(scores)

    with (output / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        columns = [f"{metric}_{stat}" for metric in METRICS for stat in ("mean", "std")]
        writer.writerow(("dataset", "variant", "n_seeds", *columns))
        for (dataset, variant), scores in groups.items():
            matrix = np.asarray(scores)
            statistics = zip(matrix.mean(axis=0), matrix.std(axis=0, ddof=0))
            values = [f"{value:.2f}" for pair in statistics for value in pair]
            writer.writerow((dataset, variant, len(scores), *values))


def main():
    experiment = Path(__file__).resolve().parents[1]
    shared_coco = experiment.parent / "CoCo-main"
    default_coco = shared_coco if shared_coco.is_dir() else experiment / "CoCo"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coco-dir", type=Path, default=default_coco, help="CoCo source directory")
    parser.add_argument(
        "--data-root", type=Path, help="Directory containing the CoCo dataset/ directory"
    )
    parser.add_argument("--output-dir", type=Path, default=experiment / "results")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--runs", type=int, default=10, help="Run seeds 0 through N-1")
    cli = parser.parse_args()
    if cli.runs < 1:
        parser.error("--runs must be positive")
    if len(set(cli.datasets)) != len(cli.datasets):
        parser.error("--datasets must not contain duplicates")

    coco = cli.coco_dir.resolve()
    data_root = cli.data_root
    if data_root is None:
        data_root = coco if (coco / "dataset").is_dir() else shared_coco
    data_root = data_root.resolve()
    output = cli.output_dir.resolve()
    for name in ("opt.py", "setup.py", "utils.py", "kmeans_gpu.py"):
        if not (coco / name).is_file():
            parser.error(f"Missing CoCo source file: {coco / name}")
    for dataset in cli.datasets:
        for kind in ("adj", "feat", "label"):
            data = data_root / "dataset" / dataset / f"{dataset}_{kind}.npy"
            if not data.is_file():
                parser.error(f"Missing dataset file: {data}")

    # CoCo parses argv on import and reads data relative to its working directory.
    sys.argv = [sys.argv[0]]
    sys.path.insert(0, str(coco))
    os.chdir(data_root)
    import kmeans_gpu
    import utils
    from opt import args as options
    from setup import setup_args

    # phi passes "cuda", and the Euclidean distance helper defaults to "cuda".
    # Route these two calls to CPU while retaining CoCo's clustering functions.
    cpu = torch.device("cpu")
    kmeans_gpu.pairwise_distance = partial(kmeans_gpu.pairwise_distance, device=cpu)

    def kmeans_on_cpu(X, num_clusters, distance="euclidean", device=None):
        return kmeans_gpu.kmeans(
            X=X, num_clusters=num_clusters, distance=distance, device=cpu
        )

    utils.kmeans = kmeans_on_cpu
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    print(f"CoCo source: {coco}", flush=True)
    print(f"Dataset directory: {data_root / 'dataset'}", flush=True)
    rows = []
    with threadpool_limits(limits=4):
        for dataset in cli.datasets:
            rows.extend(run_dataset(dataset, cli.runs, options, setup_args, utils))
    write_results(output, rows)
    print(f"Saved {len(rows)} runs to {output}", flush=True)


if __name__ == "__main__":
    main()
