"""Test PCA on AMAP, EAT, and UAT with the published CoCo pipeline."""

import importlib.util
from pathlib import Path
import sys

import numpy as np


PCA_COMPONENTS = {"amap": 500, "eat": 100, "uat": 100}
EXPERIMENT = Path(__file__).resolve().parents[2]
SCRIPT = EXPERIMENT / "scripts" / "run_m1_m2.py"


def main():
    spec = importlib.util.spec_from_file_location("m1_m2", SCRIPT)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    run_dataset = runner.run_dataset

    def run_with_pca(dataset, runs, options, setup_args, utils):
        if dataset not in PCA_COMPONENTS:
            raise ValueError(f"Expected one of {', '.join(PCA_COMPONENTS)}")
        dimensions = PCA_COMPONENTS[dataset]
        print(f"{dataset}: PCA components={dimensions}", flush=True)
        load_graph_data = utils.load_graph_data
        filter_features = utils.laplacian_filtering
        normalize_graph = utils.normalize_adj
        normalized_graphs = {}

        def configure():
            args = setup_args()
            args.n_input = dimensions
            return args

        def load_with_pca(name):
            # PCA can consume NumPy randomness. Keep center sampling paired
            # with the no-PCA trial by restoring the state after loading.
            state = np.random.get_state()
            try:
                return load_graph_data(name)
            finally:
                np.random.set_state(state)

        def filter_with_cache(graph, features, rounds):
            # The graph is shared by all seeds and the upstream normalization
            # has no feature dependency. Cache it separately for M1 and M2.
            graph_id = id(graph)

            def cached_normalization(adjacency, self_loop=True, symmetry=False):
                if graph_id not in normalized_graphs:
                    normalized_graphs[graph_id] = normalize_graph(
                        adjacency, self_loop=self_loop, symmetry=symmetry
                    )
                return normalized_graphs[graph_id]

            utils.normalize_adj = cached_normalization
            try:
                return filter_features(graph, features, rounds)
            finally:
                utils.normalize_adj = normalize_graph

        utils.load_graph_data = load_with_pca
        utils.laplacian_filtering = filter_with_cache
        try:
            return run_dataset(dataset, runs, options, configure, utils)
        finally:
            utils.load_graph_data = load_graph_data
            utils.laplacian_filtering = filter_features

    runner.run_dataset = run_with_pca
    runner.DATASETS = tuple(PCA_COMPONENTS)
    has_output = any(
        arg == "--output-dir" or arg.startswith("--output-dir=")
        for arg in sys.argv[1:]
    )
    if not has_output:
        sys.argv.extend(["--output-dir", str(EXPERIMENT.parent / "m1-m2-pca-rerun")])
    runner.main()


if __name__ == "__main__":
    main()
