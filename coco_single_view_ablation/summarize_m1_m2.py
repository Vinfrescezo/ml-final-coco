"""Summarize the 40 CoCo M1 and M2 single-view ablation runs."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np


DATASETS = ("cora", "amap", "eat", "uat")
VARIANTS = ("M1", "M2")
SEEDS = (0, 1, 2, 3, 4)
METRICS = ("acc", "nmi", "ari", "f1")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, help="CSV with one row per dataset, variant, and seed")
    parser.add_argument("summary", type=Path, help="Output CSV with one row per dataset and variant")
    args = parser.parse_args()

    runs = defaultdict(dict)
    with args.runs.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            group = (row["dataset"], row["variant"])
            seed = int(row["seed"])
            if seed in runs[group]:
                parser.error(f"Duplicate run for {group}, seed {seed}.")
            runs[group][seed] = [float(row[metric]) for metric in METRICS]

    expected_groups = [(dataset, variant) for dataset in DATASETS for variant in VARIANTS]
    if set(runs) != set(expected_groups):
        parser.error("Expected M1 and M2 for each of Cora, AMAP, EAT, and UAT.")

    summary = []
    for dataset, variant in expected_groups:
        group = runs[dataset, variant]
        if set(group) != set(SEEDS):
            parser.error(f"{dataset} {variant} needs seeds 0–4. Found {sorted(group)}.")

        # Each row is a seed. Each column is one metric.
        values = np.array([group[seed] for seed in SEEDS])
        if not np.isfinite(values).all():
            parser.error(f"{dataset} {variant} contains a non-finite score.")
        means = values.mean(axis=0)
        stds = values.std(axis=0, ddof=0)
        row = {"dataset": dataset, "variant": variant, "n_seeds": len(group)}
        for metric, mean, std in zip(METRICS, means, stds):
            row[f"{metric}_mean"] = mean
            row[f"{metric}_std"] = std
        summary.append(row)
        display = "  ".join(f"{metric.upper()}={mean:.2f} ± {std:.2f}" for metric, mean, std in zip(METRICS, means, stds))
        print(f"{dataset.upper():4} {variant}  {display}")

    args.summary.parent.mkdir(parents=True, exist_ok=True)
    with args.summary.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)


if __name__ == "__main__":
    main()
