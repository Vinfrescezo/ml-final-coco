"""Compare a complete 10-seed PCA rerun with the existing baseline and Figure 2."""

import argparse
import csv
from decimal import Decimal
from pathlib import Path
from statistics import mean, pstdev

from run_pca_comparison import EXPERIMENT, PCA_COMPONENTS


METRICS = ("ACC", "NMI", "ARI", "Macro-F1")
SCORE_COLUMNS = ("acc", "nmi", "ari", "f1")


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def load_experiment(directory, groups):
    rows = read_csv(directory / "per_seed.csv")
    rows = [row for row in rows if row["dataset"] in PCA_COMPONENTS]
    expected = {(dataset, variant, seed) for dataset, variant in groups for seed in range(10)}
    actual = {(row["dataset"], row["variant"], int(row["seed"])) for row in rows}
    if actual != expected or len(rows) != len(expected):
        raise ValueError(f"Expected seeds 0 through 9 for every group in {directory}")

    summary = [row for row in read_csv(directory / "summary.csv")
               if row["dataset"] in PCA_COMPONENTS]
    keyed = {(row["dataset"], row["variant"]): row for row in summary}
    if set(keyed) != set(groups) or len(summary) != len(groups):
        raise ValueError(f"Unexpected summary groups in {directory}")

    for (dataset, variant), summary_row in keyed.items():
        if summary_row["n_seeds"] != "10":
            raise ValueError(f"Expected ten seeds for {dataset} {variant}")
        for metric, column in zip(METRICS, SCORE_COLUMNS):
            values = [float(row[column]) for row in rows
                      if (row["dataset"], row["variant"]) == (dataset, variant)]
            if (f"{mean(values):.2f}" != summary_row[f"{metric}_mean"] or
                f"{pstdev(values):.2f}" != summary_row[f"{metric}_std"]):
                raise ValueError(f"Summary mismatch for {dataset} {variant} {metric}")
    return keyed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path,
                        default=EXPERIMENT.parent / "m1-m2-pca-rerun")
    args = parser.parse_args()

    figure = {(r["dataset"], r["variant"], r["metric"]): r["figure2_estimate"]
              for r in read_csv(EXPERIMENT / "supplementary" / "ten_seed_comparison.csv")}
    groups = [(dataset, variant) for dataset in PCA_COMPONENTS for variant in ("M1", "M2")]
    before = load_experiment(EXPERIMENT / "results", groups)
    after = load_experiment(args.output_dir, groups)
    comparisons = []
    for dataset, variant in groups:
        a, b = before[dataset, variant], after[dataset, variant]
        for metric in METRICS:
            estimate = figure[dataset, variant, metric]
            paper = Decimal(estimate)
            a_mean = a[f"{metric}_mean"]
            b_mean = b[f"{metric}_mean"]
            gap_before = abs(Decimal(a_mean) - paper)
            gap_after = abs(Decimal(b_mean) - paper)
            comparisons.append({
                "dataset": dataset,
                "variant": variant,
                "pca_components": PCA_COMPONENTS[dataset],
                "n_seeds": 10,
                "metric": metric,
                "mean_without_pca": a_mean,
                "std_without_pca": a[f"{metric}_std"],
                "mean_with_pca": b_mean,
                "std_with_pca": b[f"{metric}_std"],
                "figure2_estimate": estimate,
                "absolute_gap_without_pca": gap_before,
                "absolute_gap_with_pca": gap_after,
                "gap_reduction": gap_before - gap_after,
            })
    path = args.output_dir / "comparison.csv"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(comparisons[0]))
        writer.writeheader()
        writer.writerows(comparisons)
    print(f"Saved {len(comparisons)} comparisons to {path}")


if __name__ == "__main__":
    main()
