import csv
import re
from pathlib import Path
from statistics import fmean, pstdev

results_dir = Path(__file__).resolve().parents[1] / "results"
metrics = ("ACC", "NMI", "ARI", "Macro-F1")
rows = []
per_seed_rows = []

for dataset in ("Cora", "EAT", "UAT", "AMAP"):
    path = results_dir / f"{dataset.lower()}_seeds_0-4.txt"
    raw = path.read_bytes()
    encoding = "utf-16" if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
    log = raw.decode(encoding)

    pattern = rf"^{dataset} (M[12]) \u00b7 seed ([0-4])[ \t]*\r?\n"
    for metric in metrics:
        pattern += rf"{metric}[ \t]+(-?\d+\.\d+)[ \t]*\r?\n?"
    matches = re.findall(pattern, log, flags=re.MULTILINE)
    scores = {(variant, int(seed)): tuple(map(float, values))
              for variant, seed, *values in matches}

    expected = {(variant, seed) for variant in ("M1", "M2") for seed in range(5)}
    if len(matches) != 10 or set(scores) != expected:
        raise ValueError(f"{path.name}: expected both variants for seeds 0-4")
    for seed in range(5):
        for variant in ("M1", "M2"):
            values = [f"{value:.2f}" for value in scores[variant, seed]]
            per_seed_rows.append([dataset.lower(), variant, seed, *values])

    for variant in ("M1", "M2"):
        row = {"dataset": dataset, "variant": variant, "n_seeds": 5}
        for column, metric in enumerate(metrics):
            values = [scores[variant, seed][column] for seed in range(5)]
            row[f"{metric}_mean"] = f"{fmean(values):.2f}"
            row[f"{metric}_std"] = f"{pstdev(values):.2f}"
        rows.append(row)

output = results_dir / "summary.csv"
with output.open("w", encoding="utf-8-sig", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

print(f"Saved {len(rows)} rows to {output}")

per_seed_output = results_dir / "per_seed.csv"
with per_seed_output.open("w", encoding="utf-8", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["dataset", "variant", "seed", "acc", "nmi", "ari", "f1"])
    writer.writerows(per_seed_rows)

print(f"Saved {len(per_seed_rows)} rows to {per_seed_output}")
