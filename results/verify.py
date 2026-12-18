"""Check the December outputs using only the Python standard library."""
import csv
import hashlib
from pathlib import Path, PureWindowsPath
from statistics import mean
from math import isclose

ROOT = Path(__file__).resolve().parent
ANALYSIS = ROOT.parent / "analysis"


def rows(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def main():
    for name, count, folder, key in [
        ("Source_Code_Manifest.csv", 61, ANALYSIS, "Script"),
        ("Verified_Data_Manifest.csv", 9, ROOT, "Filename"),
        ("Step35B_Figure_Manifest.csv", 15, ROOT, "Filename"),
    ]:
        entries = rows(name)
        require(len(set(r[key] for r in entries)) == count, name)
        for entry in entries:
            path = folder / PureWindowsPath(entry[key]).name
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            require(digest == entry["SHA256"], f"Checksum mismatch: {path}")
        print(f"Verified {count} files from {name}")

    scores = rows("Step33B_Final_21_Model_Ranking.csv")
    require(len(scores) == 21, "Expected 21 models")
    for metric, expected in [("Mean_RMSE", "M1_History"), ("Mean_MAE", "Persistence")]:
        best = min(scores, key=lambda r: float(r[metric]))
        require(best["Model"] == expected, metric)
        print(metric, expected, best[metric])
    folds = rows("Step32D4_All_Fold_Metrics.csv")
    require(len(folds) == 84, "Expected four blocks")
    for metric in ("Mean_RMSE", "Mean_MAE"):
        means = {}
        for row in scores:
            model = row["Model"]
            records = [r for r in folds if r["Model"] == model]
            require(len(records) == 4 and len({r["Fold"] for r in records}) == 4, model)
            means[model] = mean(float(r[metric]) for r in records)
        winner = min(means, key=means.get)
        print("Validation", metric, winner, means[winner])

    joint = rows("Step17_A2_Nine_Joint_Models.csv")
    require(len(joint) == 9, "Expected nine joint models")
    for r in joint:
        change = 100 * (1 - float(r["Adjusted_beta"]) / float(r["Baseline_beta"]))
        require(isclose(change, float(r["Attenuation_pct"]), abs_tol=1e-6), "Attenuation")
    print("Verified nine coefficient reductions")


if __name__ == "__main__":
    main()
