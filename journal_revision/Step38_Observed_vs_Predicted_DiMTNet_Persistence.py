"""
Step 38: Observed versus predicted values, DiMT-Net and persistence.

Plots the 2022-2024 evaluation forecasts of DiMT-Net and the persistence
benchmark (next year's value = this year's value) for the three outcomes,
on matched axes, so that the fit of the neural model can be read against
the simplest forecast from political history.

Input : Step23_All_Ten_Model_Predictions.csv
Output: FigureS02_Observed_vs_Predicted_DiMTNet_Persistence.pdf / .png
        Step38_Observed_vs_Predicted_Metrics.csv
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TARGETS = [("polar_political", "Political polarisation"),
           ("polar_society", "Societal polarisation"),
           ("party_hate_speech", "Party hate speech")]
MODELS = [("DiMT-Net", "DiMT-Net", "#1f5fa8"),
          ("Persistence", "Persistence", "#6b6b6b")]


def metrics(a, p):
    e = p - a
    rmse = float(np.sqrt(np.mean(e ** 2)))
    mae = float(np.mean(np.abs(e)))
    r2 = float(1 - np.sum(e ** 2) / np.sum((a - a.mean()) ** 2))
    return rmse, mae, r2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="Step23_All_Ten_Model_Predictions.csv")
    ap.add_argument("--outdir", default=".")
    args = ap.parse_args()
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)

    d = pd.read_csv(args.input)
    d = d[d.Model.isin([m for m, _, _ in MODELS])]
    for m, _, _ in MODELS:
        if len(d[d.Model == m]) != 1608:
            raise ValueError(f"{m}: expected 1,608 records")

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 7.0))
    rows = []
    for j, (t, tlab) in enumerate(TARGETS):
        sub = d[d.Target == t]
        lo = min(sub.Actual.min(), sub.Predicted.min())
        hi = max(sub.Actual.max(), sub.Predicted.max())
        pad = 0.05 * (hi - lo)
        lim = (lo - pad, hi + pad)
        for i, (m, mlab, col) in enumerate(MODELS):
            x = sub[sub.Model == m]
            a, p = x.Actual.to_numpy(), x.Predicted.to_numpy()
            rmse, mae, r2 = metrics(a, p)
            rows.append({"Model": mlab, "Outcome": tlab, "N": len(x),
                         "Countries": x.iso3.nunique(), "RMSE": round(rmse, 3),
                         "MAE": round(mae, 3), "R2": round(r2, 3)})
            ax = axes[i, j]
            ax.plot(lim, lim, ls="--", lw=0.9, color="black", zorder=1)
            ax.scatter(a, p, s=11, alpha=0.45, color=col, lw=0, zorder=2)
            ax.set_xlim(lim)
            ax.set_ylim(lim)
            ax.set_aspect("equal")
            ax.grid(color="0.92", lw=0.6)
            ax.text(0.04, 0.96,
                    f"RMSE = {rmse:.3f}\nMAE = {mae:.3f}\n$R^2$ = {r2:.3f}",
                    transform=ax.transAxes, va="top", ha="left", fontsize=8,
                    bbox=dict(boxstyle="round,pad=0.3", fc="white",
                              ec="0.75", lw=0.6))
            if i == 0:
                ax.set_title(tlab, fontsize=10)
            if j == 0:
                ax.set_ylabel(f"{mlab}\nPredicted value", fontsize=9)
            if i == 1:
                ax.set_xlabel("Observed value", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "FigureS02_Observed_vs_Predicted_DiMTNet_Persistence.pdf")
    fig.savefig(out / "FigureS02_Observed_vs_Predicted_DiMTNet_Persistence.png",
                dpi=300)
    pd.DataFrame(rows).to_csv(out / "Step38_Observed_vs_Predicted_Metrics.csv",
                              index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
