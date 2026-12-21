"""
Step 37: Forecast errors by the size of the actual change, 2022-2024.

Exploratory (post hoc) analysis of the final matched evaluation
predictions (Step33B_All_Predictions.csv). No model is refitted.

For each country-year and outcome, the actual change is the recorded value
minus the previous year's value (the persistence forecast). Records are
grouped as: no change (|change| < 0.0005, half the 0.001 precision of the
V-Dem estimates, so float storage cannot misclassify a 0.001 step), small or moderate change, and large change (the top share of
non-zero absolute changes, pooled across outcomes; 10% in the main figure,
5% and 20% as sensitivity checks).

Metrics are computed for each seed and averaged across seeds, as in the
main evaluation. Intervals resample the 179 countries with replacement
(5,000 draws), keeping years, outcomes and predictions paired.

Outputs (in the output folder):
  Step37_Change_Size_Forecast_Errors.pdf / .png   figure
  Step37_Error_By_Change_Size.csv                 RMSE/MAE by group
  Step37_Direction_Large_Changes.csv              direction accuracy
  Step37_Threshold_Sensitivity.csv                5/10/20% thresholds
  Step37_Direction_Contrasts.csv                  paired contrasts
Usage:
  python Step37_Change_Size_Forecast_Errors.py [predictions.csv] [out_dir]
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DEFAULT_IN = Path(r"E:\Haque-Dissertation\DiMT-Net_Journal_Revision"
                  r"\06_ML_Benchmarks\Step33_Final_Matched_Evaluation"
                  r"\Step33B_Final_Results\Step33B_All_Predictions.csv")
DEFAULT_OUT = Path(r"E:\Haque-Dissertation\DiMT-Net_Journal_Revision"
                   r"\09_Statistical_Validation\Step37_Change_Size")

IN = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_IN
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_OUT
OUT.mkdir(parents=True, exist_ok=True)

N_BOOT = 5000
SEED = 42
NO_CHANGE_TOL = 5e-4  # half the 0.001 precision of the V-Dem estimates; robust to float storage
MAIN_SHARE = 0.10
SENS_SHARES = [0.05, 0.10, 0.20]

MODELS = [
    ("Persistence", "Persistence"),
    ("AR(1)", "AR(1)"),
    ("M1_History", "M1, history"),
    ("M2_History_Controls", "M2, history and controls"),
    ("M3_All_NoAux", "M3, all inputs"),
    ("M4_All_Aux", "M4, all inputs + auxiliary task"),
    ("M5_History_Controls_Aux", "M5, history + controls + auxiliary task"),
]
LABEL = dict(MODELS)
DIRECTION_MODELS = [m for m, _ in MODELS if m != "Persistence"]
CONTRASTS = [
    ("M1_History", "M2_History_Controls", "Adding controls (M1 vs M2)"),
    ("M2_History_Controls", "M3_All_NoAux", "Adding digital histories (M2 vs M3)"),
    ("M3_All_NoAux", "M4_All_Aux", "Adding auxiliary task with digital inputs (M3 vs M4)"),
    ("M2_History_Controls", "M5_History_Controls_Aux", "Adding auxiliary task without digital inputs (M2 vs M5)"),
    ("M1_History", "M4_All_Aux", "History only vs full model (M1 vs M4)"),
]

NAVY = "#1f3a5f"
TEAL = "#1b8a7a"
GREY = "#8a8f98"
COLOR = {m: NAVY for m, _ in MODELS}
COLOR["M1_History"] = TEAL
COLOR["Persistence"] = GREY
COLOR["AR(1)"] = GREY

# ------------------------------------------------------------------
# Data
# ------------------------------------------------------------------
d = pd.read_csv(IN)
need = {"Model", "Seed", "Target", "iso3", "Year", "Actual", "Predicted"}
missing = need - set(d.columns)
if missing:
    raise ValueError(f"Missing columns: {missing}")

key = ["Target", "iso3", "Year"]
prev = (d[d["Model"] == "Persistence"][key + ["Actual", "Predicted"]]
        .rename(columns={"Predicted": "Prev"}))
if prev.duplicated(key).any():
    raise ValueError("Duplicate persistence records.")
prev["Change"] = prev["Actual"] - prev["Prev"]

d = d[d["Model"].isin(LABEL)].merge(prev[key + ["Prev", "Change"]], on=key,
                                    how="left", validate="many_to_one")
if d["Prev"].isna().any():
    raise ValueError("Records without a persistence forecast.")
d["Error"] = d["Actual"] - d["Predicted"]
d["Moved"] = d["Predicted"] - d["Prev"]
d["Seed"] = d["Seed"].astype(int)

n_records = len(prev)
abs_change = prev["Change"].abs()
nonzero = abs_change[abs_change >= NO_CHANGE_TOL]

countries = np.sort(d["iso3"].unique())
c_index = {c: i for i, c in enumerate(countries)}
d["c"] = d["iso3"].map(c_index)
n_c = len(countries)

rng = np.random.default_rng(SEED)
# Country weights for each bootstrap draw: counts of each country drawn.
W = np.stack([np.bincount(rng.integers(0, n_c, n_c), minlength=n_c)
              for _ in range(N_BOOT)]).astype(float)


def group_labels(cut):
    a = d["Change"].abs()
    return np.where(a < NO_CHANGE_TOL, "No change",
                    np.where(a >= cut, "Large change", "Small or moderate change"))


def per_country(frame, value):
    """Sum of `value` and record counts by seed x country."""
    seeds = np.sort(frame["Seed"].unique())
    S = np.zeros((len(seeds), n_c))
    N = np.zeros((len(seeds), n_c))
    for k, s in enumerate(seeds):
        f = frame[frame["Seed"] == s]
        S[k] = np.bincount(f["c"], weights=f[value], minlength=n_c)
        N[k] = np.bincount(f["c"], minlength=n_c)
    return S, N


def rmse_mae(frame):
    """Seed-averaged RMSE and MAE with bootstrap draws."""
    f = frame.assign(SE=frame["Error"] ** 2, AE=frame["Error"].abs())
    S2, N = per_country(f, "SE")
    S1, _ = per_country(f, "AE")
    rmse = np.mean(np.sqrt(S2.sum(1) / N.sum(1)))
    mae = np.mean(S1.sum(1) / N.sum(1))
    b_rmse = np.mean(np.sqrt((W @ S2.T) / (W @ N.T)), axis=1)
    b_mae = np.mean((W @ S1.T) / (W @ N.T), axis=1)
    return rmse, mae, b_rmse, b_mae, int(N[0].sum())


def direction(frame):
    """Seed-averaged share of changes predicted in the correct direction."""
    f = frame.assign(OK=(np.sign(frame["Moved"]) == np.sign(frame["Change"]))
                     .astype(float))
    S, N = per_country(f, "OK")
    est = np.mean(S.sum(1) / N.sum(1))
    boot = np.mean((W @ S.T) / (W @ N.T), axis=1)
    return est, boot


def ci(b):
    return np.percentile(b, [2.5, 97.5])


# ------------------------------------------------------------------
# Main threshold: errors by group and direction for large changes
# ------------------------------------------------------------------
cut_main = float(nonzero.quantile(1 - MAIN_SHARE))
d["Group"] = group_labels(cut_main)
GROUPS = ["No change", "Small or moderate change", "Large change"]

rows = []
for g in GROUPS:
    for m, lab in MODELS:
        f = d[(d["Group"] == g) & (d["Model"] == m)]
        r, a, br, ba, n = rmse_mae(f)
        lo, hi = ci(br)
        alo, ahi = ci(ba)
        rows.append({"Group": g, "Model": lab, "Records": n,
                     "RMSE": r, "RMSE_CI_lower": lo, "RMSE_CI_upper": hi,
                     "MAE": a, "MAE_CI_lower": alo, "MAE_CI_upper": ahi,
                     "Mean_predicted_move": f["Moved"].abs().mean()})
err = pd.DataFrame(rows)
err.to_csv(OUT / "Step37_Error_By_Change_Size.csv", index=False)

large = d[d["Group"] == "Large change"]
dir_rows, dir_boot = [], {}
for m in DIRECTION_MODELS:
    est, b = direction(large[large["Model"] == m])
    dir_boot[m] = b
    lo, hi = ci(b)
    dir_rows.append({"Model": LABEL[m], "Correct_direction": est,
                     "CI_lower": lo, "CI_upper": hi})
dirs = pd.DataFrame(dir_rows)
dirs.to_csv(OUT / "Step37_Direction_Large_Changes.csv", index=False)

con_rows = []
for a, b, lab in CONTRASTS:
    diff = (dirs.set_index("Model").loc[LABEL[a], "Correct_direction"]
            - dirs.set_index("Model").loc[LABEL[b], "Correct_direction"])
    lo, hi = ci(dir_boot[a] - dir_boot[b])
    con_rows.append({"Contrast": lab, "Difference": diff,
                     "CI_lower": lo, "CI_upper": hi})
cons = pd.DataFrame(con_rows)
cons.to_csv(OUT / "Step37_Direction_Contrasts.csv", index=False)

# Share of persistence squared error from large changes
pers = d[d["Model"] == "Persistence"]
sse_share = ((pers.loc[pers["Group"] == "Large change", "Error"] ** 2).sum()
             / (pers["Error"] ** 2).sum())

# ------------------------------------------------------------------
# Threshold sensitivity
# ------------------------------------------------------------------
sens = []
for share in SENS_SHARES:
    cut = float(nonzero.quantile(1 - share))
    grp = group_labels(cut)
    L = d[grp == "Large change"]
    psse = ((pers.loc[grp[d["Model"] == "Persistence"] == "Large change",
                      "Error"] ** 2).sum() / (pers["Error"] ** 2).sum())
    for m, lab in MODELS:
        f = L[L["Model"] == m]
        r, _, br, _, n = rmse_mae(f)
        row = {"Top_share": share, "Threshold": cut, "Model": lab,
               "Records": n, "RMSE": r,
               "Persistence_SSE_share_from_large": psse}
        if m != "Persistence":
            est, b = direction(f)
            row.update({"Correct_direction": est,
                        "Dir_CI_lower": ci(b)[0], "Dir_CI_upper": ci(b)[1]})
        sens.append(row)
    # digital-input contrast at this threshold
    e2, b2 = direction(L[L["Model"] == "M2_History_Controls"])
    e3, b3 = direction(L[L["Model"] == "M3_All_NoAux"])
    e1, b1 = direction(L[L["Model"] == "M1_History"])
    sens.append({"Top_share": share, "Threshold": cut,
                 "Model": "Contrast M2 minus M3 (direction)",
                 "Correct_direction": e2 - e3,
                 "Dir_CI_lower": ci(b2 - b3)[0], "Dir_CI_upper": ci(b2 - b3)[1]})
    sens.append({"Top_share": share, "Threshold": cut,
                 "Model": "Contrast M1 minus M2 (direction)",
                 "Correct_direction": e1 - e2,
                 "Dir_CI_lower": ci(b1 - b2)[0], "Dir_CI_upper": ci(b1 - b2)[1]})
sens = pd.DataFrame(sens)
sens.to_csv(OUT / "Step37_Threshold_Sensitivity.csv", index=False)

# ------------------------------------------------------------------
# Figure
# ------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5,
    "axes.edgecolor": "#444444", "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "pdf.fonttype": 42,
})
fig = plt.figure(figsize=(7.2, 5.6))
gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 0.95], hspace=0.62,
                      wspace=0.12, left=0.33, right=0.975, top=0.93,
                      bottom=0.085)
labels = [lab for _, lab in MODELS]
ypos = np.arange(len(labels))[::-1]

counts = err.groupby("Group")["Records"].first()
titles = {
    "No change": f"No change\n({counts['No change']:,} records, "
                 f"{counts['No change'] / n_records:.0%})",
    "Small or moderate change": f"Small or moderate change\n"
                                f"({counts['Small or moderate change']:,} records)",
    "Large change": f"Large change, top {MAIN_SHARE:.0%}\n"
                    f"(\u2265{d.loc[d['Group'] == 'Large change', 'Change'].abs().min():.3f} points; {counts['Large change']:,} records)",
}
for j, g in enumerate(GROUPS):
    ax = fig.add_subplot(gs[0, j])
    e = err[err["Group"] == g].set_index("Model").loc[labels]
    for k, lab in enumerate(labels):
        m = [mm for mm, ll in MODELS if ll == lab][0]
        y = ypos[k]
        ax.hlines(y, e.loc[lab, "RMSE_CI_lower"], e.loc[lab, "RMSE_CI_upper"],
                  color=COLOR[m], lw=1.1)
        ax.plot(e.loc[lab, "RMSE"], y, "o", ms=4.2, color=COLOR[m],
                mec="white", mew=0.4, zorder=3)
    ax.set_yticks(ypos)
    ax.set_yticklabels(labels if j == 0 else [])
    ax.tick_params(axis="y", length=0)
    ax.set_title(titles[g], fontsize=8, pad=5)
    ax.grid(axis="x", color="#e3e5e8", lw=0.6)
    ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    lo = e["RMSE_CI_lower"].min()
    hi = e["RMSE_CI_upper"].max()
    pad = (hi - lo) * 0.12 if hi > lo else 0.01
    ax.set_xlim(max(0, lo - pad) if g != "No change" else -0.003, hi + pad)
    ax.set_ylim(-0.6, len(labels) - 0.4)
    if j == 1:
        ax.set_xlabel("RMSE (95% country-bootstrap interval)")
    if j == 0:
        ax.text(-1.40, 1.13, "a", transform=ax.transAxes, fontsize=11,
                fontweight="bold", va="bottom")

ax = fig.add_subplot(gs[1, :])
dlabels = [LABEL[m] for m in DIRECTION_MODELS]
dy = np.arange(len(dlabels))[::-1]
dd = dirs.set_index("Model").loc[dlabels]
for k, lab in enumerate(dlabels):
    m = DIRECTION_MODELS[k]
    ax.hlines(dy[k], dd.loc[lab, "CI_lower"], dd.loc[lab, "CI_upper"],
              color=COLOR[m], lw=1.3)
    ax.plot(dd.loc[lab, "Correct_direction"], dy[k], "o", ms=5,
            color=COLOR[m], mec="white", mew=0.4, zorder=3)
    ax.text(dd.loc[lab, "CI_upper"] + 0.012, dy[k],
            f"{dd.loc[lab, 'Correct_direction']:.0%}", va="center",
            fontsize=7.5, color="#333333")
ax.axvline(0.5, color="#555555", ls="--", lw=0.8)
ax.text(0.505, dy[0] + 0.55, "chance", fontsize=7, color="#555555", va="bottom")
ax.set_yticks(dy)
ax.set_yticklabels(dlabels)
ax.tick_params(axis="y", length=0)
ax.set_xlim(0.30, 0.95)
ax.set_ylim(-0.6, len(dlabels) - 0.1)
ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
ax.set_xlabel("Large changes predicted in the correct direction "
              "(95% country-bootstrap interval)")
ax.grid(axis="x", color="#e3e5e8", lw=0.6)
ax.set_axisbelow(True)
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
ax.text(-0.47, 1.06, "b", transform=ax.transAxes, fontsize=11,
        fontweight="bold", va="bottom")

fig.savefig(OUT / "Step37_Change_Size_Forecast_Errors.pdf")
fig.savefig(OUT / "Step37_Change_Size_Forecast_Errors.png", dpi=200)

# ------------------------------------------------------------------
# Console summary
# ------------------------------------------------------------------
pd.set_option("display.width", 200)
print(f"Records: {n_records}; countries: {n_c}")
print("Unchanged share by outcome:")
print(prev.assign(u=abs_change < NO_CHANGE_TOL).groupby("Target")["u"].mean().round(3))
print(f"Large-change threshold (top {MAIN_SHARE:.0%}): quantile {cut_main:.4f}; smallest included change {d.loc[d['Group'] == 'Large change', 'Change'].abs().min():.4f}")
print(f"Persistence squared error from large changes: {sse_share:.3f}")
print(err[["Group", "Model", "Records", "RMSE", "RMSE_CI_lower",
           "RMSE_CI_upper", "MAE", "Mean_predicted_move"]].round(4).to_string(index=False))
print(dirs.round(3).to_string(index=False))
print(cons.round(3).to_string(index=False))
print(sens.round(3).to_string(index=False))
print("Saved:", OUT)
