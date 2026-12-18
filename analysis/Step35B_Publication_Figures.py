from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import TwoSlopeNorm
from PIL import Image, ImageOps

REV = Path(__file__).resolve().parents[1]

PACKAGE = REV / "15_Final_Publication_Package"
AUDIT = PACKAGE / "01_Final_Audit"
OUT = PACKAGE / "02_Publication_Figures"

OUT.mkdir(parents=True, exist_ok=True)

print("=" * 85)
print("STEP 35B: PUBLICATION-QUALITY FIGURES")
print("=" * 85)
print("Model training: DISABLED")
print("Regression estimation: DISABLED")
print("Source verification: ENABLED")

inventory = pd.read_csv(
    AUDIT / "Step35A_All_CSV_Inventory.csv"
)

sources = []
manifest = []
previews = []

NAVY = "#17365D"
TEAL = "#00776F"
RUST = "#B54B27"
GREY = "#687783"
LIGHT = "#D7DEE4"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "legend.frameon": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "axes.unicode_minus": True
})

OUTCOMES = [
    "polar_political",
    "polar_society",
    "party_hate_speech"
]

LABELS = [
    "Political polarisation",
    "Societal polarisation",
    "Political-party hate speech"
]

def read_verified(filename):

    match = inventory[
        inventory["Filename"].astype(str) == filename
    ]

    if len(match) != 1:
        raise ValueError(
            f"{filename}: expected one source, found {len(match)}"
        )

    row = match.iloc[0]
    path = REV / str(row["Relative_path"])

    if not path.is_file():
        raise FileNotFoundError(path)

    digest = hashlib.sha256(path.read_bytes()).hexdigest()

    if digest.lower() != str(row["SHA256"]).strip().lower():
        raise ValueError(f"SHA256 mismatch: {filename}")

    data = pd.read_csv(path)

    sources.append({
        "Filename": filename,
        "Relative_path": str(row["Relative_path"]),
        "SHA256": digest,
        "Rows": len(data),
        "Verified": True
    })

    print(f"PASS | {filename} | Rows: {len(data)}")

    return data

def save_figure(fig, name, caption):

    fig.canvas.draw()

    for extension in ["pdf", "svg", "png"]:

        path = OUT / f"{name}.{extension}"

        fig.savefig(
            path,
            dpi=600,
            bbox_inches="tight",
            pad_inches=0.12,
            facecolor="white"
        )

        if not path.exists() or path.stat().st_size < 1000:
            raise RuntimeError(f"Export failed: {path}")

        manifest.append({
            "Figure": name,
            "Format": extension.upper(),
            "Filename": path.name,
            "Size_KB": round(path.stat().st_size / 1024, 2),
            "SHA256": hashlib.sha256(
                path.read_bytes()
            ).hexdigest(),
            "Caption": caption
        })

    with Image.open(OUT / f"{name}.png") as image:
        image.verify()

    with Image.open(OUT / f"{name}.png") as image:
        image.thumbnail((1100, 850))
        previews.append(image.convert("RGB").copy())

    plt.close(fig)

    print(f"SAVED | {name} | PDF + SVG + PNG")

def grid(ax):

    ax.set_axisbelow(True)

    ax.grid(
        axis="x",
        color=LIGHT,
        linewidth=0.65,
        alpha=0.8
    )

def point_interval(ax, beta, lower, upper, y, colour, marker):

    if not np.isfinite([beta, lower, upper]).all():
        raise ValueError("Non-finite coefficient or interval")

    ax.plot(
        [lower, upper],
        [y, y],
        color=colour,
        linewidth=1.8,
        solid_capstyle="round"
    )

    ax.scatter(
        beta,
        y,
        color=colour,
        marker=marker,
        s=49,
        edgecolor="white",
        linewidth=0.6,
        zorder=5
    )

print("\nVERIFYING SOURCE FILES")

lagged = read_verified(
    "Step18_Bidirectional_Regression_Results.csv"
)

dynamic = read_verified(
    "Step19_Dynamic_Persistence_Results.csv"
)

joint = read_verified(
    "Step17_A2_Nine_Joint_Models.csv"
)

combined = read_verified(
    "Step17_A2_All_Disinformation_Models.csv"
)

bootstrap = read_verified(
    "Step34_Substantive_Comparisons.csv"
)

rolling = read_verified(
    "Step32D4_All_Fold_Metrics.csv"
)

final = read_verified(
    "Step33B_Final_21_Model_Ranking.csv"
)

architecture = read_verified(
    "Step30G_Final_Architecture_Summary.csv"
)

# -----------------------------------------------------------
# FIGURE 1
# -----------------------------------------------------------

print("\nFIGURE 1: TEMPORAL ASSOCIATIONS")

fig, axes = plt.subplots(
    1, 2,
    figsize=(8.5, 4.1),
    sharey=True,
    sharex=True
)

positions = np.array([2, 1, 0])

for panel, lag in enumerate([1, 2]):

    ax = axes[panel]

    before = lagged[
        (lagged["Direction"] == "Forward") &
        (lagged["Lag_years"] == lag)
    ].set_index("Political_outcome")

    after = dynamic[
        (dynamic["Direction"] == "Forward") &
        (dynamic["Lag_years"] == lag)
    ].set_index("Outcome")

    if len(before) != 3 or len(after) != 3:
        raise ValueError("Unexpected temporal model count")

    for y, outcome in zip(positions, OUTCOMES):

        a = before.loc[outcome]
        b = after.loc[outcome]

        if not np.isclose(
            a["Coefficient"],
            b["Step18_beta"],
            atol=1e-7
        ):
            raise ValueError("Temporal model mismatch")

        point_interval(
            ax,
            a["Coefficient"],
            a["CI95_lower"],
            a["CI95_upper"],
            y + 0.12,
            NAVY,
            "o"
        )

        point_interval(
            ax,
            b["Dynamic_beta"],
            b["CI95_lower"],
            b["CI95_upper"],
            y - 0.12,
            TEAL,
            "s"
        )

    ax.axvline(
        0, color="#333333",
        linestyle="--", linewidth=1
    )

    ax.set_title(
        "(a) One-year lag" if lag == 1
        else "(b) Two-year lag",
        loc="left",
        pad=12
    )

    ax.set_yticks(positions)
    ax.set_yticklabels(LABELS)
    ax.set_xlim(-0.17, 0.53)
    ax.set_ylim(-0.5, 2.5)

    grid(ax)

handles = [
    Line2D(
        [0], [0],
        color=NAVY, marker="o",
        label="Without lagged outcome"
    ),
    Line2D(
        [0], [0],
        color=TEAL, marker="s",
        label="With lagged outcome"
    )
]

fig.legend(
    handles=handles,
    loc="lower center",
    ncol=2,
    bbox_to_anchor=(0.59, 0.005)
)

fig.supxlabel(
    "Platform activity coefficient (95% CI)",
    x=0.60,
    y=0.13,
    fontsize=10
)

fig.subplots_adjust(
    left=0.25,
    right=0.98,
    top=0.86,
    bottom=0.28,
    wspace=0.13
)

save_figure(
    fig,
    "Figure01_Temporal_Associations",
    "Forward associations between lagged platform activity "
    "and political outcomes before and after adjustment for "
    "outcome persistence. Intervals are pointwise 95% "
    "confidence intervals with two-way clustered inference. "
    "One-year N=3,801 and two-year N=3,647."
)

# -----------------------------------------------------------
# FIGURE 2
# -----------------------------------------------------------

print("\nFIGURE 2: DISINFORMATION ATTENUATION")

fig, ax = plt.subplots(figsize=(8.2, 4.9))

mechanisms = [
    ("disinfo_government", "Government", NAVY, "o"),
    ("disinfo_parties", "Political parties", TEAL, "s"),
    ("disinfo_foreign", "Foreign governments", RUST, "^")
]

offsets = [0.27, 0.09, -0.09, -0.27]

for index, (mechanism, label, colour, marker) in enumerate(mechanisms):

    values = joint[
        joint["Mechanism"] == mechanism
    ].set_index("Outcome").loc[OUTCOMES]

    if len(values) != 3:
        raise ValueError("Joint model count mismatch")

    calculated = 100 * (
        1 - values["Adjusted_beta"] / values["Baseline_beta"]
    )

    if not np.allclose(
        calculated,
        values["Attenuation_pct"],
        atol=1e-5
    ):
        raise ValueError("Attenuation reproduction failed")

    for j, (y, value) in enumerate(
        zip(positions, values["Attenuation_pct"])
    ):

        yp = y + offsets[index]

        ax.hlines(
            yp, 0, value,
            color=colour,
            alpha=0.48,
            linewidth=1.3
        )

        ax.scatter(
            value, yp,
            color=colour,
            marker=marker,
            s=48,
            label=label if j == 0 else None,
            zorder=4
        )

        ax.text(
            value + 0.9, yp,
            f"{value:.1f}%",
            va="center",
            fontsize=8.5
        )

for j, (y, outcome) in enumerate(zip(positions, OUTCOMES)):

    rows = combined[combined["Target"] == outcome]

    values = rows["Combined_attenuation_pct"].dropna()

    if len(values) == 0 or not np.allclose(values, values.iloc[0]):
        raise ValueError("Combined attenuation inconsistency")

    value = values.iloc[0]
    yp = y + offsets[3]

    ax.hlines(
        yp, 0, value,
        color="#333333",
        linewidth=1.5
    )

    ax.scatter(
        value, yp,
        color="#333333",
        marker="D",
        s=46,
        label="All three jointly" if j == 0 else None,
        zorder=4
    )

    ax.text(
        value + 0.9, yp,
        f"{value:.1f}%",
        va="center",
        fontsize=8.5,
        fontweight="bold"
    )

ax.set_yticks(positions)
ax.set_yticklabels(LABELS)
ax.set_xlim(0, 51)
ax.set_ylim(-0.5, 2.5)

ax.set_xlabel(
    "Reduction in the platform activity coefficient (%)"
)

ax.legend(
    loc="upper center",
    bbox_to_anchor=(0.48, -0.19),
    ncol=2
)

grid(ax)

fig.subplots_adjust(
    left=0.25,
    right=0.98,
    top=0.97,
    bottom=0.27
)

save_figure(
    fig,
    "Figure02_Disinformation_Attenuation",
    "Percentage reduction in the platform activity coefficient "
    "following adjustment for each disinformation measure "
    "separately and jointly. All models use 3,955 country-years "
    "across 170 countries. Attenuation is descriptive and "
    "does not establish causal mediation."
)

# -----------------------------------------------------------
# FIGURE 3
# -----------------------------------------------------------

print("\nFIGURE 3: BOOTSTRAP FORECAST COMPARISONS")

comparisons = [
    ("History_GRU_vs_persistence", "History GRU vs persistence"),
    ("History_GRU_vs_AR1", "History GRU vs AR(1)"),
    ("History_GRU_vs_AR3", "History GRU vs AR(3)"),
    ("History_GRU_vs_Ridge", "History GRU vs ridge"),
    ("Full_GRU_vs_persistence", "Full GRU vs persistence"),
    ("Additional_controls", "Adding controls"),
    ("Digital_features", "Adding digital features"),
    ("Auxiliary_with_digital", "Auxiliary task with digital inputs"),
    ("Auxiliary_without_digital", "Auxiliary task without digital inputs"),
    ("Full_model_vs_history", "Full GRU vs history GRU"),
    ("Ridge_Direct_Digital", "Digital inputs, direct ridge"),
    ("Ridge_Residual_Digital", "Digital inputs, residual ridge"),
    ("RandomForest_Direct_Digital", "Digital inputs, direct forest"),
    ("RandomForest_Residual_Digital", "Digital inputs, residual forest")
]

b = bootstrap[
    bootstrap["Metric"].astype(str).str.upper() == "RMSE"
].set_index("Comparison")

print("Available RMSE comparisons:", list(b.index))

if len(b) != 14 or not b.index.is_unique:
    raise ValueError("Expected 14 unique RMSE comparisons")

missing = set(k for k, label in comparisons) - set(b.index)

if missing:
    raise ValueError(f"Unmatched comparisons: {missing}")

fig, ax = plt.subplots(figsize=(9.2, 7.2))

ys = np.arange(len(comparisons))[::-1]

for y, (key, label) in zip(ys, comparisons):

    row = b.loc[key]

    beta = row["Observed_gain"]
    lo = row["CI95_lower"]
    hi = row["CI95_upper"]
    slo = row["Simultaneous_lower"]
    shi = row["Simultaneous_upper"]

    if not np.isfinite([beta, lo, hi, slo, shi]).all():
        raise ValueError(f"Invalid bootstrap values: {key}")

    colour = (
        TEAL if slo > 0
        else RUST if shi < 0
        else NAVY
    )

    ax.hlines(
        y, slo, shi,
        color="#87939E",
        linewidth=1.2,
        zorder=2
    )

    ax.vlines(
        [slo, shi],
        y - 0.08, y + 0.08,
        color="#87939E",
        linewidth=1.0
    )

    ax.hlines(
        y, lo, hi,
        color=colour,
        linewidth=3.0,
        zorder=3
    )

    ax.scatter(
        beta, y,
        color=colour,
        s=38,
        edgecolor="white",
        linewidth=0.5,
        zorder=5
    )

ax.axvline(
    0,
    color="#222222",
    linestyle="--",
    linewidth=1
)

for boundary in [8.5, 3.5]:
    ax.axhline(
        boundary,
        color=LIGHT,
        linewidth=0.9
    )

ax.set_yticks(ys)
ax.set_yticklabels([label for key, label in comparisons])

ax.set_xlabel(
    "RMSE gain (baseline minus candidate)"
)

ax.set_ylim(-0.7, len(comparisons) - 0.3)

grid(ax)

handles = [
    Line2D(
        [0], [0],
        color=NAVY,
        linewidth=3,
        marker="o",
        label="Point estimate and pointwise 95% CI"
    ),
    Line2D(
        [0], [0],
        color="#87939E",
        linewidth=1.3,
        marker="|",
        label="Simultaneous 95% interval"
    )
]

ax.legend(
    handles=handles,
    loc="upper center",
    bbox_to_anchor=(0.45, -0.11),
    ncol=1
)

fig.subplots_adjust(
    left=0.34,
    right=0.98,
    top=0.98,
    bottom=0.21
)

save_figure(
    fig,
    "Figure03_Bootstrap_Forecast_Comparisons",
    "Paired country-clustered bootstrap comparisons using "
    "5,000 replications. Positive RMSE gains favour the "
    "candidate model. Thick lines represent pointwise "
    "95% intervals and thin lines represent simultaneous "
    "95% intervals. Teal and rust identify simultaneous "
    "intervals entirely above and below zero respectively."
)

# -----------------------------------------------------------
# FIGURE 4
# -----------------------------------------------------------

print("\nFIGURE 4: ROLLING-ORIGIN PERFORMANCE")

selected = {
    "AR(1)": "AR(1)",
    "AR(3)": "AR(3)",
    "Ridge_Residual_F1_History": "Ridge: history",
    "Ridge_Residual_F2_History_Controls": "Ridge: history + controls",
    "Ridge_Residual_F3_All": "Ridge: all inputs",
    "RandomForest_Residual_F1_History": "Forest: history",
    "RandomForest_Residual_F2_History_Controls": "Forest: history + controls",
    "RandomForest_Residual_F3_All": "Forest: all inputs",
    "M1_History": "GRU: history",
    "M2_History_Controls": "GRU: history + controls",
    "M3_All_NoAux": "GRU: all inputs",
    "M4_All_Aux": "GRU: all inputs + auxiliary",
    "M5_History_Controls_Aux": "GRU: history + controls + auxiliary"
}

matrix = []

for fold in [1, 2, 3, 4]:

    d = rolling[
        rolling["Fold"] == fold
    ].set_index("Model")

    if len(d) != 21 or not d.index.is_unique:
        raise ValueError(f"Unexpected fold structure: {fold}")

    reference = d.loc["Persistence", "Mean_RMSE"]

    values = [
        100 * (1 - d.loc[key, "Mean_RMSE"] / reference)
        for key in selected
    ]

    matrix.append(values)

d = final.set_index("Model")

if len(d) != 21 or not d.index.is_unique:
    raise ValueError("Final ranking structure mismatch")

reference = d.loc["Persistence", "Mean_RMSE"]

matrix.append([
    100 * (1 - d.loc[key, "Mean_RMSE"] / reference)
    for key in selected
])

matrix = np.asarray(matrix).T

if not np.isfinite(matrix).all():
    raise ValueError("Missing heatmap values")

periods = [
    "2010–12",
    "2013–15",
    "2016–18",
    "2019–21",
    "2022–24"
]

pd.DataFrame(
    matrix,
    index=list(selected),
    columns=periods
).to_csv(
    OUT / "Figure04_Plot_Data.csv",
    encoding="utf-8-sig"
)

fig, ax = plt.subplots(figsize=(8.8, 6.6))

limit = max(1, np.ceil(np.abs(matrix).max()))

norm = TwoSlopeNorm(
    vmin=-limit,
    vcenter=0,
    vmax=limit
)

image = ax.imshow(
    matrix,
    cmap="BrBG",
    norm=norm,
    aspect="auto",
    interpolation="nearest"
)

for i in range(matrix.shape[0]):
    for j in range(matrix.shape[1]):

        value = matrix[i, j]

        ax.text(
            j, i,
            f"{value:+.2f}",
            ha="center",
            va="center",
            fontsize=8.5,
            color="white" if abs(value) > 0.60 * limit else "black"
        )

ax.set_xticks(np.arange(5))
ax.set_xticklabels(periods)

ax.set_yticks(np.arange(len(selected)))
ax.set_yticklabels(list(selected.values()))

ax.xaxis.tick_top()
ax.tick_params(length=0, pad=7)

ax.axvline(
    3.5,
    color="#222222",
    linewidth=1.7
)

for boundary in [1.5, 4.5, 7.5]:
    ax.axhline(
        boundary,
        color="white",
        linewidth=2
    )

for spine in ax.spines.values():
    spine.set_visible(False)

cbar = fig.colorbar(
    image,
    ax=ax,
    orientation="horizontal",
    pad=0.06,
    fraction=0.045,
    aspect=34
)

cbar.set_label(
    "RMSE reduction relative to persistence (%)"
)

fig.subplots_adjust(
    left=0.34,
    right=0.98,
    top=0.91,
    bottom=0.12
)

save_figure(
    fig,
    "Figure04_Rolling_Origin_Performance",
    "Percentage reduction in mean RMSE relative to persistence "
    "for selected autoregressive and residual models. The first "
    "four columns represent expanding-window validation periods. "
    "The final column represents the 2022–2024 evaluation period. "
    "Positive values indicate lower prediction error."
)

# -----------------------------------------------------------
# SUPPLEMENTARY FIGURE S1
# -----------------------------------------------------------

print("\nFIGURE S1: HIDDEN-SIZE SENSITIVITY")

fig, axes = plt.subplots(
    1, 2,
    figsize=(8.6, 4.3)
)

sizes = [16, 32, 64, 128, 256]
x = np.arange(len(sizes))

for aux, colour, marker, label in [
    ("Aux", NAVY, "o", "With auxiliary loss"),
    ("NoAux", TEAL, "s", "Without auxiliary loss")
]:

    a = architecture[
        architecture["Auxiliary"] == aux
    ].sort_values("Hidden_size")

    if a["Hidden_size"].tolist() != sizes:
        raise ValueError(
            f"Hidden-size mismatch for {aux}: "
            f"{a['Hidden_size'].tolist()}"
        )

    axes[0].errorbar(
        x,
        a["Mean_RMSE"],
        yerr=a["SD_RMSE"],
        color=colour,
        marker=marker,
        markersize=5.8,
        linewidth=1.6,
        capsize=3,
        label=label
    )

    axes[1].plot(
        x,
        a["Mean_gap"],
        color=colour,
        marker=marker,
        markersize=5.8,
        linewidth=1.6
    )

axes[0].set_title(
    "(a) Validation performance",
    loc="left",
    pad=12
)

axes[1].set_title(
    "(b) Generalisation gap",
    loc="left",
    pad=12
)

axes[0].set_ylabel("Mean validation RMSE")
axes[1].set_ylabel("Validation RMSE − training RMSE")

for ax in axes:

    ax.set_xticks(x)
    ax.set_xticklabels(sizes)
    ax.set_xlabel("GRU hidden units")

    ax.grid(
        axis="y",
        color=LIGHT,
        linewidth=0.65
    )

    ax.set_axisbelow(True)

    ax.axvline(
        3,
        color=GREY,
        linestyle=":",
        linewidth=1
    )

handles, labels = axes[0].get_legend_handles_labels()

fig.legend(
    handles,
    labels,
    loc="lower center",
    ncol=2,
    bbox_to_anchor=(0.5, 0.005)
)

fig.subplots_adjust(
    left=0.10,
    right=0.98,
    top=0.86,
    bottom=0.25,
    wspace=0.35
)

save_figure(
    fig,
    "FigureS01_Hidden_Size_Sensitivity",
    "Original DiMT-Net validation performance and "
    "training–validation RMSE gap across five hidden sizes. "
    "Error bars represent one standard deviation across "
    "three random seeds. The dotted line marks the original "
    "128-unit specification."
)

# -----------------------------------------------------------
# FINAL EXPORT AND INTEGRITY CHECK
# -----------------------------------------------------------

print("\nGENERATING FIGURE CONTACT SHEET")

cell_w = 1150
cell_h = 900

sheet = Image.new(
    "RGB",
    (cell_w * 2, cell_h * 3),
    "white"
)

for i, image in enumerate(previews):

    column = i % 2
    row = i // 2

    left = column * cell_w + (cell_w - image.width) // 2
    top = row * cell_h + (cell_h - image.height) // 2

    sheet.paste(image, (left, top))

sheet.save(
    OUT / "Step35B_Figure_Contact_Sheet.png",
    dpi=(150, 150)
)

pd.DataFrame(manifest).to_csv(
    OUT / "Step35B_Figure_Manifest.csv",
    index=False,
    encoding="utf-8-sig"
)

pd.DataFrame(sources).to_csv(
    OUT / "Step35B_Verified_Figure_Sources.csv",
    index=False,
    encoding="utf-8-sig"
)

captions = (
    pd.DataFrame(manifest)[["Figure", "Caption"]]
    .drop_duplicates()
)

with open(
    OUT / "Step35B_Figure_Captions.txt",
    "w",
    encoding="utf-8"
) as file:

    for _, row in captions.iterrows():
        file.write(row["Figure"] + "\n")
        file.write(row["Caption"] + "\n\n")

if len(manifest) != 15:
    raise ValueError("Expected 15 figure exports")

print("\n" + "=" * 85)
print("FINAL FIGURE EXPORT SUMMARY")
print("=" * 85)

print(
    pd.DataFrame(manifest)[
        ["Filename", "Size_KB"]
    ].to_string(index=False)
)

print("\nSource CSV files verified:", len(sources))
print("Figures generated:", len(previews))
print("PDF exports:", sum(m["Format"] == "PDF" for m in manifest))
print("SVG exports:", sum(m["Format"] == "SVG" for m in manifest))
print("PNG exports:", sum(m["Format"] == "PNG" for m in manifest))
print("PNG resolution: 600 DPI")
print("Contact sheet: GENERATED")
print("Models retrained: 0")
print("Regressions re-estimated: 0")
print("Results saved:", OUT)

print("=" * 85)
print("STEP 35B COMPLETED")
print("=" * 85)
