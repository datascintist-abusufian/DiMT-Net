from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t

REV = Path(
    r"E:\Haque-Dissertation\DiMT-Net_Journal_Revision"
)

SENS = REV / "07_Hyperparameter_Sensitivity"

H128_AUX = (
    SENS / "Step29_Original_Reproduction" /
    "Step29_Reproduction_Results.csv"
)

H128_NOAUX = (
    REV / "08_Ablation_Analysis" /
    "Step30A_Original_NoAux" /
    "Step30A_Matched_Runs.csv"
)

OTHER = (
    SENS / "Step30C_Original_Hidden_Size"
)

OUT = (
    SENS / "Step30E_Consolidated_Results"
)

OUT.mkdir(parents=True, exist_ok=True)

print("=" * 90)
print("STEP 30E: CONSOLIDATED ORIGINAL DiMT-Net SENSITIVITY")
print("=" * 90)

print("Retraining: DISABLED")
print("Test evaluation: DISABLED")

# ----------------------------------------------------------
# 1. Load previous experiments
# ----------------------------------------------------------

aux = pd.read_csv(H128_AUX)

noaux = pd.read_csv(H128_NOAUX)

other = pd.read_csv(
    OTHER / "Step30C_Individual_Runs.csv"
)

verification = pd.read_csv(
    OTHER / "Step30D_GPU_Checkpoint_Verification.csv"
)

print("\nSOURCE FILE AUDIT")
print("H128 auxiliary runs:", len(aux))
print("H128 no-auxiliary runs:", len(noaux))
print("Additional sensitivity runs:", len(other))
print("GPU verification records:", len(verification))

if len(aux) != 3:
    raise ValueError("H128 auxiliary run count mismatch.")

if len(noaux) != 3:
    raise ValueError("H128 no-auxiliary run count mismatch.")

if len(other) != 24:
    raise ValueError("Additional run count mismatch.")

if len(verification) != 24:
    raise ValueError("GPU verification count mismatch.")

verified = (
    verification["Verified"]
    .astype(str)
    .str.lower()
    .eq("true")
)

if not verified.all():
    raise ValueError("Unverified checkpoints detected.")

if (
    verification["Run_ID"].duplicated().any()
    or set(verification["Run_ID"]) != set(other["Run_ID"])
):
    raise ValueError("Verification run identifiers mismatch.")

check = other.merge(
    verification[["Run_ID", "GPU_RMSE"]],
    on="Run_ID",
    validate="one_to_one"
)

if not np.allclose(
    check["Mean_RMSE"],
    check["GPU_RMSE"],
    atol=1e-5,
    rtol=0
):
    raise ValueError("GPU RMSE reproduction mismatch.")

print("Step 30D verification matching: PASS")

# ----------------------------------------------------------
# 2. Harmonise all results
# ----------------------------------------------------------

aux = aux.copy()
noaux = noaux.copy()
other = other.copy()

aux["Hidden_size"] = 128
aux["Aux_weight"] = 0.25
aux["Auxiliary"] = "Aux"
aux["Source_step"] = "Step29"

noaux["Hidden_size"] = 128
noaux["Aux_weight"] = 0.0
noaux["Auxiliary"] = "NoAux"
noaux["Source_step"] = "Step30A"

noaux["Mean_MAE"] = noaux["NoAux_MAE"]
noaux["Mean_RMSE"] = noaux["NoAux_RMSE"]
noaux["Mean_R2"] = noaux["NoAux_R2"]

other["Source_step"] = "Step30C"

columns = [
    "Hidden_size",
    "Auxiliary",
    "Aux_weight",
    "Seed",
    "Best_epoch",
    "Epochs_run",
    "Mean_MAE",
    "Mean_RMSE",
    "Mean_R2",
    "Training_RMSE",
    "Total_parameters",
    "Source_step"
]

for name, frame in [
    ("Step29", aux),
    ("Step30A", noaux),
    ("Step30C", other)
]:
    missing = set(columns) - set(frame.columns)

    if missing:
        print("\nMissing columns:", name, missing)
        print("Available columns:", frame.columns.tolist())
        raise ValueError("Source schema mismatch.")

runs = pd.concat(
    [
        aux[columns],
        noaux[columns],
        other[columns]
    ],
    ignore_index=True
)

runs = runs.sort_values(
    ["Hidden_size", "Aux_weight", "Seed"]
).reset_index(drop=True)

runs["Generalisation_gap"] = (
    runs["Mean_RMSE"] -
    runs["Training_RMSE"]
)

runs["Reached_epoch_limit"] = (
    runs["Epochs_run"] >= 300
)

runs["Best_epoch_last_30"] = (
    runs["Best_epoch"] >= 271
)

# ----------------------------------------------------------
# 3. Experimental integrity
# ----------------------------------------------------------

expected = {
    (h, w, s)
    for h in [16, 32, 64, 128, 256]
    for w in [0.0, 0.25]
    for s in [42, 123, 2026]
}

observed = set(
    zip(
        runs["Hidden_size"],
        runs["Aux_weight"],
        runs["Seed"]
    )
)

if len(runs) != 30 or observed != expected:
    raise ValueError("Incomplete experimental design.")

if runs.duplicated(
    ["Hidden_size", "Aux_weight", "Seed"]
).any():
    raise ValueError("Duplicate experimental runs.")

numeric_columns = [
    "Mean_MAE",
    "Mean_RMSE",
    "Mean_R2",
    "Training_RMSE",
    "Total_parameters",
    "Best_epoch",
    "Epochs_run"
]

if not np.isfinite(
    runs[numeric_columns].to_numpy()
).all():
    raise ValueError("Invalid numerical values.")

if not (
    runs["Best_epoch"] <= runs["Epochs_run"]
).all():
    raise ValueError("Invalid best epoch.")

if runs.groupby(
    "Hidden_size"
)["Total_parameters"].nunique().max() != 1:
    raise ValueError("Unmatched parameter counts.")

reference_aux = runs[
    (runs["Hidden_size"] == 128) &
    (runs["Aux_weight"] == 0.25)
]["Mean_RMSE"].mean()

reference_noaux = runs[
    (runs["Hidden_size"] == 128) &
    (runs["Aux_weight"] == 0)
]["Mean_RMSE"].mean()

if not np.isclose(
    reference_aux,
    0.5404798332795,
    atol=1e-7,
    rtol=0
):
    raise ValueError("Step29 reproduction mismatch.")

if not np.isclose(
    reference_noaux,
    0.547163288957668,
    atol=1e-7,
    rtol=0
):
    raise ValueError("Step30A reproduction mismatch.")

print("\nEXPERIMENTAL INTEGRITY")
print("All 30 runs available: PASS")
print("All five hidden dimensions: PASS")
print("Matched seed design: PASS")
print("Matched parameter counts: PASS")
print("Step29 reproduction: PASS")
print("Step30A reproduction: PASS")

runs.to_csv(
    OUT / "Step30E_All_30_Runs.csv",
    index=False
)

# ----------------------------------------------------------
# 4. Consolidated architecture performance
# ----------------------------------------------------------

summary = runs.groupby(
    ["Hidden_size", "Auxiliary", "Aux_weight"],
    as_index=False
).agg(
    Runs=("Seed", "size"),
    Parameters=("Total_parameters", "first"),
    Mean_MAE=("Mean_MAE", "mean"),
    SD_MAE=("Mean_MAE", "std"),
    Mean_RMSE=("Mean_RMSE", "mean"),
    SD_RMSE=("Mean_RMSE", "std"),
    Mean_R2=("Mean_R2", "mean"),
    SD_R2=("Mean_R2", "std"),
    Mean_training_RMSE=("Training_RMSE", "mean"),
    SD_training_RMSE=("Training_RMSE", "std"),
    Mean_gap=("Generalisation_gap", "mean"),
    SD_gap=("Generalisation_gap", "std"),
    Mean_best_epoch=("Best_epoch", "mean"),
    Mean_epochs_run=("Epochs_run", "mean"),
    Reached_epoch_limit=("Reached_epoch_limit", "sum"),
    Best_epoch_last_30=("Best_epoch_last_30", "sum")
)

summary["RMSE_SE_across_seeds"] = (
    summary["SD_RMSE"] /
    np.sqrt(summary["Runs"])
)

critical = t.ppf(
    0.975,
    summary["Runs"] - 1
)

summary["Seed_CI95_lower"] = (
    summary["Mean_RMSE"] -
    critical * summary["RMSE_SE_across_seeds"]
)

summary["Seed_CI95_upper"] = (
    summary["Mean_RMSE"] +
    critical * summary["RMSE_SE_across_seeds"]
)

summary["RMSE_rank"] = (
    summary["Mean_RMSE"]
    .rank(method="min")
    .astype(int)
)

summary = summary.sort_values(
    "RMSE_rank"
).reset_index(drop=True)

summary.to_csv(
    OUT / "Step30E_Architecture_Summary.csv",
    index=False
)

print("\n" + "=" * 100)
print("CONSOLIDATED VALIDATION PERFORMANCE")
print("=" * 100)

print(
    summary[
        [
            "RMSE_rank",
            "Hidden_size",
            "Auxiliary",
            "Parameters",
            "Mean_MAE",
            "Mean_RMSE",
            "SD_RMSE",
            "Mean_R2"
        ]
    ].round(6).to_string(index=False)
)

# ----------------------------------------------------------
# 5. Generalisation gap
# ----------------------------------------------------------

gap = summary[
    [
        "Hidden_size",
        "Auxiliary",
        "Parameters",
        "Mean_training_RMSE",
        "Mean_RMSE",
        "Mean_gap",
        "SD_gap",
        "Mean_best_epoch",
        "Mean_epochs_run",
        "Reached_epoch_limit",
        "Best_epoch_last_30"
    ]
].copy()

gap = gap.sort_values(
    ["Hidden_size", "Auxiliary"]
)

gap.to_csv(
    OUT / "Step30E_Generalisation_Gap.csv",
    index=False
)

print("\n" + "=" * 100)
print("GENERALISATION GAP AND TRAINING BUDGET")
print("=" * 100)

print(gap.round(6).to_string(index=False))

# ----------------------------------------------------------
# 6. Paired auxiliary supervision analysis
# ----------------------------------------------------------

paired = runs.pivot(
    index=["Hidden_size", "Seed"],
    columns="Auxiliary",
    values=[
        "Mean_RMSE",
        "Mean_MAE",
        "Mean_R2"
    ]
)

paired.columns = [
    f"{metric}_{condition}"
    for metric, condition in paired.columns
]

paired = paired.reset_index()

paired["RMSE_gain"] = (
    paired["Mean_RMSE_NoAux"] -
    paired["Mean_RMSE_Aux"]
)

paired["RMSE_gain_pct"] = (
    100 * paired["RMSE_gain"] /
    paired["Mean_RMSE_NoAux"]
)

paired["MAE_gain"] = (
    paired["Mean_MAE_NoAux"] -
    paired["Mean_MAE_Aux"]
)

paired["R2_gain"] = (
    paired["Mean_R2_Aux"] -
    paired["Mean_R2_NoAux"]
)

paired["Improved"] = paired["RMSE_gain"] > 0

paired.to_csv(
    OUT / "Step30E_Paired_Seed_Comparisons.csv",
    index=False
)

paired_summary = paired.groupby(
    "Hidden_size",
    as_index=False
).agg(
    NoAux_RMSE=("Mean_RMSE_NoAux", "mean"),
    Aux_RMSE=("Mean_RMSE_Aux", "mean"),
    Mean_RMSE_gain=("RMSE_gain", "mean"),
    SD_RMSE_gain=("RMSE_gain", "std"),
    Mean_MAE_gain=("MAE_gain", "mean"),
    Mean_R2_gain=("R2_gain", "mean"),
    Seeds_improved=("Improved", "sum"),
    N=("Seed", "size")
)

paired_summary["Overall_gain_pct"] = (
    100 *
    paired_summary["Mean_RMSE_gain"] /
    paired_summary["NoAux_RMSE"]
)

paired_summary["Gain_SE"] = (
    paired_summary["SD_RMSE_gain"] /
    np.sqrt(paired_summary["N"])
)

critical = t.ppf(
    0.975,
    paired_summary["N"] - 1
)

paired_summary["Seed_CI95_lower"] = (
    paired_summary["Mean_RMSE_gain"] -
    critical * paired_summary["Gain_SE"]
)

paired_summary["Seed_CI95_upper"] = (
    paired_summary["Mean_RMSE_gain"] +
    critical * paired_summary["Gain_SE"]
)

paired_summary.to_csv(
    OUT / "Step30E_Auxiliary_Supervision_Summary.csv",
    index=False
)

print("\n" + "=" * 100)
print("PAIRED AUXILIARY SUPERVISION RESULTS")
print("=" * 100)

print(
    paired_summary[
        [
            "Hidden_size",
            "NoAux_RMSE",
            "Aux_RMSE",
            "Mean_RMSE_gain",
            "SD_RMSE_gain",
            "Overall_gain_pct",
            "Seeds_improved",
            "Seed_CI95_lower",
            "Seed_CI95_upper"
        ]
    ].round(6).to_string(index=False)
)

# ----------------------------------------------------------
# 7. Parameter efficiency relative to H128
# ----------------------------------------------------------

efficiency_records = []

for condition in ["Aux", "NoAux"]:

    group = summary[
        summary["Auxiliary"] == condition
    ].copy()

    reference = group[
        group["Hidden_size"] == 128
    ].iloc[0]

    for _, row in group.iterrows():

        efficiency_records.append({
            "Hidden_size": row["Hidden_size"],
            "Auxiliary": condition,
            "Parameters": row["Parameters"],
            "Mean_RMSE": row["Mean_RMSE"],
            "RMSE_difference_vs_H128":
                row["Mean_RMSE"] -
                reference["Mean_RMSE"],
            "RMSE_change_vs_H128_pct":
                100 * (
                    row["Mean_RMSE"] /
                    reference["Mean_RMSE"] - 1
                ),
            "Parameter_ratio_vs_H128":
                row["Parameters"] /
                reference["Parameters"],
            "Parameter_change_vs_H128_pct":
                100 * (
                    row["Parameters"] /
                    reference["Parameters"] - 1
                )
        })

efficiency = pd.DataFrame(
    efficiency_records
).sort_values(
    ["Auxiliary", "Hidden_size"]
)

efficiency.to_csv(
    OUT / "Step30E_Parameter_Efficiency.csv",
    index=False
)

print("\n" + "=" * 100)
print("PARAMETER EFFICIENCY RELATIVE TO H128")
print("=" * 100)

print(efficiency.round(6).to_string(index=False))

# ----------------------------------------------------------
# 8. Direct H128 versus H256 comparison
# ----------------------------------------------------------

comparison = []

for condition in ["Aux", "NoAux"]:

    subset = runs[
        runs["Auxiliary"] == condition
    ]

    h128 = subset[
        subset["Hidden_size"] == 128
    ].set_index("Seed")

    h256 = subset[
        subset["Hidden_size"] == 256
    ].set_index("Seed")

    difference = (
        h128["Mean_RMSE"] -
        h256["Mean_RMSE"]
    )

    n = len(difference)

    mean_difference = difference.mean()

    sd_difference = difference.std(ddof=1)

    margin = (
        t.ppf(0.975, n - 1) *
        sd_difference / np.sqrt(n)
    )

    comparison.append({
        "Auxiliary": condition,
        "H128_RMSE": h128["Mean_RMSE"].mean(),
        "H256_RMSE": h256["Mean_RMSE"].mean(),
        "H256_RMSE_gain": mean_difference,
        "H256_gain_pct":
            100 * mean_difference /
            h128["Mean_RMSE"].mean(),
        "H128_parameter_saving_pct":
            100 * (
                1 -
                h128["Total_parameters"].iloc[0] /
                h256["Total_parameters"].iloc[0]
            ),
        "H256_seeds_improved":
            int((difference > 0).sum()),
        "Seed_CI95_lower":
            mean_difference - margin,
        "Seed_CI95_upper":
            mean_difference + margin
    })

comparison = pd.DataFrame(comparison)

comparison.to_csv(
    OUT / "Step30E_H128_vs_H256.csv",
    index=False
)

print("\n" + "=" * 100)
print("DIRECT H128 VERSUS H256 COMPARISON")
print("=" * 100)

print(comparison.round(6).to_string(index=False))

# ----------------------------------------------------------
# 9. Publication-formatted table
# ----------------------------------------------------------

publication = summary.sort_values(
    ["Hidden_size", "Auxiliary"]
).copy()

publication["MAE_mean_SD"] = publication.apply(
    lambda r:
        f"{r['Mean_MAE']:.4f} ± {r['SD_MAE']:.4f}",
    axis=1
)

publication["RMSE_mean_SD"] = publication.apply(
    lambda r:
        f"{r['Mean_RMSE']:.4f} ± {r['SD_RMSE']:.4f}",
    axis=1
)

publication["R2_mean_SD"] = publication.apply(
    lambda r:
        f"{r['Mean_R2']:.4f} ± {r['SD_R2']:.4f}",
    axis=1
)

publication = publication[
    [
        "Hidden_size",
        "Auxiliary",
        "Parameters",
        "MAE_mean_SD",
        "RMSE_mean_SD",
        "R2_mean_SD",
        "Mean_gap",
        "Mean_best_epoch"
    ]
]

publication.to_csv(
    OUT / "Step30E_Publication_Table.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n" + "=" * 100)
print("FINAL SUMMARY")
print("=" * 100)

best = summary.iloc[0]

print("Total training runs:", len(runs))
print("Experimental configurations:", len(summary))
print("Paired comparisons:", len(paired))
print("Best hidden size:", best["Hidden_size"])
print("Best auxiliary setting:", best["Auxiliary"])
print("Best mean validation RMSE:", best["Mean_RMSE"])
print("Best validation RMSE SD:", best["SD_RMSE"])
print("Best mean validation MAE:", best["Mean_MAE"])
print("Best mean validation R2:", best["Mean_R2"])

print(
    "Auxiliary supervision improved:",
    int(paired["Improved"].sum()),
    "/",
    len(paired)
)

print(
    "Runs reaching 300 epochs:",
    int(runs["Reached_epoch_limit"].sum())
)

print(
    "Runs with best epoch in final 30:",
    int(runs["Best_epoch_last_30"].sum())
)

print("\nSeed intervals describe training variability only.")
print("They do not quantify country-sampling uncertainty.")

print("\nTest observations evaluated: 0")
print("Models retrained: 0")
print("Results saved:", OUT)

print("\nSaved files:")

for file in sorted(OUT.glob("Step30E*.csv")):
    print(" -", file.name)

print("=" * 100)
print("STEP 30E COMPLETED")
print("=" * 100)
