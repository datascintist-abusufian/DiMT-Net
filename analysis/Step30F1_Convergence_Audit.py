from pathlib import Path
import pandas as pd
import numpy as np

REV = Path(
    r"E:\Haque-Dissertation\DiMT-Net_Journal_Revision"
)

SENS = REV / "07_Hyperparameter_Sensitivity"

SOURCE = (
    SENS / "Step30E_Consolidated_Results" /
    "Step30E_All_30_Runs.csv"
)

CURVES = (
    SENS / "Step30C_Original_Hidden_Size"
)

OUT = (
    SENS / "Step30F_Extended_Budget"
)

OUT.mkdir(parents=True, exist_ok=True)

print("=" * 85)
print("STEP 30F.1: TRAINING-BUDGET AND CONVERGENCE AUDIT")
print("=" * 85)

runs = pd.read_csv(SOURCE)

if len(runs) != 30:
    raise ValueError("Expected 30 training runs.")

affected = runs[
    runs["Epochs_run"] >= 300
].copy()

unaffected = runs[
    runs["Epochs_run"] < 300
].copy()

print("Total training runs:", len(runs))
print("Reached maximum epochs:", len(affected))
print("Stopped before maximum:", len(unaffected))

if len(affected) != 10:
    raise ValueError("Unexpected affected run count.")

if not affected["Hidden_size"].isin(
    [16, 32, 64]
).all():
    raise ValueError("Unexpected affected hidden dimension.")

print("\nAFFECTED TRAINING RUNS")

print(
    affected[
        [
            "Hidden_size",
            "Auxiliary",
            "Seed",
            "Best_epoch",
            "Epochs_run",
            "Mean_RMSE",
            "Training_RMSE",
            "Generalisation_gap"
        ]
    ].round(6).to_string(index=False)
)

records = []

for _, row in affected.iterrows():

    h = int(row["Hidden_size"])
    seed = int(row["Seed"])
    condition = row["Auxiliary"]

    run_id = f"H{h}_{condition}_Seed{seed}"

    file = (
        CURVES / run_id /
        "Learning_Curves.csv"
    )

    if not file.exists():
        raise FileNotFoundError(file)

    curve = pd.read_csv(file)

    required = [
        "Epoch",
        "Validation_RMSE"
    ]

    for col in required:
        if col not in curve.columns:
            print("Available columns:", curve.columns.tolist())
            raise ValueError(f"Missing column: {col}")

    curve = curve.sort_values("Epoch")

    if len(curve) != 300:
        raise ValueError(
            f"{run_id}: expected 300 learning-curve records."
        )

    if not np.array_equal(
        curve["Epoch"].to_numpy(),
        np.arange(1, 301)
    ):
        raise ValueError(
            f"{run_id}: epoch sequence mismatch."
        )

    if not np.isfinite(
        curve["Validation_RMSE"]
    ).all():
        raise ValueError("Invalid validation values.")

    def best_until(epoch):
        return float(
            curve.loc[
                curve["Epoch"] <= epoch,
                "Validation_RMSE"
            ].min()
        )

    best_100 = best_until(100)
    best_150 = best_until(150)
    best_200 = best_until(200)
    best_250 = best_until(250)
    best_270 = best_until(270)
    best_280 = best_until(280)
    best_290 = best_until(290)
    best_300 = best_until(300)

    best_epoch = int(row["Best_epoch"])

    selected_rmse = float(
        curve.loc[
            curve["Epoch"] == best_epoch,
            "Validation_RMSE"
        ].iloc[0]
    )

    difference = abs(
        selected_rmse - row["Mean_RMSE"]
    )

    if difference > 1e-5:
        raise ValueError(
            f"{run_id}: checkpoint RMSE mismatch."
        )

    last_30 = curve.tail(30)

    slope = np.polyfit(
        last_30["Epoch"],
        last_30["Validation_RMSE"],
        1
    )[0]

    records.append({
        "Run_ID": run_id,
        "Hidden_size": h,
        "Auxiliary": condition,
        "Aux_weight": row["Aux_weight"],
        "Seed": seed,
        "Best_epoch": best_epoch,
        "Epochs_run": int(row["Epochs_run"]),
        "Epochs_since_best": 300 - best_epoch,
        "Best_RMSE_100": best_100,
        "Best_RMSE_150": best_150,
        "Best_RMSE_200": best_200,
        "Best_RMSE_250": best_250,
        "Best_RMSE_270": best_270,
        "Best_RMSE_280": best_280,
        "Best_RMSE_290": best_290,
        "Best_RMSE_300": best_300,
        "Selected_RMSE": selected_rmse,
        "Original_RMSE": row["Mean_RMSE"],
        "Reproduction_difference": difference,
        "Gain_last_100_pct":
            100 * (best_200 - best_300) / best_200,
        "Gain_last_50_pct":
            100 * (best_250 - best_300) / best_250,
        "Gain_last_30_pct":
            100 * (best_270 - best_300) / best_270,
        "Gain_last_10_pct":
            100 * (best_290 - best_300) / best_290,
        "Last_30_RMSE_slope": slope,
        "Last_30_mean_RMSE":
            last_30["Validation_RMSE"].mean(),
        "Last_30_SD_RMSE":
            last_30["Validation_RMSE"].std(),
        "Patience_exhausted":
            (300 - best_epoch) >= 30
    })

audit = pd.DataFrame(records)

audit.to_csv(
    OUT / "Step30F1_Convergence_Audit.csv",
    index=False
)

affected.to_csv(
    OUT / "Step30F1_Affected_Runs.csv",
    index=False
)

unaffected.to_csv(
    OUT / "Step30F1_Unaffected_Runs.csv",
    index=False
)

print("\n" + "=" * 100)
print("LEARNING-CURVE IMPROVEMENT")
print("=" * 100)

print(
    audit[
        [
            "Run_ID",
            "Best_epoch",
            "Epochs_since_best",
            "Best_RMSE_200",
            "Best_RMSE_250",
            "Best_RMSE_270",
            "Best_RMSE_300",
            "Gain_last_50_pct",
            "Gain_last_30_pct",
            "Gain_last_10_pct"
        ]
    ].round(6).to_string(index=False)
)

print("\n" + "=" * 100)
print("CONVERGENCE DIAGNOSTICS")
print("=" * 100)

print(
    audit[
        [
            "Run_ID",
            "Last_30_RMSE_slope",
            "Last_30_SD_RMSE",
            "Patience_exhausted",
            "Reproduction_difference"
        ]
    ].round(8).to_string(index=False)
)

summary = audit.groupby(
    ["Hidden_size", "Auxiliary"],
    as_index=False
).agg(
    Affected_runs=("Seed", "size"),
    Mean_best_epoch=("Best_epoch", "mean"),
    Mean_gain_last_100_pct=("Gain_last_100_pct", "mean"),
    Mean_gain_last_50_pct=("Gain_last_50_pct", "mean"),
    Mean_gain_last_30_pct=("Gain_last_30_pct", "mean"),
    Mean_gain_last_10_pct=("Gain_last_10_pct", "mean"),
    Mean_last_30_slope=("Last_30_RMSE_slope", "mean")
)

summary.to_csv(
    OUT / "Step30F1_Convergence_Summary.csv",
    index=False
)

print("\n" + "=" * 100)
print("HIDDEN-SIZE CONVERGENCE SUMMARY")
print("=" * 100)

print(summary.round(6).to_string(index=False))

print("\nFINAL SUMMARY")

print("Learning curves verified:", len(audit))

print(
    "Improved during final 50 epochs:",
    int((audit["Gain_last_50_pct"] > 0).sum())
)

print(
    "Improved during final 30 epochs:",
    int((audit["Gain_last_30_pct"] > 0).sum())
)

print(
    "Improved during final 10 epochs:",
    int((audit["Gain_last_10_pct"] > 0).sum())
)

print(
    "Negative final RMSE slopes:",
    int((audit["Last_30_RMSE_slope"] < 0).sum())
)

print(
    "Early stopping patience exhausted:",
    int(audit["Patience_exhausted"].sum())
)

print(
    "Maximum reproduction difference:",
    audit["Reproduction_difference"].max()
)

print("Models retrained: 0")
print("Test observations evaluated: 0")

print("\nResults saved:", OUT)

print("=" * 85)
print("STEP 30F.1 COMPLETED")
print("=" * 85)
