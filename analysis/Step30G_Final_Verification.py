from pathlib import Path
import ast
import gc
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

REV = Path(r"E:\Haque-Dissertation\DiMT-Net_Journal_Revision")

SOURCE = REV / "13_Source_Code" / "Step29_Original_Reproduction.py"

OUT = (
    REV / "07_Hyperparameter_Sensitivity" /
    "Step30F_Extended_Budget"
)

MODELS = (
    REV / "12_Trained_Models" /
    "Step30F_Extended_Budget"
)

ARRAYS = (
    REV.parent / "analysis_outputs" /
    "ai_models" / "splits" /
    "DiMTNet_model_ready_arrays.npz"
)

print("=" * 85)
print("STEP 30G: INDEPENDENT GPU CHECKPOINT VERIFICATION")
print("=" * 85)

if not torch.cuda.is_available():
    raise RuntimeError("CUDA unavailable.")

device = torch.device("cuda")

print("GPU:", torch.cuda.get_device_name(0))
print("PyTorch:", torch.__version__)
print("Expected checkpoints: 10")
print("Retraining: DISABLED")
print("Test evaluation: DISABLED")

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# Extract only the original model class.

source = SOURCE.read_text(encoding="utf-8-sig")
tree = ast.parse(source)

classes = [
    node for node in tree.body
    if isinstance(node, ast.ClassDef)
    and node.name == "FinalDiMTNet"
]

if len(classes) != 1:
    raise RuntimeError("Architecture extraction failed.")

module = ast.Module(
    body=classes,
    type_ignores=[]
)

namespace = {
    "torch": torch,
    "nn": nn,
    "np": np
}

exec(
    compile(module, str(SOURCE), "exec"),
    namespace
)

FinalDiMTNet = namespace["FinalDiMTNet"]

print("Original architecture extraction: PASS")

# Load validation data only.

with np.load(ARRAYS, allow_pickle=True) as data:

    X = np.asarray(
        data["X_neural_val"],
        dtype=np.float32
    )

    indices = np.asarray(
        data["primary_target_indices"],
        dtype=int
    )

    Y = np.asarray(
        data["Y_all_raw_val"]
    )[:, indices]

    means = np.asarray(
        data["target_mean"]
    ).reshape(-1)[indices]

    stds = np.asarray(
        data["target_std"]
    ).reshape(-1)[indices]

    names = [
        str(x)
        for x in np.asarray(
            data["target_names"]
        )[indices]
    ]

if X.shape != (537, 5, 30):
    raise ValueError(f"Unexpected validation shape: {X.shape}")

if Y.shape != (537, 3):
    raise ValueError(f"Unexpected target shape: {Y.shape}")

print("Validation shape:", X.shape)
print("Target shape:", Y.shape)
print("Targets:", names)

X_tensor = torch.tensor(
    X,
    dtype=torch.float32,
    device=device
)

runs = pd.read_csv(
    OUT / "Step30F2_Individual_Runs.csv"
)


audit = pd.read_csv(
    OUT / "Step30F1_Convergence_Audit.csv"
)

if len(runs) != 10 or len(audit) != 10:
    raise ValueError("Expected ten extended runs.")

if runs["Run_ID"].duplicated().any():
    raise ValueError("Duplicate extended run identifiers.")

if set(runs["Run_ID"]) != set(audit["Run_ID"]):
    raise ValueError("Extended run identification mismatch.")

if not runs["First300_verified"].astype(
    str
).str.lower().eq("true").all():
    raise ValueError("Original learning curves unverified.")

if not (runs["Maximum_epochs"] == 600).all():
    raise ValueError("Extended epoch budget mismatch.")

if (runs["Epochs_run"] >= 600).any():
    raise ValueError("At least one run reached 600 epochs.")

print("Training configuration verification: PASS")

METRIC_TOL = 1e-5
PREDICTION_TOL = 1e-4

records = []

for i, row in runs.iterrows():

    run_id = row["Run_ID"]
    hidden = int(row["Hidden_size"])
    seed = int(row["Seed"])
    weight = float(row["Aux_weight"])

    record = {
        "Run_ID": run_id,
        "Hidden_size": hidden,
        "Seed": seed,
        "Aux_weight": weight,
        "Verified": False,
        "Error": ""
    }

    try:

        checkpoint_path = MODELS / f"{run_id}.pt"

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True
        )

        if int(checkpoint["hidden_dim"]) != hidden:
            raise ValueError("Hidden dimension mismatch.")

        if int(checkpoint["seed"]) != seed:
            raise ValueError("Seed mismatch.")

        if not np.isclose(
            float(checkpoint["aux_weight"]),
            weight
        ):
            raise ValueError("Auxiliary weight mismatch.")

        if int(checkpoint["best_epoch"]) != int(
            row["Best_epoch"]
        ):
            raise ValueError("Best epoch mismatch.")

        if bool(checkpoint["use_attention"]):
            raise ValueError("Unexpected attention configuration.")

        model = FinalDiMTNet(
            input_dim=30,
            hidden_dim=hidden,
            num_layers=2,
            dropout=0.20,
            attention_dim=64,
            use_attention=False
        )

        model.load_state_dict(
            checkpoint["model_state"],
            strict=True
        )

        parameter_count = sum(
            p.numel() for p in model.parameters()
        )

        if parameter_count != int(row["Total_parameters"]):
            raise ValueError("Parameter count mismatch.")

        model = model.to(device)
        model.eval()

        with torch.inference_mode():

            primary, auxiliary = model(X_tensor)

            scaled_predictions = (
                primary.detach().cpu().numpy()
            )

        predictions = (
            scaled_predictions * stds + means
        )

        if not np.isfinite(predictions).all():
            raise ValueError("Non-finite predictions.")

        saved = pd.read_csv(
            OUT / run_id /
            "Validation_Predictions.csv"
        )

        if len(saved) != 1611:
            raise ValueError("Prediction count mismatch.")

        if set(saved["Target"]) != set(names):
            raise ValueError("Target name mismatch.")

        rmses = []
        maes = []
        r2s = []
        max_differences = []
        actual_differences = []

        for j, target in enumerate(names):

            subset = saved[
                saved["Target"] == target
            ].sort_values("Validation_position")

            if len(subset) != 537:
                raise ValueError("Target row count mismatch.")

            if subset["Validation_position"].nunique() != 537:
                raise ValueError("Duplicate validation positions.")

            actual = Y[:, j]
            predicted = predictions[:, j]

            stored = subset["Predicted"].to_numpy()

            actual_differences.append(
                np.max(
                    np.abs(
                        actual -
                        subset["Actual"].to_numpy()
                    )
                )
            )

            max_differences.append(
                np.max(np.abs(predicted - stored))
            )

            rmses.append(
                np.sqrt(
                    mean_squared_error(actual, predicted)
                )
            )

            maes.append(
                mean_absolute_error(actual, predicted)
            )

            r2s.append(
                r2_score(actual, predicted)
            )

        rmse = float(np.mean(rmses))
        mae = float(np.mean(maes))
        r2 = float(np.mean(r2s))

        rmse_diff = abs(rmse - row["Mean_RMSE"])
        mae_diff = abs(mae - row["Mean_MAE"])
        r2_diff = abs(r2 - row["Mean_R2"])

        max_prediction_diff = max(max_differences)
        max_actual_diff = max(actual_differences)

        verified = bool(
            rmse_diff <= METRIC_TOL
            and mae_diff <= METRIC_TOL
            and r2_diff <= METRIC_TOL
            and max_prediction_diff <= PREDICTION_TOL
            and max_actual_diff <= 1e-5
        )

        record.update({
            "Original_RMSE": row["Mean_RMSE"],
            "GPU_RMSE": rmse,
            "RMSE_difference": rmse_diff,
            "MAE_difference": mae_diff,
            "R2_difference": r2_diff,
            "Maximum_prediction_difference": max_prediction_diff,
            "Maximum_actual_difference": max_actual_diff,
            "Verified": verified,
            "Error": "" if verified else "Tolerance exceeded"
        })

        del model, checkpoint, primary, auxiliary

    except Exception as exc:

        record["Error"] = str(exc)

    records.append(record)

    print(
        f"{i+1:02d}/10 | {run_id} | "
        f"{'PASS' if record['Verified'] else 'CHECK'}"
    )

    if record["Error"]:
        print("  Reason:", record["Error"])

    gc.collect()
    torch.cuda.empty_cache()

results = pd.DataFrame(records)

results.to_csv(
    OUT / "Step30G_GPU_Checkpoint_Verification.csv",
    index=False
)

summary = results.groupby(
    ["Hidden_size", "Aux_weight"],
    as_index=False
).agg(
    Checkpoints=("Verified", "size"),
    Verified=("Verified", "sum")
)

summary["Failed"] = (
    summary["Checkpoints"] - summary["Verified"]
)

summary.to_csv(
    OUT / "Step30G_Verification_Summary.csv",
    index=False
)

print("\n" + "=" * 85)
print("FINAL GPU VERIFICATION SUMMARY")
print("=" * 85)

print(summary.to_string(index=False))

print("\nTotal checkpoints:", len(results))
print("Verified:", int(results["Verified"].sum()))
print("Failed:", int((~results["Verified"]).sum()))

for column in [
    "RMSE_difference",
    "MAE_difference",
    "R2_difference",
    "Maximum_prediction_difference",
    "Maximum_actual_difference"
]:

    if column in results.columns:
        print(f"Maximum {column}:", results[column].max())

print("\nTest observations evaluated: 0")
print("Results saved:", OUT)

if not results["Verified"].all():

    print("\nCHECKPOINTS REQUIRING INVESTIGATION")

    print(
        results.loc[
            ~results["Verified"],
            ["Run_ID", "Error"]
        ].to_string(index=False)
    )

    raise SystemExit(1)

print("\nPASS: ALL 10 EXTENDED CHECKPOINTS VERIFIED")
print("=" * 85)
print("STEP 30G GPU VERIFICATION COMPLETED")
print("=" * 85)


# ==========================================================
# FINAL CONSOLIDATION
# ==========================================================

from scipy.stats import t

FINAL = (
    REV / "07_Hyperparameter_Sensitivity" /
    "Step30G_Final_Sensitivity"
)

FINAL.mkdir(parents=True, exist_ok=True)

ORIGINAL = (
    REV / "07_Hyperparameter_Sensitivity" /
    "Step30E_Consolidated_Results" /
    "Step30E_All_30_Runs.csv"
)

original = pd.read_csv(ORIGINAL)

extended = pd.read_csv(
    OUT / "Step30F2_Individual_Runs.csv"
)

if len(original) != 30:
    raise ValueError("Original 30-run dataset incomplete.")

if not results["Verified"].all():
    raise ValueError("Checkpoint verification incomplete.")

original["Run_ID"] = original.apply(
    lambda r:
        f"H{int(r['Hidden_size'])}_{r['Auxiliary']}_Seed{int(r['Seed'])}",
    axis=1
)

if original["Run_ID"].duplicated().any():
    raise ValueError("Duplicate original run IDs.")

affected = original[
    original["Epochs_run"] >= 300
].copy()

unaffected = original[
    original["Epochs_run"] < 300
].copy()

if len(affected) != 10 or len(unaffected) != 20:
    raise ValueError("Affected run count mismatch.")

if set(affected["Run_ID"]) != set(extended["Run_ID"]):
    raise ValueError("Replacement configuration mismatch.")

old_check = affected.set_index("Run_ID").sort_index()

new_check = extended.set_index("Run_ID").sort_index()

if not np.allclose(
    old_check["Mean_RMSE"],
    new_check["Original_RMSE"],
    atol=1e-7,
    rtol=0
):
    raise ValueError("Original RMSE values mismatch.")

for column in [
    "Seed",
    "Hidden_size",
    "Aux_weight",
    "Total_parameters"
]:
    if not np.allclose(
        old_check[column],
        new_check[column]
    ):
        raise ValueError(
            f"Matched configuration mismatch: {column}"
        )

unaffected["Budget_status"] = "Original_early_stop"
extended["Budget_status"] = "Extended_early_stop"

extended["Source_step"] = "Step30F2"

columns = [
    "Run_ID",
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
    "Budget_status",
    "Source_step"
]

final = pd.concat(
    [
        unaffected[columns],
        extended[columns]
    ],
    ignore_index=True
)

final = final.sort_values(
    ["Hidden_size", "Aux_weight", "Seed"]
).reset_index(drop=True)

final["Generalisation_gap"] = (
    final["Mean_RMSE"] -
    final["Training_RMSE"]
)

expected = {
    (h, w, s)
    for h in [16, 32, 64, 128, 256]
    for w in [0.0, 0.25]
    for s in [42, 123, 2026]
}

observed = set(
    zip(
        final["Hidden_size"],
        final["Aux_weight"],
        final["Seed"]
    )
)

if len(final) != 30 or observed != expected:
    raise ValueError("Final experimental design incomplete.")

if final["Run_ID"].duplicated().any():
    raise ValueError("Duplicate final runs.")

if not np.isfinite(
    final[
        [
            "Mean_MAE",
            "Mean_RMSE",
            "Mean_R2",
            "Training_RMSE",
            "Generalisation_gap"
        ]
    ].to_numpy()
).all():
    raise ValueError("Non-finite final metrics.")

final.to_csv(
    FINAL / "Step30G_Final_30_Runs.csv",
    index=False
)

print("\n" + "=" * 100)
print("FINAL EXPERIMENTAL INTEGRITY")
print("=" * 100)

print("Original runs:", len(original))
print("Unaffected retained:", len(unaffected))
print("Extended verified replacements:", len(extended))
print("Final matched runs:", len(final))
print("Experimental design: PASS")

# ----------------------------------------------------------
# Final architecture performance
# ----------------------------------------------------------

summary = final.groupby(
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
    Mean_gap=("Generalisation_gap", "mean"),
    SD_gap=("Generalisation_gap", "std"),
    Mean_best_epoch=("Best_epoch", "mean"),
    Mean_epochs_run=("Epochs_run", "mean"),
    Maximum_epochs_run=("Epochs_run", "max")
)

if not (summary["Runs"] == 3).all():
    raise ValueError("Incomplete matched seed groups.")

summary["RMSE_rank"] = (
    summary["Mean_RMSE"]
    .rank(method="min")
    .astype(int)
)

margin = (
    t.ppf(0.975, 2) *
    summary["SD_RMSE"] /
    np.sqrt(3)
)

summary["Seed_CI95_lower"] = (
    summary["Mean_RMSE"] - margin
)

summary["Seed_CI95_upper"] = (
    summary["Mean_RMSE"] + margin
)

summary = summary.sort_values("RMSE_rank")

summary.to_csv(
    FINAL / "Step30G_Final_Architecture_Summary.csv",
    index=False
)

print("\n" + "=" * 100)
print("FINAL HIDDEN-SIZE VALIDATION RANKING")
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
    ].round(7).to_string(index=False)
)

# ----------------------------------------------------------
# Original versus extended budget
# ----------------------------------------------------------

original_summary = original.groupby(
    ["Hidden_size", "Auxiliary"],
    as_index=False
).agg(
    Original_RMSE=("Mean_RMSE", "mean"),
    Original_MAE=("Mean_MAE", "mean"),
    Original_R2=("Mean_R2", "mean")
)

budget = original_summary.merge(
    summary[
        [
            "Hidden_size",
            "Auxiliary",
            "Mean_RMSE",
            "Mean_MAE",
            "Mean_R2"
        ]
    ],
    on=["Hidden_size", "Auxiliary"],
    validate="one_to_one"
)

budget["RMSE_gain_pct"] = (
    100 *
    (budget["Original_RMSE"] - budget["Mean_RMSE"]) /
    budget["Original_RMSE"]
)

budget.to_csv(
    FINAL / "Step30G_Training_Budget_Comparison.csv",
    index=False
)

print("\n" + "=" * 100)
print("ORIGINAL VERSUS EXTENDED TRAINING BUDGET")
print("=" * 100)

print(
    budget[
        [
            "Hidden_size",
            "Auxiliary",
            "Original_RMSE",
            "Mean_RMSE",
            "RMSE_gain_pct"
        ]
    ].round(7).to_string(index=False)
)

# ----------------------------------------------------------
# Auxiliary supervision comparison
# ----------------------------------------------------------

paired = final.pivot(
    index=["Hidden_size", "Seed"],
    columns="Auxiliary",
    values="Mean_RMSE"
).reset_index()

paired["RMSE_gain"] = (
    paired["NoAux"] - paired["Aux"]
)

paired["RMSE_gain_pct"] = (
    100 * paired["RMSE_gain"] /
    paired["NoAux"]
)

paired["Improved"] = paired["RMSE_gain"] > 0

paired.to_csv(
    FINAL / "Step30G_Paired_Seed_Results.csv",
    index=False
)

aux_summary = paired.groupby(
    "Hidden_size",
    as_index=False
).agg(
    NoAux_RMSE=("NoAux", "mean"),
    Aux_RMSE=("Aux", "mean"),
    Mean_gain=("RMSE_gain", "mean"),
    SD_gain=("RMSE_gain", "std"),
    Seeds_improved=("Improved", "sum")
)

aux_summary["Gain_pct"] = (
    100 *
    aux_summary["Mean_gain"] /
    aux_summary["NoAux_RMSE"]
)

margin = (
    t.ppf(0.975, 2) *
    aux_summary["SD_gain"] /
    np.sqrt(3)
)

aux_summary["Seed_CI95_lower"] = (
    aux_summary["Mean_gain"] - margin
)

aux_summary["Seed_CI95_upper"] = (
    aux_summary["Mean_gain"] + margin
)

aux_summary.to_csv(
    FINAL / "Step30G_Final_Auxiliary_Effect.csv",
    index=False
)

print("\n" + "=" * 100)
print("FINAL AUXILIARY SUPERVISION COMPARISON")
print("=" * 100)

print(aux_summary.round(7).to_string(index=False))

# ----------------------------------------------------------
# Generalisation gap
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
        "Maximum_epochs_run"
    ]
].sort_values(
    ["Hidden_size", "Auxiliary"]
)

gap.to_csv(
    FINAL / "Step30G_Final_Generalisation_Gap.csv",
    index=False
)

print("\n" + "=" * 100)
print("FINAL GENERALISATION GAP")
print("=" * 100)

print(gap.round(6).to_string(index=False))

# ----------------------------------------------------------
# H128 versus H256
# ----------------------------------------------------------

efficiency_records = []

for condition in ["Aux", "NoAux"]:

    subset = final[
        final["Auxiliary"] == condition
    ]

    a = subset[
        subset["Hidden_size"] == 128
    ].set_index("Seed")

    b = subset[
        subset["Hidden_size"] == 256
    ].set_index("Seed")

    differences = (
        a["Mean_RMSE"] - b["Mean_RMSE"]
    )

    mean_difference = differences.mean()

    margin = (
        t.ppf(0.975, 2) *
        differences.std(ddof=1) /
        np.sqrt(3)
    )

    efficiency_records.append({
        "Auxiliary": condition,
        "H128_RMSE": a["Mean_RMSE"].mean(),
        "H256_RMSE": b["Mean_RMSE"].mean(),
        "H256_RMSE_gain": mean_difference,
        "H256_gain_pct":
            100 * mean_difference /
            a["Mean_RMSE"].mean(),
        "H128_parameter_saving_pct":
            100 * (
                1 -
                a["Total_parameters"].iloc[0] /
                b["Total_parameters"].iloc[0]
            ),
        "H256_seeds_improved":
            int((differences > 0).sum()),
        "Seed_CI95_lower":
            mean_difference - margin,
        "Seed_CI95_upper":
            mean_difference + margin
    })

efficiency = pd.DataFrame(efficiency_records)

efficiency.to_csv(
    FINAL / "Step30G_Final_Parameter_Efficiency.csv",
    index=False
)

print("\n" + "=" * 100)
print("FINAL H128 VERSUS H256 COMPARISON")
print("=" * 100)

print(efficiency.round(7).to_string(index=False))

# ----------------------------------------------------------
# Publication table
# ----------------------------------------------------------

publication = summary.sort_values(
    ["Hidden_size", "Auxiliary"]
).copy()

for metric in ["MAE", "RMSE", "R2"]:

    publication[metric] = publication.apply(
        lambda r:
            f"{r['Mean_' + metric]:.4f} ± "
            f"{r['SD_' + metric]:.4f}",
        axis=1
    )

publication = publication[
    [
        "Hidden_size",
        "Auxiliary",
        "Parameters",
        "MAE",
        "RMSE",
        "R2",
        "Mean_gap",
        "Mean_best_epoch"
    ]
]

publication.to_csv(
    FINAL / "Step30G_Final_Publication_Table.csv",
    index=False,
    encoding="utf-8-sig"
)

best = summary.iloc[0]

print("\n" + "=" * 100)
print("FINAL STEP 30G SUMMARY")
print("=" * 100)

print("Extended GPU checkpoints verified:", len(results))
print("Final experimental runs:", len(final))
print("Final configurations:", len(summary))
print("Matched seed comparisons:", len(paired))

print("Best hidden dimension:", best["Hidden_size"])
print("Best auxiliary setting:", best["Auxiliary"])
print("Best mean RMSE:", best["Mean_RMSE"])
print("Best RMSE SD:", best["SD_RMSE"])
print("Best mean MAE:", best["Mean_MAE"])
print("Best mean R2:", best["Mean_R2"])

print(
    "Auxiliary supervision improvements:",
    int(paired["Improved"].sum()),
    "/",
    len(paired)
)

print(
    "Maximum training epochs used:",
    int(final["Epochs_run"].max())
)

print(
    "Runs reaching extended budget:",
    int((final["Epochs_run"] >= 600).sum())
)

print("Original results preserved: YES")
print("Models retrained: 0")
print("Test observations evaluated: 0")

print("\nSeed intervals measure training variability only.")

print("\nFINAL SAVED FILES")

for file in sorted(FINAL.glob("*.csv")):
    print(" -", file.name)

print("\nResults saved:", FINAL)
print("=" * 100)
print("STEP 30G COMPLETED")
print("=" * 100)
