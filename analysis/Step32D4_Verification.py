import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

from pathlib import Path
import ast
import gc
import hashlib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.metrics import r2_score

REV = Path(
    r"E:\Haque-Dissertation\DiMT-Net_Journal_Revision"
)

ROOT = (
    REV / "06_ML_Benchmarks" /
    "Step32_Rolling_Origin"
)

DATA = ROOT / "Fold_Data"

NEURAL = (
    ROOT / "Step32D_Neural_Validation" /
    "Step32D3_Results"
)

MODELS = (
    REV / "12_Trained_Models" /
    "Step32D3_Rolling_Neural"
)

CONVENTIONAL = (
    ROOT / "Step32C_Conventional_Benchmarks"
)

OUT = ROOT / "Step32D4_Final_Verification"

OUT.mkdir(parents=True, exist_ok=True)

SOURCE = (
    REV / "13_Source_Code" /
    "Step26_Residual_GRU.py"
)

print("=" * 95)
print("STEP 32D.4: GPU VERIFICATION AND CONSOLIDATED RANKING")
print("=" * 95)

if not torch.cuda.is_available():
    raise RuntimeError("CUDA unavailable.")

DEVICE = torch.device("cuda")

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

torch.use_deterministic_algorithms(True)

HIDDEN = 64
LAYERS = 2
DROPOUT = 0.20

print("GPU:", torch.cuda.get_device_name(0))
print("PyTorch:", torch.__version__)
print("Expected checkpoints: 60")
print("Training: DISABLED")
print("Test evaluation: DISABLED")

# ----------------------------------------------------------
# 1. Recover original neural architecture
# ----------------------------------------------------------

text = SOURCE.read_text(encoding="utf-8-sig")

source_hash = hashlib.sha256(
    text.encode("utf-8")
).hexdigest()

tree = ast.parse(text)

nodes = [
    node for node in tree.body
    if isinstance(node, ast.ClassDef)
    and node.name == "ResidualGRU"
]

if len(nodes) != 1:
    raise RuntimeError("Architecture extraction failed.")

module = ast.Module(
    body=nodes,
    type_ignores=[]
)

exec(
    compile(module, str(SOURCE), "exec"),
    globals()
)

print("Original architecture extraction: PASS")

# ----------------------------------------------------------
# 2. Load saved records
# ----------------------------------------------------------

runs = pd.read_csv(
    NEURAL / "Step32D3_Individual_Runs.csv"
)

saved = pd.read_csv(
    NEURAL / "Step32D3_All_Predictions.csv"
)

target_metrics = pd.read_csv(
    NEURAL / "Step32D3_Target_Metrics.csv"
)

if len(runs) != 60:
    raise ValueError("Expected 60 neural evaluations.")

if len(saved) != 96300:
    raise ValueError("Expected 96300 predictions.")

if len(target_metrics) != 180:
    raise ValueError("Expected 180 target metrics.")

if saved["Year"].max() > 2021:
    raise ValueError("Test observations detected.")

experiments = {
    "M1_History": (
        [15, 16, 17], False
    ),
    "M2_History_Controls": (
        list(range(6, 18)), False
    ),
    "M3_All_NoAux": (
        list(range(18)), False
    ),
    "M4_All_Aux": (
        list(range(18)), True
    ),
    "M5_History_Controls_Aux": (
        list(range(6, 18)), True
    )
}

expected = {
    (fold, model, seed)
    for fold in [1, 2, 3, 4]
    for model in experiments
    for seed in [42, 123, 2024]
}

observed = set(
    zip(
        runs["Fold"],
        runs["Model"],
        runs["Seed"]
    )
)

if expected != observed:
    raise ValueError("Experimental design mismatch.")

if runs["Run_ID"].duplicated().any():
    raise ValueError("Duplicate run identifiers.")

print("Experimental design verification: PASS")

verification = []
reproduced_metrics = []

METRIC_TOL = 1e-5
PREDICTION_TOL = 1e-4

# ----------------------------------------------------------
# 3. Independently reconstruct all predictions
# ----------------------------------------------------------

for fold in [1, 2, 3, 4]:

    file = DATA / f"Step32B_Fold{fold}.npz"

    data_hash = hashlib.sha256(
        file.read_bytes()
    ).hexdigest()

    with np.load(file, allow_pickle=False) as a:

        X = a["X_val"]
        Y = a["Y_val"]
        previous = a["Previous_val"]

        iso = a["ISO_val"].astype(str)
        year = a["Year_val"]

        names = a["Primary_names"].tolist()

        delta_train = a["Delta_train"].astype(
            np.float32
        )

        feature_mean = a["Training_mean"]
        feature_std = a["Training_std"]
        feature_median = a["Training_median"]

    if year.max() > 2021:
        raise ValueError("Reserved test period detected.")

    selected_runs = runs[
        runs["Fold"] == fold
    ]

    print("\n" + "=" * 75)
    print("VERIFYING FOLD", fold)
    print("=" * 75)

    for _, row in selected_runs.iterrows():

        run_id = row["Run_ID"]

        name = row["Model"]

        seed = int(row["Seed"])

        indices, auxiliary = experiments[name]

        record = {
            "Run_ID": run_id,
            "Fold": fold,
            "Model": name,
            "Seed": seed,
            "Verified": False,
            "Error": ""
        }

        try:

            checkpoint = torch.load(
                MODELS / f"{run_id}.pt",
                map_location="cpu",
                weights_only=True
            )

            if checkpoint["model_name"] != name:
                raise ValueError("Model name mismatch.")

            if checkpoint["fold"] != fold:
                raise ValueError("Fold mismatch.")

            if checkpoint["seed"] != seed:
                raise ValueError("Seed mismatch.")

            if checkpoint["hidden_size"] != HIDDEN:
                raise ValueError("Hidden size mismatch.")

            if checkpoint["layers"] != LAYERS:
                raise ValueError("Layer count mismatch.")

            if checkpoint["indices"] != indices:
                raise ValueError("Feature indices mismatch.")

            if checkpoint["auxiliary"] != auxiliary:
                raise ValueError("Auxiliary setting mismatch.")

            if checkpoint["selected_epoch"] != int(
                row["Selected_epoch"]
            ):
                raise ValueError("Epoch mismatch.")

            if checkpoint["source_hash"] != source_hash:
                raise ValueError("Architecture hash mismatch.")

            if row["Data_hash"] != data_hash:
                raise ValueError("Fold data hash mismatch.")

            for key, reference in [
                ("feature_mean", feature_mean),
                ("feature_std", feature_std),
                ("feature_median", feature_median)
            ]:

                if not np.allclose(
                    checkpoint[key].numpy(),
                    reference,
                    atol=1e-7,
                    rtol=1e-7
                ):
                    raise ValueError(f"{key} mismatch.")

            d_mean = checkpoint["delta_mean"].numpy()

            d_std = checkpoint["delta_std"].numpy()

            if not np.allclose(
                d_mean,
                delta_train.mean(axis=0),
                atol=1e-7
            ):
                raise ValueError("Delta mean mismatch.")

            if not np.allclose(
                d_std,
                delta_train.std(axis=0),
                atol=1e-7
            ):
                raise ValueError("Delta SD mismatch.")

            channels = indices + [
                i + 18 for i in indices
            ]

            X_selected = np.ascontiguousarray(
                X[:, :, channels],
                dtype=np.float32
            )

            model = ResidualGRU(
                len(channels)
            )

            model.load_state_dict(
                checkpoint["model_state"],
                strict=True
            )

            model = model.to(DEVICE)

            model.eval()

            with torch.inference_mode():

                tensor = torch.from_numpy(
                    X_selected
                ).to(DEVICE)

                delta, _ = model(tensor)

                delta = delta.cpu().numpy()

            prediction = (
                previous +
                delta * d_std +
                d_mean
            )

            if not np.isfinite(prediction).all():
                raise ValueError("Invalid prediction.")

            mae = np.mean(
                np.abs(Y - prediction),
                axis=0
            )

            rmse = np.sqrt(
                np.mean(
                    (Y - prediction) ** 2,
                    axis=0
                )
            )

            r2 = r2_score(
                Y,
                prediction,
                multioutput="raw_values"
            )

            rmse_difference = abs(
                rmse.mean() - row["Mean_RMSE"]
            )

            mae_difference = abs(
                mae.mean() - row["Mean_MAE"]
            )

            r2_difference = abs(
                r2.mean() - row["Mean_R2"]
            )

            prediction_differences = []
            actual_differences = []
            target_differences = []

            stored = saved[
                saved["Run_ID"] == run_id
            ]

            if len(stored) != len(Y) * 3:
                raise ValueError("Prediction count mismatch.")

            for j, target in enumerate(names):

                reconstructed = pd.DataFrame({
                    "iso3": iso,
                    "Year": year,
                    "GPU_actual": Y[:, j],
                    "GPU_prediction": prediction[:, j]
                })

                original = stored[
                    stored["Target"] == target
                ][
                    [
                        "iso3",
                        "Year",
                        "Actual",
                        "Predicted"
                    ]
                ]

                matched = reconstructed.merge(
                    original,
                    on=["iso3", "Year"],
                    how="inner",
                    validate="one_to_one"
                )

                if len(matched) != len(Y):
                    raise ValueError("Prediction key mismatch.")

                prediction_differences.append(
                    np.max(
                        np.abs(
                            matched["GPU_prediction"] -
                            matched["Predicted"]
                        )
                    )
                )

                actual_differences.append(
                    np.max(
                        np.abs(
                            matched["GPU_actual"] -
                            matched["Actual"]
                        )
                    )
                )

                reference_metric = target_metrics[
                    (target_metrics["Run_ID"] == run_id) &
                    (target_metrics["Target"] == target)
                ]

                if len(reference_metric) != 1:
                    raise ValueError("Target metric mismatch.")

                reference_metric = reference_metric.iloc[0]

                target_differences.extend([
                    abs(mae[j] - reference_metric["MAE"]),
                    abs(rmse[j] - reference_metric["RMSE"]),
                    abs(r2[j] - reference_metric["R2"])
                ])

                reproduced_metrics.append({
                    "Fold": fold,
                    "Model": name,
                    "Seed": seed,
                    "Target": target,
                    "MAE": mae[j],
                    "RMSE": rmse[j],
                    "R2": r2[j]
                })

            maximum_prediction = max(
                prediction_differences
            )

            maximum_actual = max(
                actual_differences
            )

            maximum_target_metric = max(
                target_differences
            )

            passed = bool(
                rmse_difference <= METRIC_TOL
                and mae_difference <= METRIC_TOL
                and r2_difference <= METRIC_TOL
                and maximum_target_metric <= METRIC_TOL
                and maximum_prediction <= PREDICTION_TOL
                and maximum_actual <= 1e-6
            )

            record.update({
                "Original_RMSE": row["Mean_RMSE"],
                "GPU_RMSE": rmse.mean(),
                "RMSE_difference": rmse_difference,
                "MAE_difference": mae_difference,
                "R2_difference": r2_difference,
                "Maximum_target_metric_difference":
                    maximum_target_metric,
                "Maximum_prediction_difference":
                    maximum_prediction,
                "Maximum_actual_difference":
                    maximum_actual,
                "Verified": passed,
                "Error": "" if passed else "Tolerance exceeded"
            })

            del model, tensor, checkpoint

        except Exception as exc:

            record["Error"] = str(exc)

        verification.append(record)

        print(
            f"{len(verification):02d}/60 | "
            f"{run_id} | "
            f"{'PASS' if record['Verified'] else 'CHECK'}"
        )

        if record["Error"]:
            print("Reason:", record["Error"])

        gc.collect()
        torch.cuda.empty_cache()

# ----------------------------------------------------------
# 4. Verification summary
# ----------------------------------------------------------

verification = pd.DataFrame(verification)

verification.to_csv(
    OUT / "Step32D4_GPU_Verification.csv",
    index=False
)

verification_summary = verification.groupby(
    "Model",
    as_index=False
).agg(
    Checkpoints=("Verified", "size"),
    Verified=("Verified", "sum")
)

verification_summary["Failed"] = (
    verification_summary["Checkpoints"] -
    verification_summary["Verified"]
)

verification_summary.to_csv(
    OUT / "Step32D4_Verification_Summary.csv",
    index=False
)

print("\n" + "=" * 95)
print("FINAL CHECKPOINT VERIFICATION")
print("=" * 95)

print(verification_summary.to_string(index=False))

print("\nTotal:", len(verification))
print("Verified:", int(verification["Verified"].sum()))
print("Failed:", int((~verification["Verified"]).sum()))

for column in [
    "RMSE_difference",
    "MAE_difference",
    "R2_difference",
    "Maximum_target_metric_difference",
    "Maximum_prediction_difference",
    "Maximum_actual_difference"
]:

    if column in verification.columns:

        print(
            f"Maximum {column}:",
            verification[column].max()
        )

if not verification["Verified"].all():

    print("\nCHECKPOINTS REQUIRING INVESTIGATION")

    print(
        verification.loc[
            ~verification["Verified"],
            ["Run_ID", "Error"]
        ].to_string(index=False)
    )

    raise SystemExit(1)

print("\nPASS: ALL 60 CHECKPOINTS VERIFIED")

reproduced_metrics = pd.DataFrame(
    reproduced_metrics
)

reproduced_metrics.to_csv(
    OUT / "Step32D4_Reproduced_Target_Metrics.csv",
    index=False
)

# ----------------------------------------------------------
# 5. Consolidate conventional and neural results
# ----------------------------------------------------------

conventional = pd.read_csv(
    CONVENTIONAL / "Step32C_Fold_Metrics.csv"
)

conventional = conventional[
    [
        "Fold",
        "Model",
        "Mean_MAE",
        "Mean_RMSE",
        "Mean_R2"
    ]
].copy()

conventional["Family"] = "Conventional"

neural = reproduced_metrics.groupby(
    ["Fold", "Model"],
    as_index=False
).agg(
    Mean_MAE=("MAE", "mean"),
    Mean_RMSE=("RMSE", "mean"),
    Mean_R2=("R2", "mean")
)

neural["Family"] = "Neural"

combined = pd.concat(
    [conventional, neural],
    ignore_index=True
)

if len(combined) != 84:
    raise ValueError("Expected 84 model-fold records.")

if combined["Model"].nunique() != 21:
    raise ValueError("Expected 21 forecasting models.")

if combined.duplicated(
    ["Fold", "Model"]
).any():
    raise ValueError("Duplicate model-fold records.")

if not (
    combined.groupby("Model")["Fold"].nunique() == 4
).all():
    raise ValueError("Incomplete fold coverage.")

combined.to_csv(
    OUT / "Step32D4_All_Fold_Metrics.csv",
    index=False
)

# ----------------------------------------------------------
# 6. Combined ranking
# ----------------------------------------------------------

ranking = combined.groupby(
    ["Model", "Family"],
    as_index=False
).agg(
    Folds=("Fold", "nunique"),
    Mean_MAE=("Mean_MAE", "mean"),
    Mean_RMSE=("Mean_RMSE", "mean"),
    SD_RMSE=("Mean_RMSE", "std"),
    Mean_R2=("Mean_R2", "mean")
)

ranking["RMSE_rank"] = ranking[
    "Mean_RMSE"
].rank(method="min").astype(int)

ranking["MAE_rank"] = ranking[
    "Mean_MAE"
].rank(method="min").astype(int)

ranking = ranking.sort_values(
    "RMSE_rank"
).reset_index(drop=True)

persistence = ranking.loc[
    ranking["Model"] == "Persistence"
].iloc[0]

ranking["RMSE_gain_vs_persistence_pct"] = (
    100 *
    (
        persistence["Mean_RMSE"] -
        ranking["Mean_RMSE"]
    ) / persistence["Mean_RMSE"]
)

ranking["MAE_gain_vs_persistence_pct"] = (
    100 *
    (
        persistence["Mean_MAE"] -
        ranking["Mean_MAE"]
    ) / persistence["Mean_MAE"]
)

ranking.to_csv(
    OUT / "Step32D4_Final_21_Model_Ranking.csv",
    index=False
)

print("\n" + "=" * 120)
print("FINAL CONSOLIDATED ROLLING-ORIGIN RANKING")
print("=" * 120)

print(
    ranking[
        [
            "RMSE_rank",
            "MAE_rank",
            "Model",
            "Mean_MAE",
            "Mean_RMSE",
            "SD_RMSE",
            "Mean_R2",
            "RMSE_gain_vs_persistence_pct"
        ]
    ].round(7).to_string(index=False)
)

# ----------------------------------------------------------
# 7. Fold-specific comparisons
# ----------------------------------------------------------

matrix = combined.pivot(
    index="Model",
    columns="Fold",
    values="Mean_RMSE"
)

matrix = matrix.loc[ranking["Model"]]

matrix.to_csv(
    OUT / "Step32D4_21_Model_RMSE_By_Fold.csv"
)

print("\n" + "=" * 100)
print("RMSE BY HISTORICAL VALIDATION PERIOD")
print("=" * 100)

print(matrix.round(7).to_string())

# ----------------------------------------------------------
# 8. Comparison of best-performing models
# ----------------------------------------------------------

best_by_fold = combined.loc[
    combined.groupby("Fold")[
        "Mean_RMSE"
    ].idxmin()
].copy()

best_by_fold.to_csv(
    OUT / "Step32D4_Best_Model_By_Fold.csv",
    index=False
)

print("\nBEST MODEL BY FOLD")

print(
    best_by_fold.round(7).to_string(index=False)
)

# ----------------------------------------------------------
# 9. Final summary
# ----------------------------------------------------------

print("\n" + "=" * 95)
print("FINAL STEP 32D.4 SUMMARY")
print("=" * 95)

print("Neural checkpoints verified:", len(verification))
print("Neural prediction records:", len(saved))
print("Conventional models:", conventional["Model"].nunique())
print("Neural models:", neural["Model"].nunique())
print("Combined forecasting models:", len(ranking))
print("Model-fold evaluations:", len(combined))

print(
    "Best RMSE model:",
    ranking.iloc[0]["Model"]
)

print(
    "Best mean RMSE:",
    ranking.iloc[0]["Mean_RMSE"]
)

best_mae = ranking.sort_values(
    "Mean_MAE"
).iloc[0]

print("Best MAE model:", best_mae["Model"])
print("Best mean MAE:", best_mae["Mean_MAE"])

print(
    "Models improving persistence RMSE:",
    int(
        (
            ranking["RMSE_gain_vs_persistence_pct"] > 0
        ).sum()
    )
)

print(
    "Models improving persistence MAE:",
    int(
        (
            ranking["MAE_gain_vs_persistence_pct"] > 0
        ).sum()
    )
)

print("Training performed: NO")
print("Test observations evaluated: 0")
print("Results saved:", OUT)

print("=" * 95)
print("STEP 32D.4 COMPLETED")
print("=" * 95)
