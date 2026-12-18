import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

from pathlib import Path
import ast
import gc
import json
import hashlib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import joblib

from sklearn.metrics import r2_score

REV = Path(
    r"E:\Haque-Dissertation\DiMT-Net_Journal_Revision"
)

ROOT = (
    REV / "06_ML_Benchmarks" /
    "Step33_Final_Matched_Evaluation"
)

DATA = (
    ROOT / "Step33A_Data" /
    "Step33A_Final_Matched_Arrays.npz"
)

RESULTS = ROOT / "Step33B_Final_Results"

MODELS = (
    REV / "12_Trained_Models" /
    "Step33B_Final_Matched"
)

OUT = ROOT / "Step33C_Final_Verification"

OUT.mkdir(parents=True, exist_ok=True)

SOURCE = (
    REV / "13_Source_Code" /
    "Step26_Residual_GRU.py"
)

print("=" * 95)
print("STEP 33C: INDEPENDENT FINAL MODEL VERIFICATION")
print("=" * 95)

if not torch.cuda.is_available():
    raise RuntimeError("CUDA is unavailable.")

DEVICE = torch.device("cuda")

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

torch.use_deterministic_algorithms(True)

HIDDEN = 64
LAYERS = 2
DROPOUT = 0.20

print("GPU:", torch.cuda.get_device_name(0))
print("PyTorch:", torch.__version__)
print("Retraining: DISABLED")
print("Hyperparameter tuning: DISABLED")

# ----------------------------------------------------------
# 1. Load final protocol and results
# ----------------------------------------------------------

protocol = json.loads(
    (
        RESULTS / "Step33B_Frozen_Protocol.json"
    ).read_text(encoding="utf-8")
)

data_hash = hashlib.sha256(
    DATA.read_bytes()
).hexdigest()

if data_hash != protocol["data_sha256"]:
    raise ValueError("Final dataset hash mismatch.")

print("Final dataset SHA256: PASS")

runs = pd.read_csv(
    RESULTS / "Step33B_Individual_Runs.csv"
)

saved = pd.read_csv(
    RESULTS / "Step33B_All_Predictions.csv"
)

metrics = pd.read_csv(
    RESULTS / "Step33B_Target_Metrics.csv"
)

ranking = pd.read_csv(
    RESULTS / "Step33B_Final_21_Model_Ranking.csv"
)

schedule = pd.read_csv(
    RESULTS / "Step33B_Frozen_Epoch_Schedule.csv"
)

if len(runs) != 31:
    raise ValueError("Individual run count mismatch.")

if len(saved) != 49848:
    raise ValueError("Prediction count mismatch.")

if len(metrics) != 93:
    raise ValueError("Target metric count mismatch.")

if len(ranking) != 21:
    raise ValueError("Model ranking count mismatch.")

if saved.duplicated(
    ["Model", "Seed", "Target", "iso3", "Year"]
).any():
    raise ValueError("Duplicate prediction keys.")

print("Individual evaluations:", len(runs))
print("Saved predictions:", len(saved))
print("Target metrics:", len(metrics))
print("Distinct models:", len(ranking))

# ----------------------------------------------------------
# 2. Recover original architecture
# ----------------------------------------------------------

source = SOURCE.read_text(encoding="utf-8-sig")

tree = ast.parse(source)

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

print("Original residual GRU extraction: PASS")

# ----------------------------------------------------------
# 3. Evaluation arrays
# ----------------------------------------------------------

with np.load(DATA, allow_pickle=False) as a:

    X = a["X_val"]
    Y = a["Y_val"]

    previous = a["Previous_val"]

    history = a["History_val"]

    iso = a["ISO_val"].astype(str)

    year = a["Year_val"]

    targets = a["Primary_names"].tolist()

    D_train = a["Delta_train"].astype(np.float32)

    feature_mean = a["Training_mean"]
    feature_std = a["Training_std"]
    feature_median = a["Training_median"]

    feature_sets = {
        "F1_History": a["F1_indices"].tolist(),
        "F2_History_Controls": a["F2_indices"].tolist(),
        "F3_All": a["F3_indices"].tolist()
    }

if X.shape != (536, 5, 36):
    raise ValueError("Evaluation dataset mismatch.")

if set(year) != {2022, 2023, 2024}:
    raise ValueError("Evaluation years mismatch.")

print("Evaluation observations:", len(Y))
print("Evaluation years:", np.unique(year))

# ----------------------------------------------------------
# 4. Verification utilities
# ----------------------------------------------------------

records = []
reproduced_targets = []

METRIC_TOL = 1e-5
PRED_TOL = 1e-4

def extract_features(indices):

    channels = indices + [
        i + 18 for i in indices
    ]

    return np.ascontiguousarray(
        X[:, :, channels],
        dtype=np.float32
    )


def verify(name, seed, prediction, family):

    prediction = np.asarray(
        prediction,
        dtype=float
    )

    if prediction.shape != Y.shape:
        raise ValueError("Prediction dimension mismatch.")

    if not np.isfinite(prediction).all():
        raise ValueError("Non-finite prediction.")

    original = saved[
        (saved["Model"] == name) &
        (saved["Seed"] == seed)
    ]

    if len(original) != 1608:
        raise ValueError(
            f"Prediction count mismatch: {name}"
        )

    original_run = runs[
        (runs["Model"] == name) &
        (runs["Seed"] == seed)
    ]

    if len(original_run) != 1:
        raise ValueError("Run identifier mismatch.")

    original_run = original_run.iloc[0]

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

    prediction_errors = []
    actual_errors = []
    target_errors = []

    for j, target in enumerate(targets):

        reconstructed = pd.DataFrame({
            "iso3": iso,
            "Year": year,
            "Reproduced_actual": Y[:, j],
            "Reproduced_prediction": prediction[:, j]
        })

        reference = original[
            original["Target"] == target
        ][
            [
                "iso3", "Year",
                "Actual", "Predicted"
            ]
        ]

        matched = reconstructed.merge(
            reference,
            on=["iso3", "Year"],
            how="inner",
            validate="one_to_one"
        )

        if len(matched) != 536:
            raise ValueError("Country-year alignment failed.")

        prediction_errors.append(
            np.max(
                np.abs(
                    matched["Reproduced_prediction"] -
                    matched["Predicted"]
                )
            )
        )

        actual_errors.append(
            np.max(
                np.abs(
                    matched["Reproduced_actual"] -
                    matched["Actual"]
                )
            )
        )

        target_reference = metrics[
            (metrics["Model"] == name) &
            (metrics["Seed"] == seed) &
            (metrics["Target"] == target)
        ]

        if len(target_reference) != 1:
            raise ValueError("Target metric key mismatch.")

        target_reference = target_reference.iloc[0]

        target_errors.extend([
            abs(mae[j] - target_reference["MAE"]),
            abs(rmse[j] - target_reference["RMSE"]),
            abs(r2[j] - target_reference["R2"])
        ])

        reproduced_targets.append({
            "Model": name,
            "Family": family,
            "Seed": seed,
            "Target": target,
            "MAE": mae[j],
            "RMSE": rmse[j],
            "R2": r2[j]
        })

    rmse_diff = abs(
        rmse.mean() - original_run["Mean_RMSE"]
    )

    mae_diff = abs(
        mae.mean() - original_run["Mean_MAE"]
    )

    r2_diff = abs(
        r2.mean() - original_run["Mean_R2"]
    )

    passed = bool(
        rmse_diff <= METRIC_TOL
        and mae_diff <= METRIC_TOL
        and r2_diff <= METRIC_TOL
        and max(prediction_errors) <= PRED_TOL
        and max(actual_errors) <= 1e-6
        and max(target_errors) <= METRIC_TOL
    )

    records.append({
        "Model": name,
        "Family": family,
        "Seed": seed,
        "Original_RMSE": original_run["Mean_RMSE"],
        "Reproduced_RMSE": rmse.mean(),
        "RMSE_difference": rmse_diff,
        "MAE_difference": mae_diff,
        "R2_difference": r2_diff,
        "Maximum_prediction_difference":
            max(prediction_errors),
        "Maximum_actual_difference":
            max(actual_errors),
        "Maximum_target_metric_difference":
            max(target_errors),
        "Prediction_records": len(original),
        "Verified": passed
    })

    print(
        f"{len(records):02d}/31 | "
        f"{name:<43} | "
        f"Seed {seed:5d} | "
        f"{'PASS' if passed else 'CHECK'}",
        flush=True
    )

# ----------------------------------------------------------
# 5. Reference forecasts
# ----------------------------------------------------------

print("\nREFERENCE FORECAST VERIFICATION")

verify(
    "Persistence",
    -1,
    previous,
    "Conventional"
)

verify(
    "Moving_Average_3Y",
    -1,
    history[:, -3:, :].mean(axis=1),
    "Conventional"
)

for order in [1, 3]:

    estimators = joblib.load(
        MODELS / f"AR{order}.joblib"
    )

    if len(estimators) != 3:
        raise ValueError("AR estimator count mismatch.")

    prediction = np.zeros_like(
        Y,
        dtype=float
    )

    for j, estimator in enumerate(estimators):

        inputs = history[
            :, -order:, j
        ][:, ::-1]

        prediction[:, j] = estimator.predict(
            inputs
        )

    verify(
        f"AR({order})",
        -1,
        prediction,
        "Conventional"
    )

# ----------------------------------------------------------
# 6. Conventional machine-learning verification
# ----------------------------------------------------------

print("\nCONVENTIONAL MODEL VERIFICATION")

for feature_name, indices in feature_sets.items():

    inputs = extract_features(
        indices
    ).reshape(len(X), -1)

    for objective in ["Direct", "Residual"]:

        for family in ["Ridge", "RandomForest"]:

            name = (
                f"{family}_{objective}_{feature_name}"
            )

            model = joblib.load(
                MODELS / f"{name}.joblib"
            )

            prediction = model.predict(inputs)

            if objective == "Residual":
                prediction = previous + prediction

            verify(
                name,
                -1,
                prediction,
                "Conventional"
            )

            del model

# ----------------------------------------------------------
# 7. Neural checkpoint verification
# ----------------------------------------------------------

print("\nNEURAL GPU CHECKPOINT VERIFICATION")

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

epoch_map = schedule.set_index(
    "Model"
)["Final_epochs"].to_dict()

for name, (indices, auxiliary) in experiments.items():

    inputs = extract_features(indices)

    for seed in [42, 123, 2024]:

        path = MODELS / f"{name}_Seed{seed}.pt"

        checkpoint = torch.load(
            path,
            map_location="cpu",
            weights_only=True
        )

        if checkpoint["model_name"] != name:
            raise ValueError("Neural model mismatch.")

        if checkpoint["seed"] != seed:
            raise ValueError("Neural seed mismatch.")

        if checkpoint["indices"] != indices:
            raise ValueError("Feature selection mismatch.")

        if checkpoint["auxiliary"] != auxiliary:
            raise ValueError("Auxiliary configuration mismatch.")

        if checkpoint["hidden_size"] != HIDDEN:
            raise ValueError("Hidden size mismatch.")

        if checkpoint["layers"] != LAYERS:
            raise ValueError("Layer count mismatch.")

        if checkpoint["epochs"] != int(epoch_map[name]):
            raise ValueError("Frozen training epoch mismatch.")

        if checkpoint["epochs"] != int(
            protocol["epochs"][name]
        ):
            raise ValueError("Protocol epoch mismatch.")

        for key, reference in [
            ("feature_mean", feature_mean),
            ("feature_std", feature_std),
            ("feature_median", feature_median),
            ("delta_mean", D_train.mean(axis=0)),
            ("delta_std", D_train.std(axis=0))
        ]:

            if not np.allclose(
                checkpoint[key].numpy(),
                reference,
                atol=1e-7,
                rtol=1e-7
            ):
                raise ValueError(
                    f"Scaling mismatch: {key}"
                )

        model = ResidualGRU(inputs.shape[2])

        model.load_state_dict(
            checkpoint["model_state"],
            strict=True
        )

        model = model.to(DEVICE)

        model.eval()

        with torch.inference_mode():

            tensor = torch.from_numpy(
                inputs
            ).to(DEVICE)

            delta, _ = model(tensor)

            delta = delta.cpu().numpy()

        prediction = (
            previous
            + delta * checkpoint["delta_std"].numpy()
            + checkpoint["delta_mean"].numpy()
        )

        verify(
            name,
            seed,
            prediction,
            "Neural"
        )

        del model, checkpoint, tensor

        gc.collect()

        torch.cuda.empty_cache()

# ----------------------------------------------------------
# 8. Consolidate verification results
# ----------------------------------------------------------

verification = pd.DataFrame(records)

reproduced = pd.DataFrame(reproduced_targets)

verification.to_csv(
    OUT / "Step33C_All_Model_Verification.csv",
    index=False
)

reproduced.to_csv(
    OUT / "Step33C_Reproduced_Target_Metrics.csv",
    index=False
)

summary = verification.groupby(
    "Family",
    as_index=False
).agg(
    Evaluations=("Verified", "size"),
    Verified=("Verified", "sum"),
    Predictions=("Prediction_records", "sum"),
    Maximum_RMSE_difference=("RMSE_difference", "max"),
    Maximum_prediction_difference=(
        "Maximum_prediction_difference", "max"
    )
)

summary["Failed"] = (
    summary["Evaluations"] -
    summary["Verified"]
)

summary.to_csv(
    OUT / "Step33C_Verification_Summary.csv",
    index=False
)

print("\n" + "=" * 105)
print("FINAL MODEL VERIFICATION SUMMARY")
print("=" * 105)

print(summary.to_string(index=False))

if len(verification) != 31:
    raise ValueError("Incomplete verification.")

if len(reproduced) != 93:
    raise ValueError("Incomplete target metrics.")

if verification["Prediction_records"].sum() != 49848:
    raise ValueError("Incomplete prediction coverage.")

if not verification["Verified"].all():

    print("\nFAILED VERIFICATIONS")

    print(
        verification[
            ~verification["Verified"]
        ].to_string(index=False)
    )

    raise SystemExit(1)

# ----------------------------------------------------------
# 9. Independent ranking reproduction
# ----------------------------------------------------------

reproduced_ranking = reproduced.groupby(
    "Model",
    as_index=False
).agg(
    Reproduced_MAE=("MAE", "mean"),
    Reproduced_RMSE=("RMSE", "mean"),
    Reproduced_R2=("R2", "mean")
)

comparison = ranking.merge(
    reproduced_ranking,
    on="Model",
    how="inner",
    validate="one_to_one"
)

if len(comparison) != 21:
    raise ValueError("Ranking coverage mismatch.")

comparison["RMSE_difference"] = abs(
    comparison["Mean_RMSE"] -
    comparison["Reproduced_RMSE"]
)

comparison["MAE_difference"] = abs(
    comparison["Mean_MAE"] -
    comparison["Reproduced_MAE"]
)

comparison["R2_difference"] = abs(
    comparison["Mean_R2"] -
    comparison["Reproduced_R2"]
)

comparison["Reproduced_rank"] = comparison[
    "Reproduced_RMSE"
].rank(method="min").astype(int)

comparison["Rank_match"] = (
    comparison["RMSE_rank"] ==
    comparison["Reproduced_rank"]
)

comparison.to_csv(
    OUT / "Step33C_Final_Ranking_Reproduction.csv",
    index=False
)

print("\n" + "=" * 105)
print("INDEPENDENT 21-MODEL RANKING REPRODUCTION")
print("=" * 105)

print(
    comparison[
        [
            "Model",
            "RMSE_rank",
            "Reproduced_rank",
            "Mean_RMSE",
            "Reproduced_RMSE",
            "RMSE_difference",
            "Rank_match"
        ]
    ].sort_values(
        "RMSE_rank"
    ).to_string(index=False)
)

if not comparison["Rank_match"].all():
    raise ValueError("Ranking reproduction mismatch.")

if (
    comparison[
        [
            "RMSE_difference",
            "MAE_difference",
            "R2_difference"
        ]
    ].to_numpy().max() > METRIC_TOL
):
    raise ValueError("Aggregate metric mismatch.")

# ----------------------------------------------------------
# 10. Generate verified prediction-file fingerprint
# ----------------------------------------------------------

prediction_hash = hashlib.sha256(
    (
        RESULTS / "Step33B_All_Predictions.csv"
    ).read_bytes()
).hexdigest()

manifest = {
    "Verified": True,
    "Models": 21,
    "Individual_evaluations": 31,
    "Predictions": 49848,
    "Target_metrics": 93,
    "Prediction_SHA256": prediction_hash,
    "Data_SHA256": data_hash,
    "Evaluation_years": [2022, 2023, 2024],
    "Retraining": False
}

(
    OUT / "Step33C_Verified_Manifest.json"
).write_text(
    json.dumps(manifest, indent=2),
    encoding="utf-8"
)

print("\n" + "=" * 95)
print("FINAL STEP 33C SUMMARY")
print("=" * 95)

print("Distinct models verified:", len(comparison))

print(
    "Individual evaluations verified:",
    int(verification["Verified"].sum())
)

print(
    "Prediction records verified:",
    int(verification["Prediction_records"].sum())
)

print("Target metrics verified:", len(reproduced))

print(
    "Ranking matches:",
    int(comparison["Rank_match"].sum()),
    "/ 21"
)

for column in [
    "RMSE_difference",
    "MAE_difference",
    "R2_difference",
    "Maximum_prediction_difference",
    "Maximum_actual_difference",
    "Maximum_target_metric_difference"
]:

    print(
        f"Maximum {column}:",
        verification[column].max()
    )

print("Prediction SHA256:", prediction_hash)

print("Original predictions preserved: YES")
print("Models retrained: 0")
print("Hyperparameter tuning: 0")

print("Results saved:", OUT)

print("\nPASS: ALL FINAL FORECASTING MODELS VERIFIED")
print("=" * 95)
print("STEP 33C COMPLETED")
print("=" * 95)
