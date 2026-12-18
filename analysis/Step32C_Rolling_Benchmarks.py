from pathlib import Path
import ast
import numpy as np
import pandas as pd

from sklearn.linear_model import (
    LinearRegression,
    Ridge
)

from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

REV = Path(
    r"E:\Haque-Dissertation\DiMT-Net_Journal_Revision"
)

ROOT = (
    REV / "06_ML_Benchmarks" /
    "Step32_Rolling_Origin"
)

DATA = ROOT / "Fold_Data"

OUT = ROOT / "Step32C_Conventional_Benchmarks"

OUT.mkdir(parents=True, exist_ok=True)

SOURCE = (
    REV / "13_Source_Code" /
    "Step25_Matched_AR_Benchmarks.py"
)

print("=" * 95)
print("STEP 32C: ROLLING-ORIGIN CONVENTIONAL BENCHMARKS")
print("=" * 95)

print("Folds: 4")
print("Validation period: 2010-2021")
print("Test evaluation: DISABLED")

# ----------------------------------------------------------
# 1. Extract original model hyperparameters
# ----------------------------------------------------------

source = SOURCE.read_text(encoding="utf-8-sig")

tree = ast.parse(source)

constants = {}

for node in tree.body:

    if isinstance(node, ast.Assign):

        for target in node.targets:

            if isinstance(target, ast.Name):

                try:
                    constants[target.id] = ast.literal_eval(
                        node.value
                    )
                except (ValueError, TypeError):
                    pass

def extract_value(node):

    if isinstance(node, ast.Name):

        if node.id not in constants:
            raise ValueError(
                f"Unresolved configuration: {node.id}"
            )

        return constants[node.id]

    return ast.literal_eval(node)

def extract_parameters(class_name):

    calls = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == class_name
    ]

    if len(calls) != 1:

        for call in calls:
            print(ast.unparse(call))

        raise ValueError(
            f"Expected one {class_name} configuration."
        )

    call = calls[0]

    if call.args:
        raise ValueError(
            f"Unexpected positional settings for {class_name}"
        )

    return {
        kw.arg: extract_value(kw.value)
        for kw in call.keywords
    }

ridge_params = extract_parameters("Ridge")

forest_params = extract_parameters(
    "RandomForestRegressor"
)

print("\nORIGINAL MODEL CONFIGURATIONS")
print("Ridge:", ridge_params)
print("Random Forest:", forest_params)

if forest_params.get("random_state") is None:
    raise ValueError(
        "Random Forest random seed is not fixed."
    )

settings = []

for name, parameters in [
    ("Ridge", ridge_params),
    ("RandomForest", forest_params)
]:

    for key, value in parameters.items():

        settings.append({
            "Model": name,
            "Parameter": key,
            "Value": str(value)
        })

pd.DataFrame(settings).to_csv(
    OUT / "Step32C_Original_Hyperparameters.csv",
    index=False
)

# ----------------------------------------------------------
# 2. Metric calculation
# ----------------------------------------------------------

metric_records = []
prediction_frames = []
fold_records = []
tolerance_records = []

def evaluate(
    fold,
    model_name,
    actual,
    predicted,
    iso,
    years,
    targets
):

    actual = np.asarray(actual, dtype=float)

    predicted = np.asarray(
        predicted,
        dtype=float
    )

    if actual.shape != predicted.shape:
        raise ValueError("Prediction shape mismatch.")

    if not np.isfinite(predicted).all():
        raise ValueError(
            f"Invalid prediction: {model_name}"
        )

    local = []

    for j, target in enumerate(targets):

        y = actual[:, j]
        p = predicted[:, j]

        record = {
            "Fold": fold,
            "Model": model_name,
            "Target": target,
            "N": len(y),
            "MAE": mean_absolute_error(y, p),
            "RMSE": np.sqrt(
                mean_squared_error(y, p)
            ),
            "R2": r2_score(y, p),
            "Bias": np.mean(p - y)
        }

        metric_records.append(record)
        local.append(record)

        prediction_frames.append(
            pd.DataFrame({
                "Fold": fold,
                "Model": model_name,
                "Target": target,
                "iso3": iso,
                "Year": years,
                "Actual": y,
                "Predicted": p,
                "Error": p - y,
                "Absolute_error": np.abs(p - y),
                "Squared_error": (p - y) ** 2
            })
        )

    metrics = pd.DataFrame(local)

    result = {
        "Fold": fold,
        "Model": model_name,
        "Validation_N": len(actual),
        "Mean_MAE": metrics["MAE"].mean(),
        "Mean_RMSE": metrics["RMSE"].mean(),
        "Mean_R2": metrics["R2"].mean(),
        "Mean_Bias": metrics["Bias"].mean()
    }

    fold_records.append(result)

    print(
        f"{model_name:<43}"
        f" RMSE={result['Mean_RMSE']:.7f}"
        f" MAE={result['Mean_MAE']:.7f}"
        f" R2={result['Mean_R2']:.7f}"
    )

# ----------------------------------------------------------
# 3. Matched feature extraction
# ----------------------------------------------------------

def select_features(X, indices):

    indices = np.asarray(indices, dtype=int)

    channels = np.concatenate([
        indices,
        indices + 18
    ])

    selected = X[:, :, channels]

    return selected.reshape(
        len(selected),
        -1
    )

# ----------------------------------------------------------
# 4. Rolling-origin estimation
# ----------------------------------------------------------

expected_sizes = {
    1: (885, 532),
    2: (1417, 534),
    3: (1951, 537),
    4: (2488, 537)
}

persistence_reference = {
    1: 0.26664591,
    2: 0.20414219,
    3: 0.25047965,
    4: 0.37102218
}

for fold in [1, 2, 3, 4]:

    print("\n" + "=" * 95)
    print("ROLLING-ORIGIN FOLD", fold)
    print("=" * 95)

    file = DATA / f"Step32B_Fold{fold}.npz"

    with np.load(
        file,
        allow_pickle=False
    ) as archive:

        X_train = archive["X_train"]
        X_val = archive["X_val"]

        y_train = archive["Y_train"]
        y_val = archive["Y_val"]

        delta_train = archive["Delta_train"]

        previous_train = archive["Previous_train"]
        previous_val = archive["Previous_val"]

        history_train = archive["History_train"]
        history_val = archive["History_val"]

        iso_val = archive["ISO_val"]

        year_train = archive["Year_train"]
        year_val = archive["Year_val"]

        targets = archive["Primary_names"].tolist()

        feature_sets = {
            "F1_History": archive["F1_indices"],
            "F2_History_Controls": archive["F2_indices"],
            "F3_All": archive["F3_indices"]
        }

    expected_train, expected_val = expected_sizes[fold]

    if (
        len(X_train) != expected_train
        or len(X_val) != expected_val
    ):
        raise ValueError("Fold sample size mismatch.")

    if year_train.max() >= year_val.min():
        raise ValueError("Temporal overlap detected.")

    if year_val.max() > 2021:
        raise ValueError("Test year detected.")

    if not np.allclose(
        delta_train + previous_train,
        y_train,
        atol=1e-6,
        rtol=0
    ):
        raise ValueError("Residual reconstruction mismatch.")

    print(
        "Training years:",
        year_train.min(), "-", year_train.max()
    )

    print(
        "Validation years:",
        year_val.min(), "-", year_val.max()
    )

    print("Training sequences:", len(X_train))
    print("Validation sequences:", len(X_val))

    # ------------------------------------------------------
    # 5. Numerical tolerance audit
    # ------------------------------------------------------

    delta_val = y_val - previous_val

    for j, target in enumerate(targets):

        changes = delta_val[:, j]

        tolerance_records.append({
            "Fold": fold,
            "Target": target,
            "Exact_zero_pct":
                100 * np.mean(changes == 0),
            "Tolerance_1e_8_pct":
                100 * np.mean(np.abs(changes) <= 1e-8),
            "Tolerance_1e_7_pct":
                100 * np.mean(np.abs(changes) <= 1e-7),
            "Tolerance_1e_6_pct":
                100 * np.mean(np.abs(changes) <= 1e-6),
            "Tolerance_1e_5_pct":
                100 * np.mean(np.abs(changes) <= 1e-5)
        })

    # ------------------------------------------------------
    # 6. Persistence and moving average
    # ------------------------------------------------------

    print("\nREFERENCE BENCHMARKS")

    evaluate(
        fold,
        "Persistence",
        y_val,
        previous_val,
        iso_val,
        year_val,
        targets
    )

    observed_persistence = fold_records[-1]["Mean_RMSE"]

    if abs(
        observed_persistence -
        persistence_reference[fold]
    ) > 1e-6:
        raise ValueError("Persistence reproduction failed.")

    moving_average = history_val[:, -3:, :].mean(
        axis=1
    )

    evaluate(
        fold,
        "Moving_Average_3Y",
        y_val,
        moving_average,
        iso_val,
        year_val,
        targets
    )

    # ------------------------------------------------------
    # 7. Target-specific autoregressive models
    # ------------------------------------------------------

    for order in [1, 3]:

        predictions = np.zeros_like(
            y_val,
            dtype=float
        )

        for j in range(3):

            xtr = history_train[
                :, -order:, j
            ][:, ::-1]

            xva = history_val[
                :, -order:, j
            ][:, ::-1]

            model = LinearRegression(
                fit_intercept=True
            )

            model.fit(
                xtr,
                y_train[:, j]
            )

            predictions[:, j] = model.predict(
                xva
            )

        evaluate(
            fold,
            f"AR({order})",
            y_val,
            predictions,
            iso_val,
            year_val,
            targets
        )

    # ------------------------------------------------------
    # 8. Ridge and Random Forest
    # ------------------------------------------------------

    for feature_name, indices in feature_sets.items():

        xtr = select_features(
            X_train,
            indices
        )

        xva = select_features(
            X_val,
            indices
        )

        print("\nFEATURE SET:", feature_name)
        print("Training shape:", xtr.shape)
        print("Validation shape:", xva.shape)

        for objective in ["Direct", "Residual"]:

            training_target = (
                y_train
                if objective == "Direct"
                else delta_train
            )

            models = {
                "Ridge": Ridge(
                    **ridge_params
                ),
                "RandomForest": RandomForestRegressor(
                    **forest_params
                )
            }

            for family, model in models.items():

                name = (
                    f"{family}_{objective}_{feature_name}"
                )

                model.fit(
                    xtr,
                    training_target
                )

                predicted = model.predict(
                    xva
                )

                if objective == "Residual":

                    predicted = (
                        previous_val + predicted
                    )

                evaluate(
                    fold,
                    name,
                    y_val,
                    predicted,
                    iso_val,
                    year_val,
                    targets
                )

    # Save progress after each fold.

    pd.DataFrame(fold_records).to_csv(
        OUT / "Step32C_Fold_Progress.csv",
        index=False
    )

    print("\nFold", fold, "completed.")

# ----------------------------------------------------------
# 9. Consolidate outputs
# ----------------------------------------------------------

metrics = pd.DataFrame(metric_records)

fold_metrics = pd.DataFrame(fold_records)

predictions = pd.concat(
    prediction_frames,
    ignore_index=True
)

tolerances = pd.DataFrame(tolerance_records)

if len(fold_metrics) != 64:
    raise ValueError("Expected 64 model-fold results.")

if len(metrics) != 192:
    raise ValueError("Expected 192 target-level metrics.")

if len(predictions) != 102720:
    raise ValueError("Prediction record count mismatch.")

if predictions.duplicated(
    ["Model", "Target", "iso3", "Year"]
).any():
    raise ValueError("Duplicate prediction records.")

if predictions["Year"].max() > 2021:
    raise ValueError("Test contamination detected.")

metrics.to_csv(
    OUT / "Step32C_Target_Metrics.csv",
    index=False
)

fold_metrics.to_csv(
    OUT / "Step32C_Fold_Metrics.csv",
    index=False
)

predictions.to_csv(
    OUT / "Step32C_All_Predictions.csv",
    index=False
)

tolerances.to_csv(
    OUT / "Step32C_Unchanged_Tolerance_Audit.csv",
    index=False
)

# ----------------------------------------------------------
# 10. Fold 4 reproduction
# ----------------------------------------------------------

references = {
    "Persistence": 0.371022,
    "Moving_Average_3Y": 0.430387,
    "AR(1)": 0.367899,
    "AR(3)": 0.367743,
    "Ridge_Direct_F1_History": 0.366571,
    "Ridge_Residual_F1_History": 0.366678,
    "Ridge_Direct_F2_History_Controls": 0.366774,
    "Ridge_Residual_F2_History_Controls": 0.366514,
    "Ridge_Direct_F3_All": 0.367959,
    "Ridge_Residual_F3_All": 0.367559,
    "RandomForest_Direct_F1_History": 0.390857,
    "RandomForest_Residual_F1_History": 0.368237,
    "RandomForest_Direct_F2_History_Controls": 0.391788,
    "RandomForest_Residual_F2_History_Controls": 0.369586,
    "RandomForest_Direct_F3_All": 0.393361,
    "RandomForest_Residual_F3_All": 0.370084
}

fold4 = fold_metrics[
    fold_metrics["Fold"] == 4
].set_index("Model")

reproduction = []

for name, reference in references.items():

    observed = fold4.loc[
        name, "Mean_RMSE"
    ]

    difference = abs(
        observed - reference
    )

    reproduction.append({
        "Model": name,
        "Reference_RMSE": reference,
        "Observed_RMSE": observed,
        "Absolute_difference": difference,
        "Reproduced": difference <= 1e-5
    })

reproduction = pd.DataFrame(reproduction)

reproduction.to_csv(
    OUT / "Step32C_Fold4_Reproduction.csv",
    index=False
)

print("\n" + "=" * 100)
print("FOLD 4 REPRODUCTION RESULTS")
print("=" * 100)

print(
    reproduction.round(8).to_string(index=False)
)

# ----------------------------------------------------------
# 11. Equal-weighted fold ranking
# ----------------------------------------------------------

ranking = fold_metrics.groupby(
    "Model",
    as_index=False
).agg(
    Folds=("Fold", "nunique"),
    Mean_MAE=("Mean_MAE", "mean"),
    Mean_RMSE=("Mean_RMSE", "mean"),
    SD_RMSE_across_folds=("Mean_RMSE", "std"),
    Mean_R2=("Mean_R2", "mean"),
    Mean_Bias=("Mean_Bias", "mean")
)

ranking = ranking.sort_values(
    "Mean_RMSE"
).reset_index(drop=True)

ranking.insert(
    0,
    "Rank",
    np.arange(1, len(ranking) + 1)
)

reference_rmse = ranking.loc[
    ranking["Model"] == "Persistence",
    "Mean_RMSE"
].iloc[0]

ranking["Gain_vs_persistence_pct"] = (
    100 *
    (reference_rmse - ranking["Mean_RMSE"]) /
    reference_rmse
)

ranking.to_csv(
    OUT / "Step32C_Rolling_Ranking.csv",
    index=False
)

print("\n" + "=" * 110)
print("FINAL ROLLING-ORIGIN MODEL RANKING")
print("=" * 110)

print(ranking.round(7).to_string(index=False))

# ----------------------------------------------------------
# 12. Performance across historical periods
# ----------------------------------------------------------

matrix = fold_metrics.pivot(
    index="Model",
    columns="Fold",
    values="Mean_RMSE"
)

matrix = matrix.loc[ranking["Model"]]

matrix.to_csv(
    OUT / "Step32C_RMSE_By_Fold.csv"
)

print("\n" + "=" * 100)
print("RMSE BY VALIDATION FOLD")
print("=" * 100)

print(matrix.round(7).to_string())

# ----------------------------------------------------------
# 13. Incremental digital feature value
# ----------------------------------------------------------

incremental = []

for fold in [1, 2, 3, 4]:

    selected = fold_metrics[
        fold_metrics["Fold"] == fold
    ].set_index("Model")

    for family in ["Ridge", "RandomForest"]:

        for objective in ["Direct", "Residual"]:

            prefix = f"{family}_{objective}_"

            history = selected.loc[
                prefix + "F1_History"
            ]

            controls = selected.loc[
                prefix + "F2_History_Controls"
            ]

            full = selected.loc[
                prefix + "F3_All"
            ]

            incremental.append({
                "Fold": fold,
                "Family": family,
                "Objective": objective,
                "History_RMSE": history["Mean_RMSE"],
                "History_controls_RMSE":
                    controls["Mean_RMSE"],
                "All_features_RMSE":
                    full["Mean_RMSE"],
                "Digital_RMSE_gain":
                    controls["Mean_RMSE"] -
                    full["Mean_RMSE"],
                "Digital_RMSE_gain_pct":
                    100 * (
                        controls["Mean_RMSE"] -
                        full["Mean_RMSE"]
                    ) / controls["Mean_RMSE"],
                "Digital_MAE_gain_pct":
                    100 * (
                        controls["Mean_MAE"] -
                        full["Mean_MAE"]
                    ) / controls["Mean_MAE"],
                "Digital_improved":
                    full["Mean_RMSE"] <
                    controls["Mean_RMSE"]
            })

incremental = pd.DataFrame(incremental)

incremental.to_csv(
    OUT / "Step32C_Incremental_Digital_Value.csv",
    index=False
)

incremental_summary = incremental.groupby(
    ["Family", "Objective"],
    as_index=False
).agg(
    Mean_history_RMSE=("History_RMSE", "mean"),
    Mean_controls_RMSE=(
        "History_controls_RMSE", "mean"
    ),
    Mean_all_RMSE=("All_features_RMSE", "mean"),
    Mean_digital_gain_pct=(
        "Digital_RMSE_gain_pct", "mean"
    ),
    Mean_MAE_gain_pct=(
        "Digital_MAE_gain_pct", "mean"
    ),
    Folds_improved=("Digital_improved", "sum")
)

incremental_summary.to_csv(
    OUT / "Step32C_Incremental_Summary.csv",
    index=False
)

print("\n" + "=" * 110)
print("INCREMENTAL DIGITAL FEATURE VALUE")
print("=" * 110)

print(
    incremental.round(7).to_string(index=False)
)

print("\nINCREMENTAL VALUE SUMMARY")

print(
    incremental_summary.round(7).to_string(index=False)
)

# ----------------------------------------------------------
# 14. Tolerance audit
# ----------------------------------------------------------

print("\nUNCHANGED OUTCOME TOLERANCE AUDIT")

print(
    tolerances.round(6).to_string(index=False)
)

# ----------------------------------------------------------
# 15. Final checks
# ----------------------------------------------------------

print("\n" + "=" * 100)
print("FINAL SUMMARY")
print("=" * 100)

print("Forecasting models:", ranking["Model"].nunique())
print("Validation folds:", fold_metrics["Fold"].nunique())
print("Model-fold evaluations:", len(fold_metrics))
print("Target-level metrics:", len(metrics))
print("Prediction records:", len(predictions))

print(
    "Fold 4 models reproduced:",
    int(reproduction["Reproduced"].sum()),
    "/",
    len(reproduction)
)

print(
    "Digital feature comparisons improved:",
    int(incremental["Digital_improved"].sum()),
    "/",
    len(incremental)
)

print(
    "Models outperforming persistence on mean RMSE:",
    int(
        (ranking["Gain_vs_persistence_pct"] > 0).sum()
    )
)

print("Best mean RMSE model:", ranking.iloc[0]["Model"])
print("Best mean RMSE:", ranking.iloc[0]["Mean_RMSE"])
print("Persistence RMSE:", reference_rmse)

print("Test observations evaluated: 0")
print("Results saved:", OUT)

if not reproduction["Reproduced"].all():

    print(
        "CHECK: Fold 4 reproduction differences require investigation."
    )

    raise SystemExit(1)

print("=" * 100)
print("STEP 32C COMPLETED")
print("=" * 100)
