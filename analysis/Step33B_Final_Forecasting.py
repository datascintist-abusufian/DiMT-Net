import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

from pathlib import Path
import ast
import gc
import time
import json
import hashlib

import numpy as np
import pandas as pd
import torch
import joblib

from sklearn.linear_model import Ridge, LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score

REV = Path(
    r"E:\Haque-Dissertation\DiMT-Net_Journal_Revision"
)

ROOT = (
    REV / "06_ML_Benchmarks" /
    "Step33_Final_Matched_Evaluation"
)

ROLLING = (
    REV / "06_ML_Benchmarks" /
    "Step32_Rolling_Origin"
)

DATA = (
    ROOT / "Step33A_Data" /
    "Step33A_Final_Matched_Arrays.npz"
)

OUT = ROOT / "Step33B_Final_Results"

MODELS = (
    REV / "12_Trained_Models" /
    "Step33B_Final_Matched"
)

OUT.mkdir(parents=True, exist_ok=True)
MODELS.mkdir(parents=True, exist_ok=True)

NEURAL_SOURCE = (
    REV / "13_Source_Code" /
    "Step32D3_Rolling_Neural.py"
)

CONVENTIONAL_SOURCE = (
    REV / "13_Source_Code" /
    "Step25_Matched_AR_Benchmarks.py"
)

ROLLING_RUNS = (
    ROLLING / "Step32D_Neural_Validation" /
    "Step32D3_Results" /
    "Step32D3_Individual_Runs.csv"
)

print("=" * 100)
print("STEP 33B: FINAL MATCHED FORECASTING EVALUATION")
print("=" * 100)

print("Development period: 2005-2021")
print("Evaluation period: 2022-2024")
print("Hyperparameter optimisation: DISABLED")
print("Evaluation-based early stopping: DISABLED")

# ----------------------------------------------------------
# 1. Load verified development and evaluation data
# ----------------------------------------------------------

with np.load(DATA, allow_pickle=False) as a:

    Xtr = a["X_train"]
    Xte = a["X_val"]

    Ytr = a["Y_train"]
    Yte = a["Y_val"]

    Dtr = a["Delta_train"]
    Atr = a["Aux_train"]

    Ptr = a["Previous_train"]
    Pte = a["Previous_val"]

    Htr = a["History_train"]
    Hte = a["History_val"]

    iso = a["ISO_val"].astype(str)

    train_year = a["Year_train"]
    test_year = a["Year_val"]

    targets = a["Primary_names"].tolist()

    feature_mean = a["Training_mean"]
    feature_std = a["Training_std"]
    feature_median = a["Training_median"]

    feature_sets = {
        "F1_History": a["F1_indices"].tolist(),
        "F2_History_Controls": a["F2_indices"].tolist(),
        "F3_All": a["F3_indices"].tolist()
    }

if Xtr.shape != (3025, 5, 36):
    raise ValueError("Development shape mismatch.")

if Xte.shape != (536, 5, 36):
    raise ValueError("Evaluation shape mismatch.")

if train_year.max() != 2021:
    raise ValueError("Development year mismatch.")

if set(test_year) != {2022, 2023, 2024}:
    raise ValueError("Evaluation period mismatch.")

if not np.allclose(
    Ptr + Dtr,
    Ytr,
    atol=1e-6,
    rtol=0
):
    raise ValueError("Residual alignment failed.")

print("\nDATA VERIFICATION")

print("Development inputs:", Xtr.shape)
print("Evaluation inputs:", Xte.shape)
print("Development targets:", Ytr.shape)
print("Evaluation targets:", Yte.shape)
print("Countries:", len(np.unique(iso)))
print("Target alignment: PASS")

# ----------------------------------------------------------
# 2. Recover original conventional hyperparameters
# ----------------------------------------------------------

source = CONVENTIONAL_SOURCE.read_text(
    encoding="utf-8-sig"
)

tree = ast.parse(source)

constants = {}

for node in tree.body:

    if isinstance(node, ast.Assign):

        for target in node.targets:

            if isinstance(target, ast.Name):

                try:
                    constants[target.id] = (
                        ast.literal_eval(node.value)
                    )
                except (ValueError, TypeError):
                    pass

def extract_parameters(class_name):

    calls = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == class_name
    ]

    if len(calls) != 1:
        raise ValueError(
            f"Configuration mismatch: {class_name}"
        )

    call = calls[0]

    if call.args:
        raise ValueError("Unsupported positional parameters.")

    parameters = {}

    for kw in call.keywords:

        if isinstance(kw.value, ast.Name):

            parameters[kw.arg] = constants[
                kw.value.id
            ]

        else:

            parameters[kw.arg] = ast.literal_eval(
                kw.value
            )

    return parameters

ridge_params = extract_parameters("Ridge")

forest_params = extract_parameters(
    "RandomForestRegressor"
)

if forest_params.get("random_state") is None:
    raise ValueError("Random Forest seed unavailable.")

print("\nCONVENTIONAL CONFIGURATIONS")

print("Ridge:", ridge_params)
print("Random Forest:", forest_params)

# ----------------------------------------------------------
# 3. Recover verified neural implementation
# ----------------------------------------------------------

neural_text = NEURAL_SOURCE.read_text(
    encoding="utf-8-sig"
)

marker = "# 7. Rolling-origin experiments"

if neural_text.count(marker) != 1:
    raise RuntimeError("Neural setup extraction failed.")

neural_setup = neural_text.split(
    marker,
    1
)[0]

neural_environment = {
    "__name__": "__main__",
    "__file__": str(NEURAL_SOURCE)
}

exec(
    compile(
        neural_setup,
        str(NEURAL_SOURCE),
        "exec"
    ),
    neural_environment
)

train_network = neural_environment[
    "train_network"
]

predict_network = neural_environment[
    "predict_network"
]

select_features = neural_environment[
    "select_features"
]

save_checkpoint = neural_environment[
    "save_checkpoint"
]

experiments = neural_environment[
    "experiments"
]

seeds = neural_environment["SEEDS"]

device = neural_environment["DEVICE"]

print("\nFINAL NEURAL CONFIGURATION")

print("Device:", device)
print("Hidden units:", neural_environment["HIDDEN"])
print("Seeds:", seeds)
print("Configurations:", len(experiments))

# ----------------------------------------------------------
# 4. Freeze epoch durations from development results
# ----------------------------------------------------------

rolling = pd.read_csv(ROLLING_RUNS)

if len(rolling) != 60:
    raise ValueError("Rolling experiment mismatch.")

if rolling.duplicated(
    ["Fold", "Model", "Seed"]
).any():
    raise ValueError("Duplicate rolling runs.")

schedule = rolling.groupby(
    "Model",
    as_index=False
).agg(
    Runs=("Seed", "size"),
    Median_epoch=("Selected_epoch", "median"),
    Mean_epoch=("Selected_epoch", "mean"),
    Minimum_epoch=("Selected_epoch", "min"),
    Maximum_epoch=("Selected_epoch", "max")
)

schedule["Final_epochs"] = np.floor(
    schedule["Median_epoch"] + 0.5
).astype(int)

if not (schedule["Runs"] == 12).all():
    raise ValueError("Incomplete development schedules.")

if not schedule["Final_epochs"].between(1, 100).all():
    raise ValueError("Invalid epoch schedule.")

epoch_map = schedule.set_index(
    "Model"
)["Final_epochs"].to_dict()

schedule.to_csv(
    OUT / "Step33B_Frozen_Epoch_Schedule.csv",
    index=False
)

print("\nFROZEN NEURAL TRAINING SCHEDULE")

print(schedule.round(4).to_string(index=False))

protocol = {
    "development_years": [2005, 2021],
    "evaluation_years": [2022, 2024],
    "training_sequences": 3025,
    "evaluation_sequences": 536,
    "seeds": seeds,
    "epoch_rule": "Median development selected epoch, rounded half up",
    "epochs": {
        k: int(v) for k, v in epoch_map.items()
    },
    "ridge_parameters": ridge_params,
    "forest_parameters": forest_params,
    "evaluation_tuning": False,
    "data_sha256": hashlib.sha256(
        DATA.read_bytes()
    ).hexdigest(),
    "neural_source_sha256": hashlib.sha256(
        NEURAL_SOURCE.read_bytes()
    ).hexdigest()
}

(OUT / "Step33B_Frozen_Protocol.json").write_text(
    json.dumps(
        protocol,
        indent=2,
        default=str
    ),
    encoding="utf-8"
)

# ----------------------------------------------------------
# 5. Evaluation and storage
# ----------------------------------------------------------

metric_records = []
prediction_frames = []
run_records = []

def evaluate(
    name,
    family,
    prediction,
    seed=-1,
    epochs=0,
    training_rmse=np.nan
):

    prediction = np.asarray(
        prediction,
        dtype=float
    )

    if prediction.shape != Yte.shape:
        raise ValueError("Prediction shape mismatch.")

    if not np.isfinite(prediction).all():
        raise ValueError("Invalid prediction values.")

    errors = prediction - Yte

    mae = np.mean(
        np.abs(errors),
        axis=0
    )

    rmse = np.sqrt(
        np.mean(errors ** 2, axis=0)
    )

    r2 = r2_score(
        Yte,
        prediction,
        multioutput="raw_values"
    )

    for j, target in enumerate(targets):

        metric_records.append({
            "Model": name,
            "Family": family,
            "Seed": seed,
            "Target": target,
            "N": len(Yte),
            "MAE": mae[j],
            "RMSE": rmse[j],
            "R2": r2[j],
            "Bias": errors[:, j].mean()
        })

        prediction_frames.append(
            pd.DataFrame({
                "Model": name,
                "Family": family,
                "Seed": seed,
                "Target": target,
                "iso3": iso,
                "Year": test_year,
                "Actual": Yte[:, j],
                "Predicted": prediction[:, j],
                "Error": errors[:, j],
                "Absolute_error":
                    np.abs(errors[:, j]),
                "Squared_error":
                    errors[:, j] ** 2
            })
        )

    run_records.append({
        "Model": name,
        "Family": family,
        "Seed": seed,
        "Epochs": epochs,
        "Mean_MAE": mae.mean(),
        "Mean_RMSE": rmse.mean(),
        "Mean_R2": r2.mean(),
        "Mean_Bias": errors.mean(),
        "Training_RMSE": training_rmse,
        "Generalisation_gap":
            rmse.mean() - training_rmse
    })

    print(
        f"{name:<43}"
        f" Seed={seed:5d}"
        f" MAE={mae.mean():.7f}"
        f" RMSE={rmse.mean():.7f}"
        f" R2={r2.mean():.7f}",
        flush=True
    )

# ----------------------------------------------------------
# 6. Conventional reference benchmarks
# ----------------------------------------------------------

print("\n" + "=" * 100)
print("FINAL REFERENCE BENCHMARKS")
print("=" * 100)

evaluate(
    "Persistence",
    "Conventional",
    Pte
)

evaluate(
    "Moving_Average_3Y",
    "Conventional",
    Hte[:, -3:, :].mean(axis=1)
)

for order in [1, 3]:

    predictions = np.zeros_like(
        Yte,
        dtype=float
    )

    fitted_models = []

    for j in range(3):

        xtr = Htr[
            :, -order:, j
        ][:, ::-1]

        xte = Hte[
            :, -order:, j
        ][:, ::-1]

        model = LinearRegression(
            fit_intercept=True
        )

        model.fit(
            xtr,
            Ytr[:, j]
        )

        predictions[:, j] = model.predict(xte)

        fitted_models.append(model)

    joblib.dump(
        fitted_models,
        MODELS / f"AR{order}.joblib"
    )

    evaluate(
        f"AR({order})",
        "Conventional",
        predictions
    )

# ----------------------------------------------------------
# 7. Reproduce Step23 reference results
# ----------------------------------------------------------

references = {
    "Persistence": 0.378219,
    "Moving_Average_3Y": 0.447911,
    "AR(1)": 0.375403,
    "AR(3)": 0.375665
}

print("\nSTEP 23 REPRODUCTION")

for row in run_records:

    name = row["Model"]

    difference = abs(
        row["Mean_RMSE"] -
        references[name]
    )

    print(
        name,
        "| Difference:", difference,
        "|",
        "PASS" if difference < 1e-5 else "CHECK"
    )

    if difference >= 1e-5:
        raise ValueError(
            f"Reference reproduction failed: {name}"
        )

# ----------------------------------------------------------
# 8. Conventional machine learning
# ----------------------------------------------------------

print("\n" + "=" * 100)
print("FINAL CONVENTIONAL MACHINE LEARNING")
print("=" * 100)

for feature_name, indices in feature_sets.items():

    xtr = select_features(
        Xtr,
        indices
    ).reshape(len(Xtr), -1)

    xte = select_features(
        Xte,
        indices
    ).reshape(len(Xte), -1)

    print("\nFeature set:", feature_name)
    print("Training shape:", xtr.shape)

    for objective in ["Direct", "Residual"]:

        training_target = (
            Ytr if objective == "Direct"
            else Dtr
        )

        models = {
            "Ridge": Ridge(**ridge_params),
            "RandomForest":
                RandomForestRegressor(**forest_params)
        }

        for family, model in models.items():

            name = (
                f"{family}_{objective}_{feature_name}"
            )

            model.fit(
                xtr,
                training_target
            )

            prediction = model.predict(xte)

            if objective == "Residual":
                prediction = Pte + prediction

            joblib.dump(
                model,
                MODELS / f"{name}.joblib"
            )

            evaluate(
                name,
                "Conventional",
                prediction
            )

if len(run_records) != 16:
    raise ValueError("Conventional model count mismatch.")

pd.DataFrame(run_records).to_csv(
    OUT / "Step33B_Conventional_Results.csv",
    index=False
)

# ----------------------------------------------------------
# 9. Neural training and matched evaluation
# ----------------------------------------------------------

print("\n" + "=" * 100)
print("FINAL NEURAL REFITS")
print("=" * 100)

counter = 0

for name, (indices, auxiliary) in experiments.items():

    xtr = select_features(
        Xtr,
        indices
    )

    xte = select_features(
        Xte,
        indices
    )

    epochs = int(epoch_map[name])

    for seed in seeds:

        counter += 1

        print("\n" + "-" * 85)

        print(
            f"NEURAL RUN {counter}/15",
            "|", name,
            "| Seed:", seed,
            "| Frozen epochs:", epochs,
            flush=True
        )

        start = time.perf_counter()

        (
            model,
            refit_epochs,
            _,
            scaling,
            curve
        ) = train_network(
            xtr,
            Dtr,
            Atr,
            seed,
            auxiliary,
            epochs,
            validation=None
        )

        if refit_epochs != epochs:
            raise ValueError("Frozen epoch mismatch.")

        prediction = predict_network(
            model,
            xte,
            Pte,
            scaling
        )

        training_prediction = predict_network(
            model,
            xtr,
            Ptr,
            scaling
        )

        training_rmse = np.sqrt(
            np.mean(
                (Ytr - training_prediction) ** 2,
                axis=0
            )
        ).mean()

        run_id = f"{name}_Seed{seed}"

        checkpoint = {
            "model_state": {
                k: v.detach().cpu()
                for k, v in model.state_dict().items()
            },
            "model_name": name,
            "seed": int(seed),
            "hidden_size": 64,
            "layers": 2,
            "dropout": 0.20,
            "input_channels": int(xtr.shape[2]),
            "indices": indices,
            "auxiliary": auxiliary,
            "aux_weight": 0.25 if auxiliary else 0.0,
            "epochs": epochs,
            "delta_mean":
                torch.tensor(scaling["d_mean"]),
            "delta_std":
                torch.tensor(scaling["d_std"]),
            "aux_mean":
                torch.tensor(scaling["a_mean"]),
            "aux_std":
                torch.tensor(scaling["a_std"]),
            "feature_mean":
                torch.tensor(feature_mean),
            "feature_std":
                torch.tensor(feature_std),
            "feature_median":
                torch.tensor(feature_median)
        }

        save_checkpoint(
            checkpoint,
            MODELS / f"{run_id}.pt"
        )

        curve.to_csv(
            OUT / f"{run_id}_Learning_Curve.csv",
            index=False
        )

        evaluate(
            name,
            "Neural",
            prediction,
            seed=seed,
            epochs=epochs,
            training_rmse=training_rmse
        )

        pd.DataFrame(run_records).to_csv(
            OUT / "Step33B_Progress.csv",
            index=False
        )

        pd.concat(
            prediction_frames,
            ignore_index=True
        ).to_csv(
            OUT / "Step33B_Prediction_Progress.csv",
            index=False
        )

        print(
            "Runtime:",
            round(time.perf_counter() - start, 2),
            "seconds",
            flush=True
        )

        del model, checkpoint

        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

# ----------------------------------------------------------
# 10. Final integrity checks
# ----------------------------------------------------------

runs = pd.DataFrame(run_records)

metrics = pd.DataFrame(metric_records)

predictions = pd.concat(
    prediction_frames,
    ignore_index=True
)

if len(runs) != 31:
    raise ValueError("Expected 31 individual evaluations.")

if len(metrics) != 93:
    raise ValueError("Expected 93 target metrics.")

if len(predictions) != 49848:
    raise ValueError("Expected 49848 prediction records.")

if runs["Model"].nunique() != 21:
    raise ValueError("Expected 21 distinct models.")

if predictions.duplicated(
    ["Model", "Seed", "Target", "iso3", "Year"]
).any():
    raise ValueError("Duplicate prediction keys.")

if not np.isfinite(
    predictions["Predicted"]
).all():
    raise ValueError("Non-finite final predictions.")

runs.to_csv(
    OUT / "Step33B_Individual_Runs.csv",
    index=False
)

metrics.to_csv(
    OUT / "Step33B_Target_Metrics.csv",
    index=False
)

predictions.to_csv(
    OUT / "Step33B_All_Predictions.csv",
    index=False
)

# ----------------------------------------------------------
# 11. Final 21-model ranking
# ----------------------------------------------------------

ranking = runs.groupby(
    ["Model", "Family"],
    as_index=False
).agg(
    Runs=("Seed", "size"),
    Mean_MAE=("Mean_MAE", "mean"),
    Mean_RMSE=("Mean_RMSE", "mean"),
    SD_RMSE=("Mean_RMSE", "std"),
    Mean_R2=("Mean_R2", "mean"),
    Mean_Bias=("Mean_Bias", "mean")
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

reference = ranking.loc[
    ranking["Model"] == "Persistence"
].iloc[0]

ranking["RMSE_gain_vs_persistence_pct"] = (
    100 * (
        reference["Mean_RMSE"] -
        ranking["Mean_RMSE"]
    ) / reference["Mean_RMSE"]
)

ranking["MAE_gain_vs_persistence_pct"] = (
    100 * (
        reference["Mean_MAE"] -
        ranking["Mean_MAE"]
    ) / reference["Mean_MAE"]
)

ranking.to_csv(
    OUT / "Step33B_Final_21_Model_Ranking.csv",
    index=False
)

print("\n" + "=" * 120)
print("FINAL 21-MODEL EVALUATION RANKING")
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
# 12. Target-level performance
# ----------------------------------------------------------

target_summary = metrics.groupby(
    ["Model", "Target"],
    as_index=False
).agg(
    MAE=("MAE", "mean"),
    RMSE=("RMSE", "mean"),
    R2=("R2", "mean"),
    Bias=("Bias", "mean")
)

target_summary.to_csv(
    OUT / "Step33B_Final_Target_Summary.csv",
    index=False
)

selected_models = [
    "Persistence",
    "AR(1)",
    "AR(3)",
    "Ridge_Residual_F1_History",
    "Ridge_Residual_F2_History_Controls",
    "Ridge_Residual_F3_All",
    "M1_History",
    "M2_History_Controls",
    "M3_All_NoAux",
    "M4_All_Aux",
    "M5_History_Controls_Aux"
]

print("\n" + "=" * 110)
print("TARGET-SPECIFIC FINAL PERFORMANCE")
print("=" * 110)

print(
    target_summary[
        target_summary["Model"].isin(selected_models)
    ].sort_values(
        ["Target", "RMSE"]
    ).round(7).to_string(index=False)
)

# ----------------------------------------------------------
# 13. Year-specific evaluation
# ----------------------------------------------------------

year_records = []

for (name, seed, year), group in predictions.groupby(
    ["Model", "Seed", "Year"]
):

    local_metrics = []

    for target, subset in group.groupby("Target"):

        actual = subset["Actual"].to_numpy()
        predicted = subset["Predicted"].to_numpy()

        local_metrics.append({
            "MAE": np.mean(
                np.abs(actual - predicted)
            ),
            "RMSE": np.sqrt(
                np.mean(
                    (actual - predicted) ** 2
                )
            ),
            "R2": r2_score(actual, predicted)
        })

    local = pd.DataFrame(local_metrics)

    year_records.append({
        "Model": name,
        "Seed": seed,
        "Year": year,
        "Mean_MAE": local["MAE"].mean(),
        "Mean_RMSE": local["RMSE"].mean(),
        "Mean_R2": local["R2"].mean()
    })

year_metrics = pd.DataFrame(year_records)

year_summary = year_metrics.groupby(
    ["Model", "Year"],
    as_index=False
).agg(
    Mean_MAE=("Mean_MAE", "mean"),
    Mean_RMSE=("Mean_RMSE", "mean"),
    Mean_R2=("Mean_R2", "mean")
)

year_summary.to_csv(
    OUT / "Step33B_Final_Year_Summary.csv",
    index=False
)

print("\n" + "=" * 110)
print("YEAR-SPECIFIC PERFORMANCE")
print("=" * 110)

print(
    year_summary[
        year_summary["Model"].isin(selected_models)
    ].sort_values(
        ["Year", "Mean_RMSE"]
    ).round(7).to_string(index=False)
)

# ----------------------------------------------------------
# 14. Incremental forecasting comparisons
# ----------------------------------------------------------

comparison_pairs = [
    (
        "M1_History",
        "M2_History_Controls"
    ),
    (
        "M2_History_Controls",
        "M3_All_NoAux"
    ),
    (
        "M3_All_NoAux",
        "M4_All_Aux"
    ),
    (
        "M2_History_Controls",
        "M5_History_Controls_Aux"
    ),
    (
        "M1_History",
        "M4_All_Aux"
    )
]

for family in ["Ridge", "RandomForest"]:

    for objective in ["Direct", "Residual"]:

        prefix = f"{family}_{objective}_"

        comparison_pairs.append((
            prefix + "F2_History_Controls",
            prefix + "F3_All"
        ))

lookup = ranking.set_index("Model")

comparisons = []

for baseline, extended in comparison_pairs:

    a = lookup.loc[baseline]
    b = lookup.loc[extended]

    comparisons.append({
        "Baseline": baseline,
        "Extended": extended,
        "Baseline_RMSE": a["Mean_RMSE"],
        "Extended_RMSE": b["Mean_RMSE"],
        "RMSE_gain":
            a["Mean_RMSE"] - b["Mean_RMSE"],
        "RMSE_gain_pct":
            100 * (
                a["Mean_RMSE"] -
                b["Mean_RMSE"]
            ) / a["Mean_RMSE"],
        "MAE_gain_pct":
            100 * (
                a["Mean_MAE"] -
                b["Mean_MAE"]
            ) / a["Mean_MAE"],
        "R2_difference":
            b["Mean_R2"] - a["Mean_R2"]
    })

comparisons = pd.DataFrame(comparisons)

comparisons.to_csv(
    OUT / "Step33B_Final_Incremental_Comparisons.csv",
    index=False
)

print("\n" + "=" * 110)
print("FINAL INCREMENTAL PREDICTIVE VALUE")
print("=" * 110)

print(
    comparisons.round(7).to_string(index=False)
)

# ----------------------------------------------------------
# 15. Final summary
# ----------------------------------------------------------

print("\n" + "=" * 100)
print("FINAL STEP 33B SUMMARY")
print("=" * 100)

print("Development sequences:", len(Xtr))
print("Evaluation sequences:", len(Xte))
print("Distinct models:", ranking["Model"].nunique())

print(
    "Conventional configurations:",
    len(runs[runs["Family"] == "Conventional"])
)

print(
    "Neural refits:",
    len(runs[runs["Family"] == "Neural"])
)

print("Individual evaluations:", len(runs))
print("Prediction records:", len(predictions))
print("Target-level results:", len(metrics))

print(
    "Neural checkpoints:",
    len(list(MODELS.glob("*.pt")))
)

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

print("Evaluation-based model tuning: NO")
print("Evaluation-based early stopping: NO")
print("Original results preserved: YES")

print("Results saved:", OUT)
print("Models saved:", MODELS)

print("=" * 100)
print("STEP 33B COMPLETED")
print("=" * 100)
