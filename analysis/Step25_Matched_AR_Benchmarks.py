import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

BASE = Path(r"E:\Haque-Dissertation")
REV = BASE / "DiMT-Net_Journal_Revision"
ROOT = REV / "06_ML_Benchmarks"

OUT = ROOT / "Step25_Matched_AR"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 42

with np.load(
    ROOT / "Extended_Data" /
    "Step24_Extended_DiMTNet_Arrays.npz",
    allow_pickle=False
) as arrays:

    train = arrays["train_mask"].astype(bool)
    val = arrays["val_mask"].astype(bool)

    X_train = arrays["X_neural"][train].astype(float)
    X_val = arrays["X_neural"][val].astype(float)

    Y_train = arrays["Y_primary"][train].astype(float)
    Y_val = arrays["Y_primary"][val].astype(float)

    D_train = arrays["Y_delta"][train].astype(float)

    previous_val = arrays["Y_previous"][val].astype(float)

    history_train = arrays["X_raw"][train, :, 15:18]
    history_val = arrays["X_raw"][val, :, 15:18]

    countries = arrays["iso3"][val]
    years = arrays["target_year"][val]

    targets = arrays["primary_names"].astype(str).tolist()
    features = arrays["feature_names"].astype(str).tolist()

print("=" * 85)
print("STEP 25: MATCHED AUTOREGRESSIVE ML BENCHMARKS")
print("=" * 85)

print("Training inputs:", X_train.shape)
print("Validation inputs:", X_val.shape)
print("Training targets:", Y_train.shape)
print("Validation targets:", Y_val.shape)
print("Validation years:", np.unique(years))
print("Test observations evaluated: 0")

if X_train.shape != (2488, 5, 36):
    raise ValueError("Unexpected training shape.")

if X_val.shape != (537, 5, 36):
    raise ValueError("Unexpected validation shape.")

if set(years) != {2019, 2020, 2021}:
    raise ValueError("Unexpected validation years.")

if features[15:18] != [
    "history_polar_political",
    "history_polar_society",
    "history_party_hate_speech"
]:
    raise ValueError("Historical feature ordering mismatch.")

if features[:6] != [
    "online_media_use",
    "sm_campaign_use",
    "sm_mobilisation_public",
    "disinfo_government",
    "disinfo_parties",
    "disinfo_foreign"
]:
    raise ValueError("Digital feature ordering mismatch.")

if not np.allclose(
    history_val[:, -1, :],
    previous_val,
    atol=1e-6,
    rtol=0
):
    raise ValueError("Previous outcome mismatch.")

# Matched feature sets.
# First 18 columns: substantive features.
# Last 18 columns: corresponding missingness indicators.

feature_sets = {
    "F1_History": [15, 16, 17],

    "F2_History_Controls":
        list(range(6, 18)),

    "F3_All":
        list(range(18))
}

def select_features(X, indices):

    selected = indices + [
        i + 18 for i in indices
    ]

    subset = X[:, :, selected]

    return subset.reshape(len(X), -1)

def metrics(y, predicted):

    return {
        "MAE": mean_absolute_error(y, predicted),
        "RMSE": np.sqrt(
            mean_squared_error(y, predicted)
        ),
        "R2": r2_score(y, predicted),
        "Bias": np.mean(predicted - y)
    }

records = []
predictions = []
year_records = []
feature_records = []

def evaluate(name, family, feature_set, objective, prediction):

    prediction = np.asarray(prediction)

    if prediction.shape != Y_val.shape:
        raise ValueError(f"Prediction shape mismatch: {name}")

    if not np.isfinite(prediction).all():
        raise ValueError(f"Invalid predictions: {name}")

    for j, target in enumerate(targets):

        results = metrics(
            Y_val[:, j],
            prediction[:, j]
        )

        records.append({
            "Model": name,
            "Family": family,
            "Feature_set": feature_set,
            "Objective": objective,
            "Target": target,
            "N": len(Y_val),
            **results
        })

        temp = pd.DataFrame({
            "Model": name,
            "Target": target,
            "iso3": countries,
            "target_year": years,
            "Actual": Y_val[:, j],
            "Predicted": prediction[:, j],
            "Previous": previous_val[:, j],
            "Actual_change":
                Y_val[:, j] - previous_val[:, j],
            "Predicted_change":
                prediction[:, j] - previous_val[:, j],
            "Absolute_error":
                np.abs(prediction[:, j] - Y_val[:, j])
        })

        predictions.append(temp)

        for year in sorted(np.unique(years)):

            mask = years == year

            year_records.append({
                "Model": name,
                "Target": target,
                "Year": int(year),
                "N": int(mask.sum()),
                **metrics(
                    Y_val[mask, j],
                    prediction[mask, j]
                )
            })

# Reference models.

print("\nREFERENCE BENCHMARKS")

evaluate(
    "Persistence",
    "Persistence",
    "Own_history",
    "Direct",
    previous_val
)

for order in [1, 3]:

    prediction = np.zeros_like(Y_val)

    for j in range(len(targets)):

        xtr = history_train[:, -order:, j][:, ::-1]
        xva = history_val[:, -order:, j][:, ::-1]

        model = LinearRegression()

        model.fit(xtr, Y_train[:, j])

        prediction[:, j] = model.predict(xva)

    evaluate(
        f"AR({order})",
        "Autoregression",
        "Own_history",
        "Direct",
        prediction
    )

    print(f"AR({order}) completed")

# Matched machine-learning experiments.
# Fixed settings for this initial comparison.

for set_name, indices in feature_sets.items():

    xtr = select_features(X_train, indices)
    xva = select_features(X_val, indices)

    print("\n" + "=" * 70)
    print("FEATURE SET:", set_name)
    print("Training shape:", xtr.shape)
    print("Validation shape:", xva.shape)

    print("Included variables:")

    for i in indices:

        print(" ", features[i])

        feature_records.append({
            "Feature_set": set_name,
            "Variable": features[i],
            "Feature_position": i
        })

    for objective in ["Direct", "Residual"]:

        target_train = (
            Y_train
            if objective == "Direct"
            else D_train
        )

        models = {
            "Ridge": Ridge(
                alpha=10.0,
                solver="svd"
            ),

            "RandomForest": RandomForestRegressor(
                n_estimators=300,
                max_depth=10,
                min_samples_leaf=5,
                max_features=1.0,
                random_state=SEED,
                n_jobs=-1
            )
        }

        for family, model in models.items():

            name = f"{family}_{objective}_{set_name}"

            print("\nRunning:", name, flush=True)

            model.fit(xtr, target_train)

            prediction = model.predict(xva)

            if objective == "Residual":

                prediction = previous_val + prediction

            evaluate(
                name,
                family,
                set_name,
                objective,
                prediction
            )

            print("Completed:", name, flush=True)

results = pd.DataFrame(records)
predictions = pd.concat(predictions, ignore_index=True)
year_results = pd.DataFrame(year_records)

feature_table = pd.DataFrame(feature_records)

ranking = (
    results.groupby(
        ["Model", "Family", "Feature_set", "Objective"],
        as_index=False
    )
    .agg(
        Mean_MAE=("MAE", "mean"),
        Mean_RMSE=("RMSE", "mean"),
        Mean_R2=("R2", "mean"),
        Mean_Bias=("Bias", "mean")
    )
    .sort_values("Mean_RMSE")
    .reset_index(drop=True)
)

ranking.insert(
    0, "Rank", np.arange(1, len(ranking) + 1)
)

# Verify previous validation results.

reference = pd.read_csv(
    ROOT / "Step23_Validation_Ranking.csv"
).set_index("Model")

for name in ["Persistence", "AR(1)", "AR(3)"]:

    observed = ranking[
        ranking["Model"] == name
    ].iloc[0]

    for metric in [
        "Mean_MAE",
        "Mean_RMSE",
        "Mean_R2"
    ]:

        if not np.isclose(
            observed[metric],
            reference.loc[name, metric],
            atol=1e-5,
            rtol=0
        ):
            raise ValueError(
                f"Reference mismatch: {name}, {metric}"
            )

print("\nStep 23 validation reproduction: PASS")

persistence_rmse = ranking.loc[
    ranking["Model"] == "Persistence",
    "Mean_RMSE"
].iloc[0]

ar3_rmse = ranking.loc[
    ranking["Model"] == "AR(3)",
    "Mean_RMSE"
].iloc[0]

ranking["RMSE_gain_vs_persistence_pct"] = (
    100 * (
        persistence_rmse - ranking["Mean_RMSE"]
    ) / persistence_rmse
)

ranking["RMSE_gain_vs_AR3_pct"] = (
    100 * (
        ar3_rmse - ranking["Mean_RMSE"]
    ) / ar3_rmse
)

# Incremental contribution of digital predictors.

incremental = []

for family in ["Ridge", "RandomForest"]:

    for objective in ["Direct", "Residual"]:

        subset = ranking[
            (ranking["Family"] == family) &
            (ranking["Objective"] == objective)
        ].set_index("Feature_set")

        history = subset.loc["F1_History"]
        controls = subset.loc["F2_History_Controls"]
        full = subset.loc["F3_All"]

        incremental.append({
            "Family": family,
            "Objective": objective,
            "History_RMSE": history["Mean_RMSE"],
            "History_controls_RMSE": controls["Mean_RMSE"],
            "All_features_RMSE": full["Mean_RMSE"],

            "All_vs_history_gain_pct":
                100 * (
                    history["Mean_RMSE"] -
                    full["Mean_RMSE"]
                ) / history["Mean_RMSE"],

            "Digital_incremental_gain_pct":
                100 * (
                    controls["Mean_RMSE"] -
                    full["Mean_RMSE"]
                ) / controls["Mean_RMSE"],

            "Digital_incremental_MAE_gain_pct":
                100 * (
                    controls["Mean_MAE"] -
                    full["Mean_MAE"]
                ) / controls["Mean_MAE"]
        })

incremental = pd.DataFrame(incremental)

year_summary = (
    year_results.groupby(
        ["Year", "Model"],
        as_index=False
    )
    .agg(
        Mean_MAE=("MAE", "mean"),
        Mean_RMSE=("RMSE", "mean"),
        Mean_R2=("R2", "mean")
    )
)

results.to_csv(
    OUT / "Step25_Target_Metrics.csv",
    index=False
)

ranking.to_csv(
    OUT / "Step25_Validation_Ranking.csv",
    index=False
)

predictions.to_csv(
    OUT / "Step25_Validation_Predictions.csv",
    index=False
)

incremental.to_csv(
    OUT / "Step25_Digital_Incremental_Value.csv",
    index=False
)

year_results.to_csv(
    OUT / "Step25_Year_Target_Metrics.csv",
    index=False
)

year_summary.to_csv(
    OUT / "Step25_Year_Performance.csv",
    index=False
)

feature_table.to_csv(
    OUT / "Step25_Feature_Definitions.csv",
    index=False
)

print("\n" + "=" * 90)
print("VALIDATION RANKING: 2019-2021")
print("=" * 90)

print(ranking[[
    "Rank",
    "Model",
    "Mean_MAE",
    "Mean_RMSE",
    "Mean_R2",
    "RMSE_gain_vs_persistence_pct"
]].round(7).to_string(index=False))

print("\n" + "=" * 90)
print("INCREMENTAL VALUE OF DIGITAL-POLITICAL FEATURES")
print("=" * 90)

print(
    incremental.round(7).to_string(index=False)
)

print("\nTARGET-SPECIFIC RESULTS: TOP FIVE MODELS")

top = ranking.head(5)["Model"].tolist()

print(
    results[
        results["Model"].isin(top)
    ][[
        "Model",
        "Target",
        "MAE",
        "RMSE",
        "R2"
    ]]
    .sort_values(["Target", "RMSE"])
    .round(6)
    .to_string(index=False)
)

print("\nYEAR-SPECIFIC RESULTS: TOP FIVE MODELS")

print(
    year_summary[
        year_summary["Model"].isin(top)
    ]
    .sort_values(["Year", "Mean_RMSE"])
    .round(6)
    .to_string(index=False)
)

print("\nSUMMARY")

print("Models evaluated:", len(ranking))

print(
    "Best validation RMSE model:",
    ranking.iloc[0]["Model"]
)

print(
    "Best validation RMSE:",
    round(ranking.iloc[0]["Mean_RMSE"], 7)
)

print(
    "Models outperforming persistence on RMSE:",
    (ranking["Mean_RMSE"] < persistence_rmse - 1e-10).sum()
)

print(
    "Models outperforming AR(3) on RMSE:",
    (ranking["Mean_RMSE"] < ar3_rmse - 1e-10).sum()
)

print("Test observations evaluated: 0")

print("\nResults saved:", OUT)
print("=" * 90)
print("STEP 25 COMPLETED")
print("=" * 90)
