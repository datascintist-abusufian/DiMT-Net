import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

BASE = Path(r"E:\Haque-Dissertation")
REV = BASE / "DiMT-Net_Journal_Revision"
OUT = REV / "06_ML_Benchmarks"

panel = pd.read_csv(
    BASE / "analysis_outputs" /
    "panel_analysis_sample_2000_2024.csv",
    low_memory=False
)

metadata = pd.read_csv(
    BASE / "analysis_outputs" /
    "ai_models" / "splits" /
    "DiMTNet_temporal_split_metadata.csv"
)

original = pd.read_csv(
    OUT / "Step21_All_Eight_Model_Predictions.csv"
)

reference = pd.read_csv(
    OUT / "Step21_Eight_Model_Ranking.csv"
).set_index("Model")

targets = [
    "polar_political",
    "polar_society",
    "party_hate_speech"
]

keys = ["iso3", "target_year", "Target"]

print("=" * 85)
print("STEP 23: AUTOREGRESSIVE FORECASTING BENCHMARKS")
print("=" * 85)

if panel.duplicated(["iso3", "year"]).any():
    raise ValueError("Duplicate country-year keys.")

if metadata.duplicated(["iso3", "target_year"]).any():
    raise ValueError("Duplicate sequence keys.")

if not (
    metadata["input_end_year"]
    == metadata["target_year"] - 1
).all():
    raise ValueError("Invalid forecasting window.")

if not (
    metadata["input_start_year"]
    == metadata["target_year"] - 5
).all():
    raise ValueError("Invalid historical window.")

print("Metadata sequences:", len(metadata))
print("Countries:", metadata["iso3"].nunique())
print("Temporal window verification: PASS")

data = metadata[
    ["iso3", "country", "target_year"]
].copy()

# Match actual outcomes and historical calendar-year values.

for lag in [0, 1, 2, 3]:

    temp = panel[
        ["iso3", "year"] + targets
    ].copy()

    temp["target_year"] = temp["year"] + lag

    temp = temp.rename(
        columns={
            target: f"L{lag}_{target}"
            for target in targets
        }
    )

    temp = temp.drop(columns="year")

    data = data.merge(
        temp,
        on=["iso3", "target_year"],
        how="left",
        validate="one_to_one"
    )

data = data.sort_values(
    ["iso3", "target_year"]
).reset_index(drop=True)

train = data[
    data["target_year"].between(2005, 2018)
].copy()

validation = data[
    data["target_year"].between(2019, 2021)
].copy()

development = data[
    data["target_year"].between(2005, 2021)
].copy()

test = data[
    data["target_year"].between(2022, 2024)
].copy()

print("\nTEMPORAL SPLITS")

print("Training:", len(train))
print("Validation:", len(validation))
print("Development:", len(development))
print("Test:", len(test))

if (
    len(train),
    len(validation),
    len(development),
    len(test)
) != (2488, 537, 3025, 536):

    raise ValueError("Temporal split mismatch.")

print("Original temporal split reproduction: PASS")

lag_columns = [
    f"L{lag}_{target}"
    for target in targets
    for lag in [0, 1, 2, 3]
]

print("\nMISSING HISTORICAL OBSERVATIONS")

print(
    data[lag_columns].isna().sum().to_string()
)

if test[lag_columns].isna().any().any():
    raise ValueError("Missing test historical outcomes.")

if validation[lag_columns].isna().any().any():
    raise ValueError("Missing validation historical outcomes.")

data.to_csv(
    OUT / "Step23_AR_Model_Dataset.csv",
    index=False
)

def calculate_metrics(y, predicted):

    y = np.asarray(y)
    predicted = np.asarray(predicted)

    return {
        "N": len(y),
        "MAE": mean_absolute_error(y, predicted),
        "RMSE": np.sqrt(mean_squared_error(y, predicted)),
        "R2": r2_score(y, predicted),
        "Bias": np.mean(predicted - y)
    }

validation_results = []
test_predictions = []
coefficients = []

print("\n" + "=" * 85)
print("ESTIMATING AUTOREGRESSIVE MODELS")
print("=" * 85)

for target in targets:

    y_col = f"L0_{target}"

    # Common fitting observations across AR orders.
    all_required = [
        f"L{i}_{target}" for i in range(4)
    ]

    fit_train = train.dropna(
        subset=all_required
    ).copy()

    fit_dev = development.dropna(
        subset=all_required
    ).copy()

    print("\nTarget:", target)
    print("Complete training observations:", len(fit_train))
    print("Complete development observations:", len(fit_dev))

    # Historical benchmarks on validation data.

    for name, prediction in [
        (
            "Persistence",
            validation[f"L1_{target}"].to_numpy()
        ),
        (
            "Moving_Average_3Y",
            validation[
                [f"L{i}_{target}" for i in range(1, 4)]
            ].mean(axis=1, skipna=False).to_numpy()
        )
    ]:

        validation_results.append({
            "Model": name,
            "Target": target,
            **calculate_metrics(
                validation[y_col],
                prediction
            )
        })

    for order in [1, 3]:

        model_name = f"AR({order})"

        features = [
            f"L{i}_{target}"
            for i in range(1, order + 1)
        ]

        # Training and validation stage.

        model = LinearRegression()

        model.fit(
            fit_train[features],
            fit_train[y_col]
        )

        val_prediction = model.predict(
            validation[features]
        )

        validation_results.append({
            "Model": model_name,
            "Target": target,
            **calculate_metrics(
                validation[y_col],
                val_prediction
            )
        })

        coefficients.append({
            "Stage": "Training_2005_2018",
            "Model": model_name,
            "Target": target,
            "N": len(fit_train),
            "Intercept": model.intercept_,
            "Lag1": model.coef_[0],
            "Lag2": (
                model.coef_[1]
                if order == 3 else np.nan
            ),
            "Lag3": (
                model.coef_[2]
                if order == 3 else np.nan
            ),
            "Coefficient_sum": model.coef_.sum()
        })

        # Final development-period refit.

        final = LinearRegression()

        final.fit(
            fit_dev[features],
            fit_dev[y_col]
        )

        prediction = final.predict(
            test[features]
        )

        coefficients.append({
            "Stage": "Refit_2005_2021",
            "Model": model_name,
            "Target": target,
            "N": len(fit_dev),
            "Intercept": final.intercept_,
            "Lag1": final.coef_[0],
            "Lag2": (
                final.coef_[1]
                if order == 3 else np.nan
            ),
            "Lag3": (
                final.coef_[2]
                if order == 3 else np.nan
            ),
            "Coefficient_sum": final.coef_.sum()
        })

        temp = test[
            ["iso3", "country", "target_year"]
        ].copy()

        temp["Target"] = target
        temp["Model"] = model_name
        temp["Actual"] = test[y_col].to_numpy()
        temp["Predicted"] = prediction

        test_predictions.append(temp)

        print(model_name, "completed")

ar = pd.concat(
    test_predictions,
    ignore_index=True
)

# Confirm exact test-key alignment with original models.

actual_reference = original[
    original["Model"] == "DiMT-Net"
][keys + ["Actual"]].copy()

actual_reference = actual_reference.rename(
    columns={"Actual": "Original_actual"}
)

ar = ar.merge(
    actual_reference,
    on=keys,
    how="left",
    validate="many_to_one",
    indicator=True
)

if not ar["_merge"].eq("both").all():
    raise ValueError("AR test observations do not match.")

difference = (
    ar["Actual"] - ar["Original_actual"]
).abs().max()

print("\nMaximum actual-value difference:", difference)

if difference > 1e-5:
    raise ValueError("Outcome scale mismatch.")

# Use identical original test labels.

ar["Actual"] = ar["Original_actual"]

ar = ar.drop(
    columns=["Original_actual", "_merge"]
)

ar["Error"] = ar["Predicted"] - ar["Actual"]
ar["Absolute_error"] = ar["Error"].abs()

combined = pd.concat(
    [original, ar],
    ignore_index=True
)

if combined.duplicated(["Model"] + keys).any():
    raise ValueError("Duplicate evaluation keys.")

if not combined.groupby(keys)["Model"].nunique().eq(10).all():
    raise ValueError("Unequal model evaluation samples.")

if len(combined) != 16080:
    raise ValueError("Unexpected combined prediction count.")

print("Original test-key matching: PASS")

records = []

for (model, target), group in combined.groupby(
    ["Model", "Target"]
):

    records.append({
        "Model": model,
        "Target": target,
        **calculate_metrics(
            group["Actual"],
            group["Predicted"]
        )
    })

metrics = pd.DataFrame(records)

ranking = (
    metrics.groupby("Model", as_index=False)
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

# Verify the original eight-model results.

for model in reference.index:

    row = ranking[
        ranking["Model"] == model
    ].iloc[0]

    for metric in [
        "Mean_MAE",
        "Mean_RMSE",
        "Mean_R2"
    ]:

        if not np.isclose(
            row[metric],
            reference.loc[model, metric],
            atol=1e-6,
            rtol=0
        ):
            raise ValueError(
                f"Step 21 mismatch: {model}, {metric}"
            )

print("Step 21 reproduction: PASS")

validation_results = pd.DataFrame(validation_results)
coefficients = pd.DataFrame(coefficients)

validation_ranking = (
    validation_results.groupby("Model", as_index=False)
    .agg(
        Mean_MAE=("MAE", "mean"),
        Mean_RMSE=("RMSE", "mean"),
        Mean_R2=("R2", "mean")
    )
    .sort_values("Mean_RMSE")
)

year_records = []

for (model, target, year), group in combined.groupby(
    ["Model", "Target", "target_year"]
):

    year_records.append({
        "Model": model,
        "Target": target,
        "Year": year,
        **calculate_metrics(
            group["Actual"],
            group["Predicted"]
        )
    })

year_results = pd.DataFrame(year_records)

year_summary = (
    year_results.groupby(
        ["Year", "Model"], as_index=False
    )
    .agg(
        Mean_MAE=("MAE", "mean"),
        Mean_RMSE=("RMSE", "mean"),
        Mean_R2=("R2", "mean")
    )
)

persistence_rmse = ranking.loc[
    ranking["Model"] == "Persistence",
    "Mean_RMSE"
].iloc[0]

ranking["RMSE_reduction_vs_persistence_pct"] = (
    100 * (
        persistence_rmse - ranking["Mean_RMSE"]
    ) / persistence_rmse
)

combined.to_csv(
    OUT / "Step23_All_Ten_Model_Predictions.csv",
    index=False
)

metrics.to_csv(
    OUT / "Step23_Target_Specific_Metrics.csv",
    index=False
)

ranking.to_csv(
    OUT / "Step23_Ten_Model_Ranking.csv",
    index=False
)

validation_results.to_csv(
    OUT / "Step23_Validation_Metrics.csv",
    index=False
)

validation_ranking.to_csv(
    OUT / "Step23_Validation_Ranking.csv",
    index=False
)

coefficients.to_csv(
    OUT / "Step23_AR_Coefficients.csv",
    index=False
)

year_results.to_csv(
    OUT / "Step23_Year_Specific_Metrics.csv",
    index=False
)

print("\n" + "=" * 85)
print("VALIDATION PERFORMANCE: 2019-2021")
print("=" * 85)

print(
    validation_ranking.round(7).to_string(index=False)
)

print("\nFINAL AUTOREGRESSIVE COEFFICIENTS\n")

print(
    coefficients[
        coefficients["Stage"] == "Refit_2005_2021"
    ].round(7).to_string(index=False)
)

print("\n" + "=" * 85)
print("FINAL TEN-MODEL TEST RANKING")
print("=" * 85)

print(
    ranking.round(7).to_string(index=False)
)

print("\nTARGET-SPECIFIC BENCHMARK COMPARISON\n")

focus = [
    "Persistence",
    "Moving_Average_3Y",
    "AR(1)",
    "AR(3)",
    "DiMT-Net"
]

print(
    metrics[
        metrics["Model"].isin(focus)
    ].sort_values(
        ["Target", "RMSE"]
    ).round(7).to_string(index=False)
)

print("\nYEAR-SPECIFIC PERFORMANCE\n")

print(
    year_summary[
        year_summary["Model"].isin(focus)
    ].sort_values(
        ["Year", "Mean_RMSE"]
    ).round(7).to_string(index=False)
)

print("\nSUMMARY")

print("Total models:", len(ranking))
print("Prediction records:", len(combined))
print("Best RMSE model:", ranking.iloc[0]["Model"])

for model in ["Persistence", "AR(1)", "AR(3)", "DiMT-Net"]:

    row = ranking[
        ranking["Model"] == model
    ].iloc[0]

    print(
        model,
        "| Rank:", int(row["Rank"]),
        "| RMSE:", round(row["Mean_RMSE"], 6)
    )

print("\nResults saved:", OUT)
print("=" * 85)
print("STEP 23 COMPLETED")
print("=" * 85)
