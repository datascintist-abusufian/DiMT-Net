import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

BASE = Path(r"E:\Haque-Dissertation")
REV = BASE / "DiMT-Net_Journal_Revision"

OUT = REV / "06_ML_Benchmarks"
TABLES = BASE / "analysis_outputs" / "ai_models" / "tables"

pred = pd.read_csv(
    TABLES / "FINAL_Test_predictions_long.csv"
)

original_metrics = pd.read_csv(
    TABLES / "FINAL_Test_metrics_by_model_and_target.csv"
)

panel = pd.read_csv(
    BASE / "analysis_outputs" /
    "panel_analysis_sample_2000_2024.csv",
    low_memory=False
)

targets = [
    "polar_political",
    "polar_society",
    "party_hate_speech"
]

keys = ["iso3", "target_year", "Target"]

print("=" * 85)
print("STEP 21: PERSISTENCE AND MOVING-AVERAGE BENCHMARKS")
print("=" * 85)

print("Original prediction records:", len(pred))
print("Original models:", pred["Model"].nunique())
print("Countries:", pred["iso3"].nunique())
print("Targets:", pred["Target"].nunique())

if len(pred) != 9648:
    raise ValueError("Unexpected prediction count.")

if pred.duplicated(["Model"] + keys).any():
    raise ValueError("Duplicate model-country-year-target keys.")

if panel.duplicated(["iso3", "year"]).any():
    raise ValueError("Duplicate panel country-year keys.")

if set(pred["Target"]) != set(targets):
    raise ValueError("Unexpected target names.")

if set(pred["target_year"]) != {2022, 2023, 2024}:
    raise ValueError("Unexpected test years.")

if not np.isfinite(
    pred[["Actual", "Predicted"]].to_numpy()
).all():
    raise ValueError("Non-finite original predictions.")

# Confirm that every model uses the same observations.

counts = pred.groupby(keys)["Model"].nunique()

if not counts.eq(6).all():
    raise ValueError("Model evaluation keys differ.")

actual_spread = pred.groupby(keys)["Actual"].agg(
    lambda x: x.max() - x.min()
)

if actual_spread.max() > 1e-6:
    raise ValueError("Actual values differ between models.")

print("Model key matching: PASS")

# Convert analytical outcomes to long format.

history = panel[
    ["iso3", "year"] + targets
].melt(
    id_vars=["iso3", "year"],
    value_vars=targets,
    var_name="Target",
    value_name="Observed"
)

base = pred[
    pred["Model"] == "DiMT-Net"
][
    ["iso3", "country", "target_year", "Target", "Actual"]
].copy()

if len(base) != 1608:
    raise ValueError("Unexpected DiMT-Net prediction count.")

# Verify the scale of the observed outcomes.

current = history.rename(
    columns={
        "year": "target_year",
        "Observed": "Panel_actual"
    }
)

base = base.merge(
    current,
    on=keys,
    how="left",
    validate="one_to_one"
)

if base["Panel_actual"].isna().any():
    raise ValueError("Unmatched observed test outcomes.")

max_difference = (
    base["Actual"] - base["Panel_actual"]
).abs().max()

print("Maximum actual-value difference:", max_difference)

if max_difference > 1e-5:
    raise ValueError(
        "Prediction and panel target scales do not match."
    )

print("Original target scale verification: PASS")

# Match historical outcomes by exact calendar year.

for lag in [1, 2, 3]:

    previous = history.copy()

    previous["target_year"] = previous["year"] + lag

    previous = previous.rename(
        columns={"Observed": f"Lag_{lag}"}
    )

    base = base.merge(
        previous[keys + [f"Lag_{lag}"]],
        on=keys,
        how="left",
        validate="one_to_one"
    )

print("\nHISTORICAL OUTCOME COVERAGE")

coverage = base.groupby("Target")[
    ["Lag_1", "Lag_2", "Lag_3"]
].count()

print(coverage.to_string())

coverage.to_csv(
    OUT / "Step21_Historical_Outcome_Coverage.csv"
)

base["Persistence"] = base["Lag_1"]

base["Moving_Average_3Y"] = base[
    ["Lag_1", "Lag_2", "Lag_3"]
].mean(axis=1, skipna=False)

base.to_csv(
    OUT / "Step21_Historical_Outcome_Matching.csv",
    index=False
)

# Common evaluation sample for all eight models.

common = base.dropna(
    subset=["Persistence", "Moving_Average_3Y"]
).copy()

if common.empty:
    raise ValueError("No complete historical observations.")

print("\nCOMMON EVALUATION SAMPLE")

print("Original target records:", len(base))
print("Matched target records:", len(common))
print("Excluded target records:", len(base) - len(common))

print(
    common.groupby("Target").size().to_string()
)

original_matched = pred.merge(
    common[keys],
    on=keys,
    how="inner",
    validate="many_to_one"
)

new_predictions = []

for model_name in [
    "Persistence",
    "Moving_Average_3Y"
]:

    temp = common[
        ["iso3", "country", "target_year", "Target", "Actual"]
    ].copy()

    temp["Model"] = model_name
    temp["Predicted"] = common[model_name].to_numpy()

    temp["Error"] = (
        temp["Predicted"] - temp["Actual"]
    )

    temp["Absolute_error"] = temp["Error"].abs()

    new_predictions.append(temp)

combined = pd.concat(
    [original_matched] + new_predictions,
    ignore_index=True
)

if combined.duplicated(["Model"] + keys).any():
    raise ValueError("Duplicate combined prediction keys.")

if not combined.groupby(keys)["Model"].nunique().eq(8).all():
    raise ValueError("Unequal evaluation samples.")

def calculate_metrics(frame):

    y = frame["Actual"].to_numpy()
    p = frame["Predicted"].to_numpy()

    return {
        "N": len(frame),
        "MAE": mean_absolute_error(y, p),
        "RMSE": np.sqrt(mean_squared_error(y, p)),
        "R2": r2_score(y, p),
        "Bias": np.mean(p - y)
    }

# Reproduce all original model metrics on original test data.

checks = []

for (model, target), group in pred.groupby(
    ["Model", "Target"]
):

    metrics = calculate_metrics(group)

    ref = original_metrics[
        (original_metrics["Model"] == model) &
        (original_metrics["Target"] == target)
    ]

    if len(ref) != 1:
        raise ValueError("Original metric reference mismatch.")

    ref = ref.iloc[0]

    passed = all(
        np.isclose(
            metrics[k],
            ref[k],
            atol=1e-5,
            rtol=0
        )
        for k in ["MAE", "RMSE", "R2"]
    )

    checks.append({
        "Model": model,
        "Target": target,
        "Reproduced": passed
    })

checks = pd.DataFrame(checks)

print("\nORIGINAL MODEL REPRODUCTION")

print(
    "Reproduced:",
    checks["Reproduced"].sum(),
    "/",
    len(checks)
)

checks.to_csv(
    OUT / "Step21_Original_Metric_Reproduction.csv",
    index=False
)

if not checks["Reproduced"].all():
    raise ValueError("Original metric reproduction failed.")

# Evaluate all eight methods.

records = []

for (model, target), group in combined.groupby(
    ["Model", "Target"]
):

    records.append({
        "Model": model,
        "Target": target,
        **calculate_metrics(group)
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

# Year-specific performance.

year_records = []

for (model, target, year), group in combined.groupby(
    ["Model", "Target", "target_year"]
):

    year_records.append({
        "Model": model,
        "Target": target,
        "Year": year,
        **calculate_metrics(group)
    })

year_results = pd.DataFrame(year_records)

# Relative performance of DiMT-Net against each benchmark.

dimt = ranking[
    ranking["Model"] == "DiMT-Net"
].iloc[0]

comparisons = ranking[
    ranking["Model"] != "DiMT-Net"
].copy()

comparisons["DiMTNet_RMSE_reduction_pct"] = (
    100 * (
        comparisons["Mean_RMSE"] - dimt["Mean_RMSE"]
    ) / comparisons["Mean_RMSE"]
)

comparisons["DiMTNet_MAE_reduction_pct"] = (
    100 * (
        comparisons["Mean_MAE"] - dimt["Mean_MAE"]
    ) / comparisons["Mean_MAE"]
)

comparisons["DiMTNet_R2_difference"] = (
    dimt["Mean_R2"] - comparisons["Mean_R2"]
)

combined.to_csv(
    OUT / "Step21_All_Eight_Model_Predictions.csv",
    index=False
)

metrics.to_csv(
    OUT / "Step21_All_Model_Target_Metrics.csv",
    index=False
)

ranking.to_csv(
    OUT / "Step21_Eight_Model_Ranking.csv",
    index=False
)

year_results.to_csv(
    OUT / "Step21_Year_Specific_Performance.csv",
    index=False
)

comparisons.to_csv(
    OUT / "Step21_DiMTNet_Relative_Performance.csv",
    index=False
)

print("\n" + "=" * 85)
print("FINAL EIGHT-MODEL RANKING")
print("=" * 85)

print(ranking.round(7).to_string(index=False))

print("\nTARGET-SPECIFIC PERFORMANCE")

focus = metrics[
    metrics["Model"].isin([
        "DiMT-Net",
        "GRU",
        "Persistence",
        "Moving_Average_3Y"
    ])
]

print(
    focus.sort_values(
        ["Target", "RMSE"]
    ).round(7).to_string(index=False)
)

print("\nDiMT-Net RELATIVE PERFORMANCE")

print(comparisons[[
    "Model",
    "DiMTNet_RMSE_reduction_pct",
    "DiMTNet_MAE_reduction_pct",
    "DiMTNet_R2_difference"
]].round(5).to_string(index=False))

print("\nYEAR-SPECIFIC COMPARISON")

year_summary = (
    year_results[
        year_results["Model"].isin([
            "DiMT-Net",
            "GRU",
            "Persistence",
            "Moving_Average_3Y"
        ])
    ]
    .groupby(["Year", "Model"], as_index=False)
    .agg(
        Mean_MAE=("MAE", "mean"),
        Mean_RMSE=("RMSE", "mean"),
        Mean_R2=("R2", "mean")
    )
)

print(year_summary.round(6).to_string(index=False))

print("\nSUMMARY")

print("Models evaluated:", len(ranking))
print("Best RMSE model:", ranking.iloc[0]["Model"])

print(
    "DiMT-Net rank:",
    int(dimt["Rank"])
)

print(
    "Persistence rank:",
    int(
        ranking.loc[
            ranking["Model"] == "Persistence",
            "Rank"
        ].iloc[0]
    )
)

print("\nResults saved:", OUT)
print("=" * 85)
print("STEP 21 COMPLETED")
print("=" * 85)
