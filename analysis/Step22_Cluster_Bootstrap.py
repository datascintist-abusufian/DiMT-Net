import numpy as np
import pandas as pd
from pathlib import Path

BASE = Path(r"E:\Haque-Dissertation")
REV = BASE / "DiMT-Net_Journal_Revision"

INPUT = REV / "06_ML_Benchmarks"
OUT = REV / "09_Statistical_Validation"

B = 5000
SEED = 42

rng = np.random.default_rng(SEED)

df = pd.read_csv(
    INPUT / "Step21_All_Eight_Model_Predictions.csv"
)

ranking = pd.read_csv(
    INPUT / "Step21_Eight_Model_Ranking.csv"
).set_index("Model")

models = [
    "DiMT-Net",
    "Persistence",
    "Moving_Average_3Y",
    "GRU",
    "Random Forest",
    "MLP",
    "HistGradientBoosting",
    "Ridge"
]

targets = [
    "polar_political",
    "polar_society",
    "party_hate_speech"
]

keys = ["iso3", "target_year", "Target"]

print("=" * 85)
print("STEP 22: PAIRED COUNTRY-CLUSTERED BOOTSTRAP")
print("=" * 85)

print("Bootstrap replications:", B)
print("Random seed:", SEED)
print("Prediction records:", len(df))
print("Countries:", df["iso3"].nunique())
print("Models:", df["Model"].nunique())

if set(df["Model"]) != set(models):
    raise ValueError("Unexpected model names.")

if set(df["Target"]) != set(targets):
    raise ValueError("Unexpected target names.")

if len(df) != 12864:
    raise ValueError("Unexpected prediction count.")

if df.duplicated(["Model"] + keys).any():
    raise ValueError("Duplicate prediction keys.")

if not df.groupby(keys)["Model"].nunique().eq(8).all():
    raise ValueError("Unmatched model observations.")

if not np.isfinite(
    df[["Actual", "Predicted"]].to_numpy()
).all():
    raise ValueError("Missing prediction values.")

actual_check = df.groupby(keys)["Actual"].agg(
    ["min", "max"]
)

if (actual_check["max"] - actual_check["min"]).max() > 1e-6:
    raise ValueError("Actual outcomes differ across models.")

countries = sorted(df["iso3"].unique())

C = len(countries)
M = len(models)
T = len(targets)

if C != 179:
    raise ValueError("Unexpected country count.")

# Country-level sufficient statistics.
# Each bootstrap draw retains entire country clusters.

counts = np.zeros((C, T))
sum_y = np.zeros((C, T))
sum_y2 = np.zeros((C, T))

abs_error = np.zeros((C, T, M))
sq_error = np.zeros((C, T, M))

for j, target in enumerate(targets):

    sub = df[df["Target"] == target].copy()

    actual = sub[
        sub["Model"] == "DiMT-Net"
    ].copy()

    grouped = actual.groupby("iso3")["Actual"]

    counts[:, j] = (
        grouped.count()
        .reindex(countries, fill_value=0)
        .to_numpy()
    )

    sum_y[:, j] = (
        grouped.sum()
        .reindex(countries, fill_value=0)
        .to_numpy()
    )

    sum_y2[:, j] = (
        actual.assign(y2=actual["Actual"] ** 2)
        .groupby("iso3")["y2"]
        .sum()
        .reindex(countries, fill_value=0)
        .to_numpy()
    )

    for k, model in enumerate(models):

        block = sub[sub["Model"] == model].copy()

        error = block["Predicted"] - block["Actual"]

        block["ae"] = error.abs()
        block["se"] = error ** 2

        grouped_errors = (
            block.groupby("iso3")[["ae", "se"]]
            .sum()
            .reindex(countries, fill_value=0)
        )

        abs_error[:, j, k] = grouped_errors["ae"]
        sq_error[:, j, k] = grouped_errors["se"]

def metrics(weights):

    n = weights @ counts
    sy = weights @ sum_y
    sy2 = weights @ sum_y2

    sae = np.einsum(
        "bc,ctm->btm",
        weights, abs_error,
        optimize=True
    )

    sse = np.einsum(
        "bc,ctm->btm",
        weights, sq_error,
        optimize=True
    )

    if (n <= 0).any():
        raise ValueError("Empty bootstrap target.")

    sst = sy2 - (sy ** 2 / n)

    if (sst <= 0).any():
        raise ValueError("Invalid target variance.")

    mae = sae / n[:, :, None]
    rmse = np.sqrt(sse / n[:, :, None])
    r2 = 1 - sse / sst[:, :, None]

    return {
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    }

# Verify original point estimates.

observed = metrics(np.ones((1, C)))

print("\nSTEP 21 REPRODUCTION CHECK")

for k, model in enumerate(models):

    for metric in ["MAE", "RMSE", "R2"]:

        value = observed[metric][0, :, k].mean()

        expected = ranking.loc[
            model, "Mean_" + metric
        ]

        if not np.isclose(
            value, expected,
            atol=1e-6, rtol=0
        ):
            raise ValueError(
                f"Metric mismatch: {model}, {metric}"
            )

    print(model, "PASS")

# Resample countries with replacement.

weights = rng.multinomial(
    C,
    np.full(C, 1 / C),
    size=B
)

bootstrap = metrics(weights)

print("\nBootstrap calculations completed.")

records = []
distributions = {}

for metric in ["MAE", "RMSE", "R2"]:

    for k in range(1, len(models)):

        model = models[k]

        if metric in ["MAE", "RMSE"]:

            difference = (
                bootstrap[metric][:, :, k]
                - bootstrap[metric][:, :, 0]
            )

            point = (
                observed[metric][0, :, k]
                - observed[metric][0, :, 0]
            )

        else:

            difference = (
                bootstrap[metric][:, :, 0]
                - bootstrap[metric][:, :, k]
            )

            point = (
                observed[metric][0, :, 0]
                - observed[metric][0, :, k]
            )

        distributions[f"{model}_{metric}"] = (
            difference.mean(axis=1)
        )

        for j, target in enumerate(targets + ["Overall"]):

            if target == "Overall":

                values = difference.mean(axis=1)
                estimate = point.mean()

            else:

                values = difference[:, j]
                estimate = point[j]

            lower, upper = np.percentile(
                values, [2.5, 97.5]
            )

            if lower > 0:
                interpretation = "Favours DiMT-Net"

            elif upper < 0:
                interpretation = "Favours benchmark"

            else:
                interpretation = "Interval includes zero"

            records.append({
                "Benchmark": model,
                "Target": target,
                "Metric": metric,
                "Observed_difference": estimate,
                "Bootstrap_mean": values.mean(),
                "Bootstrap_SE": values.std(ddof=1),
                "CI95_lower": lower,
                "CI95_upper": upper,
                "Proportion_favouring_DiMTNet":
                    (values > 0).mean(),
                "Interpretation": interpretation,
                "Replications": B,
                "Countries": C,
                "Seed": SEED
            })

results = pd.DataFrame(records)

results.to_csv(
    OUT / "Step22_All_Bootstrap_Comparisons.csv",
    index=False
)

pd.DataFrame(distributions).to_csv(
    OUT / "Step22_Bootstrap_Distributions.csv",
    index=False
)

overall = results[
    results["Target"] == "Overall"
].copy()

overall.to_csv(
    OUT / "Step22_Overall_Bootstrap_Results.csv",
    index=False
)

print("\n" + "=" * 85)
print("OVERALL RMSE DIFFERENCES")
print("=" * 85)

columns = [
    "Benchmark",
    "Observed_difference",
    "CI95_lower",
    "CI95_upper",
    "Interpretation"
]

for metric in ["RMSE", "MAE", "R2"]:

    print("\nMETRIC:", metric)

    print(
        overall[
            overall["Metric"] == metric
        ][columns].round(7).to_string(index=False)
    )

print("\n" + "=" * 85)
print("TARGET-SPECIFIC PERSISTENCE COMPARISONS")
print("=" * 85)

focus = results[
    results["Benchmark"].isin([
        "Persistence",
        "Moving_Average_3Y"
    ]) &
    (results["Target"] != "Overall") &
    (results["Metric"] == "RMSE")
]

print(focus[[
    "Benchmark",
    "Target",
    "Observed_difference",
    "CI95_lower",
    "CI95_upper",
    "Interpretation"
]].round(7).to_string(index=False))

print("\nSUMMARY")

print("Bootstrap replications:", B)
print("Countries resampled:", C)
print("Total comparisons:", len(results))

print(
    "Point estimate reproduction: PASS"
)

print("\nPositive differences favour DiMT-Net.")
print("Negative differences favour benchmark.")

print("\nResults saved:", OUT)
print("=" * 85)
print("STEP 22 COMPLETED")
print("=" * 85)
