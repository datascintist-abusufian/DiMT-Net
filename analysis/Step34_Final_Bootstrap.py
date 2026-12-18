from pathlib import Path
import numpy as np
import pandas as pd
import json
import hashlib
import time

REV = Path(
    r"E:\Haque-Dissertation\DiMT-Net_Journal_Revision"
)

ROOT = (
    REV / "06_ML_Benchmarks" /
    "Step33_Final_Matched_Evaluation"
)

SOURCE = (
    ROOT / "Step33B_Final_Results" /
    "Step33B_All_Predictions.csv"
)

RANKING = (
    ROOT / "Step33B_Final_Results" /
    "Step33B_Final_21_Model_Ranking.csv"
)

MANIFEST = (
    ROOT / "Step33C_Final_Verification" /
    "Step33C_Verified_Manifest.json"
)

OUT = (
    REV / "09_Statistical_Validation" /
    "Step34_Final_Bootstrap"
)

OUT.mkdir(parents=True, exist_ok=True)

B = 5000
SEED = 42

start = time.perf_counter()

print("=" * 100)
print("STEP 34: FINAL PAIRED COUNTRY-CLUSTERED BOOTSTRAP")
print("=" * 100)

print("Bootstrap replications:", B)
print("Random seed:", SEED)
print("Confidence level: 95%")
print("Model retraining: DISABLED")

# ----------------------------------------------------------
# 1. Validate verified source files
# ----------------------------------------------------------

manifest = json.loads(
    MANIFEST.read_text(encoding="utf-8")
)

if manifest["Verified"] is not True:
    raise ValueError("Verification manifest invalid.")

prediction_hash = hashlib.sha256(
    SOURCE.read_bytes()
).hexdigest()

if prediction_hash != manifest["Prediction_SHA256"]:
    raise ValueError("Prediction file fingerprint mismatch.")

print("Prediction SHA256 verification: PASS")

df = pd.read_csv(SOURCE)

ranking = pd.read_csv(RANKING)

if len(df) != 49848:
    raise ValueError("Prediction record count mismatch.")

if df["Model"].nunique() != 21:
    raise ValueError("Model count mismatch.")

if df["iso3"].nunique() != 179:
    raise ValueError("Country count mismatch.")

if set(df["Year"]) != {2022, 2023, 2024}:
    raise ValueError("Evaluation year mismatch.")

if df.duplicated(
    ["Model", "Seed", "Target", "iso3", "Year"]
).any():
    raise ValueError("Duplicate prediction records.")

if not np.isfinite(
    df[["Actual", "Predicted"]].to_numpy()
).all():
    raise ValueError("Non-finite predictions.")

targets = [
    "polar_political",
    "polar_society",
    "party_hate_speech"
]

models = ranking.sort_values(
    "RMSE_rank"
)["Model"].tolist()

countries = sorted(df["iso3"].unique())

G = len(countries)

country_map = {
    country: i
    for i, country in enumerate(countries)
}

print("\nSOURCE DATA")
print("Countries:", G)
print("Models:", len(models))
print("Targets:", len(targets))
print("Prediction records:", len(df))

# ----------------------------------------------------------
# 2. Construct common evaluation keys
# ----------------------------------------------------------

reference = df[
    (df["Model"] == "Persistence") &
    (df["Seed"] == -1)
][
    ["iso3", "Year", "Target", "Actual"]
].copy()

reference = reference.sort_values(
    ["iso3", "Year", "Target"]
).reset_index(drop=True)

if len(reference) != 1608:
    raise ValueError("Reference key mismatch.")

if reference.duplicated(
    ["iso3", "Year", "Target"]
).any():
    raise ValueError("Duplicate reference keys.")

reference_keys = set(
    map(
        tuple,
        reference[
            ["iso3", "Year", "Target"]
        ].to_numpy()
    )
)

for (model, seed), group in df.groupby(
    ["Model", "Seed"]
):

    keys = set(
        map(
            tuple,
            group[
                ["iso3", "Year", "Target"]
            ].to_numpy()
        )
    )

    if keys != reference_keys:
        raise ValueError(
            f"Unmatched evaluation keys: {model}, {seed}"
        )

    matched = reference.merge(
        group[
            ["iso3", "Year", "Target", "Actual"]
        ],
        on=["iso3", "Year", "Target"],
        validate="one_to_one",
        suffixes=("_reference", "_model")
    )

    if not np.allclose(
        matched["Actual_reference"],
        matched["Actual_model"],
        atol=1e-10,
        rtol=0
    ):
        raise ValueError(
            f"Actual outcome mismatch: {model}"
        )

print("Matched country-year-target keys: PASS")
print("Actual outcome matching: PASS")

# ----------------------------------------------------------
# 3. Country bootstrap weights
# ----------------------------------------------------------

rng = np.random.default_rng(SEED)

weights = rng.multinomial(
    G,
    np.full(G, 1.0 / G),
    size=B
).astype(np.float64)

# The first row reproduces the original sample.

W = np.vstack([
    np.ones((1, G), dtype=float),
    weights
])

if not np.all(W.sum(axis=1) == G):
    raise ValueError("Bootstrap weight mismatch.")

np.savez_compressed(
    OUT / "Step34_Country_Bootstrap_Weights.npz",
    weights=weights.astype(np.int16),
    countries=np.asarray(countries)
)

print("Paired bootstrap weights generated: PASS")

# ----------------------------------------------------------
# 4. Country-level sufficient statistics
# ----------------------------------------------------------

def country_sum(group, values):

    ids = group["iso3"].map(
        country_map
    ).to_numpy(dtype=int)

    return np.bincount(
        ids,
        weights=np.asarray(values, dtype=float),
        minlength=G
    )

target_denominators = {}

for target in targets:

    part = reference[
        reference["Target"] == target
    ]

    actual = part["Actual"].to_numpy()

    counts = country_sum(
        part,
        np.ones(len(part))
    )

    sum_y = country_sum(part, actual)

    sum_y2 = country_sum(
        part,
        actual ** 2
    )

    n = W @ counts

    sy = W @ sum_y
    sy2 = W @ sum_y2

    total_ss = sy2 - sy ** 2 / n

    if (
        (n <= 0).any()
        or (total_ss <= 0).any()
    ):
        raise ValueError(
            "Invalid bootstrap target variance."
        )

    target_denominators[target] = (
        n,
        total_ss
    )

# ----------------------------------------------------------
# 5. Bootstrap model performance
# ----------------------------------------------------------

metrics = ["RMSE", "MAE", "R2"]

performance = {}

for number, model in enumerate(models, start=1):

    print(
        f"Processing {number:02d}/21 | {model}",
        flush=True
    )

    part = df[df["Model"] == model]

    seeds = sorted(part["Seed"].unique())

    if len(seeds) not in [1, 3]:
        raise ValueError("Unexpected seed count.")

    seed_results = []

    for seed in seeds:

        observations = part[
            part["Seed"] == seed
        ]

        target_results = []

        for target in targets:

            group = observations[
                observations["Target"] == target
            ]

            if len(group) != 536:
                raise ValueError(
                    "Target sample mismatch."
                )

            error = (
                group["Predicted"].to_numpy() -
                group["Actual"].to_numpy()
            )

            squared = country_sum(
                group,
                error ** 2
            )

            absolute = country_sum(
                group,
                np.abs(error)
            )

            n, total_ss = target_denominators[
                target
            ]

            sse = W @ squared

            sae = W @ absolute

            rmse = np.sqrt(sse / n)

            mae = sae / n

            r2 = 1 - sse / total_ss

            target_results.append(
                np.column_stack([
                    rmse,
                    mae,
                    r2
                ])
            )

        seed_results.append(
            np.stack(
                target_results,
                axis=1
            )
        )

    # Average seed-specific performance metrics.
    # Predictions are not averaged before scoring.

    averaged = np.mean(
        np.stack(seed_results, axis=0),
        axis=0
    )

    if not np.isfinite(averaged).all():
        raise ValueError(
            f"Non-finite bootstrap results: {model}"
        )

    performance[model] = averaged

# Dimensions: replication, model, target, metric

P = np.stack(
    [performance[m] for m in models],
    axis=1
)

overall = P.mean(axis=2)

print("\nBootstrap performance shape:", P.shape)
print("Overall performance shape:", overall.shape)

np.savez_compressed(
    OUT / "Step34_Bootstrap_Distributions.npz",
    overall=overall,
    target_specific=P,
    models=np.asarray(models),
    targets=np.asarray(targets),
    metrics=np.asarray(metrics)
)

# ----------------------------------------------------------
# 6. Reproduce original point estimates
# ----------------------------------------------------------

checks = []

for i, model in enumerate(models):

    original = ranking[
        ranking["Model"] == model
    ].iloc[0]

    for j, metric in enumerate(metrics):

        reference_value = original[
            f"Mean_{metric}"
        ]

        observed = overall[0, i, j]

        difference = abs(
            observed - reference_value
        )

        checks.append({
            "Model": model,
            "Metric": metric,
            "Original": reference_value,
            "Reproduced": observed,
            "Absolute_difference": difference,
            "Verified": difference < 1e-8
        })

checks = pd.DataFrame(checks)

checks.to_csv(
    OUT / "Step34_Point_Estimate_Reproduction.csv",
    index=False
)

print("\nPOINT ESTIMATE VERIFICATION")

print(
    "Verified:",
    int(checks["Verified"].sum()),
    "/",
    len(checks)
)

print(
    "Maximum numerical difference:",
    checks["Absolute_difference"].max()
)

if not checks["Verified"].all():
    raise ValueError("Point estimate reproduction failed.")

# ----------------------------------------------------------
# 7. Individual model confidence intervals
# ----------------------------------------------------------

def interval(values):

    return np.quantile(
        values,
        [0.025, 0.975]
    )

model_records = []
target_records = []

for i, model in enumerate(models):

    for j, metric in enumerate(metrics):

        values = overall[1:, i, j]

        lower, upper = interval(values)

        model_records.append({
            "Model": model,
            "Metric": metric,
            "Observed": overall[0, i, j],
            "Bootstrap_mean": values.mean(),
            "Bootstrap_SE": values.std(ddof=1),
            "CI95_lower": lower,
            "CI95_upper": upper
        })

        for k, target in enumerate(targets):

            values = P[1:, i, k, j]

            lower, upper = interval(values)

            target_records.append({
                "Model": model,
                "Target": target,
                "Metric": metric,
                "Observed": P[0, i, k, j],
                "Bootstrap_SE": values.std(ddof=1),
                "CI95_lower": lower,
                "CI95_upper": upper
            })

model_ci = pd.DataFrame(model_records)

target_ci = pd.DataFrame(target_records)

model_ci.to_csv(
    OUT / "Step34_Model_Confidence_Intervals.csv",
    index=False
)

target_ci.to_csv(
    OUT / "Step34_Target_Confidence_Intervals.csv",
    index=False
)

print("\n" + "=" * 105)
print("MODEL-SPECIFIC RMSE CONFIDENCE INTERVALS")
print("=" * 105)

print(
    model_ci[
        model_ci["Metric"] == "RMSE"
    ].sort_values(
        "Observed"
    ).round(7).to_string(index=False)
)

# ----------------------------------------------------------
# 8. All pairwise comparisons
#
# Positive differences favour the candidate.
# Negative differences favour the baseline.
# ----------------------------------------------------------

def get_difference(baseline, candidate, metric_index):

    if metric_index in [0, 1]:

        return baseline - candidate

    return candidate - baseline

pair_records = []
target_pair_records = []

rmse_distributions = []
rmse_keys = []

for i in range(len(models)):

    for j in range(i + 1, len(models)):

        baseline = models[i]
        candidate = models[j]

        for k, metric in enumerate(metrics):

            difference = get_difference(
                overall[:, i, k],
                overall[:, j, k],
                k
            )

            lower, upper = interval(
                difference[1:]
            )

            pair_records.append({
                "Baseline": baseline,
                "Candidate": candidate,
                "Metric": metric,
                "Observed_gain": difference[0],
                "Bootstrap_SE":
                    difference[1:].std(ddof=1),
                "CI95_lower": lower,
                "CI95_upper": upper,
                "Bootstrap_fraction_positive":
                    np.mean(difference[1:] > 0),
                "Interpretation":
                    "Favours candidate"
                    if lower > 0
                    else "Favours baseline"
                    if upper < 0
                    else "Interval includes zero"
            })

            if metric == "RMSE":

                rmse_distributions.append(
                    difference
                )

                rmse_keys.append((
                    baseline,
                    candidate
                ))

            for h, target in enumerate(targets):

                d = get_difference(
                    P[:, i, h, k],
                    P[:, j, h, k],
                    k
                )

                lo, hi = interval(d[1:])

                target_pair_records.append({
                    "Baseline": baseline,
                    "Candidate": candidate,
                    "Target": target,
                    "Metric": metric,
                    "Observed_gain": d[0],
                    "Bootstrap_SE":
                        d[1:].std(ddof=1),
                    "CI95_lower": lo,
                    "CI95_upper": hi
                })

pairs = pd.DataFrame(pair_records)

target_pairs = pd.DataFrame(
    target_pair_records
)

pairs.to_csv(
    OUT / "Step34_All_Pairwise_Comparisons.csv",
    index=False
)

target_pairs.to_csv(
    OUT / "Step34_Target_Pairwise_Comparisons.csv",
    index=False
)

# ----------------------------------------------------------
# 9. Simultaneous RMSE confidence intervals
#    Bootstrap maximum standardised deviation
# ----------------------------------------------------------

differences = np.column_stack(
    rmse_distributions
)

observed = differences[0]

bootstrap = differences[1:]

se = bootstrap.std(
    axis=0,
    ddof=1
)

if np.any(se <= 0):
    raise ValueError(
        "Zero bootstrap comparison variance."
    )

standardised = (
    bootstrap - observed[None, :]
) / se[None, :]

max_statistics = np.max(
    np.abs(standardised),
    axis=1
)

critical = np.quantile(
    max_statistics,
    0.95
)

simultaneous_records = []

for i, (baseline, candidate) in enumerate(rmse_keys):

    lower = observed[i] - critical * se[i]

    upper = observed[i] + critical * se[i]

    simultaneous_records.append({
        "Baseline": baseline,
        "Candidate": candidate,
        "Observed_gain": observed[i],
        "Bootstrap_SE": se[i],
        "Critical_value": critical,
        "Simultaneous_CI95_lower": lower,
        "Simultaneous_CI95_upper": upper,
        "Interpretation":
            "Favours candidate"
            if lower > 0
            else "Favours baseline"
            if upper < 0
            else "Interval includes zero"
    })

simultaneous = pd.DataFrame(
    simultaneous_records
)

simultaneous.to_csv(
    OUT / "Step34_Simultaneous_RMSE_Intervals.csv",
    index=False
)

print("\nSIMULTANEOUS RMSE INTERVALS")

print("Comparison family:", len(simultaneous))
print("Critical value:", critical)

# ----------------------------------------------------------
# 10. Substantive planned comparisons
# ----------------------------------------------------------

planned = [
    (
        "History_GRU_vs_persistence",
        "Persistence",
        "M1_History"
    ),
    (
        "History_GRU_vs_AR1",
        "AR(1)",
        "M1_History"
    ),
    (
        "History_GRU_vs_AR3",
        "AR(3)",
        "M1_History"
    ),
    (
        "History_GRU_vs_Ridge",
        "Ridge_Residual_F1_History",
        "M1_History"
    ),
    (
        "Full_GRU_vs_persistence",
        "Persistence",
        "M4_All_Aux"
    ),
    (
        "Additional_controls",
        "M1_History",
        "M2_History_Controls"
    ),
    (
        "Digital_features",
        "M2_History_Controls",
        "M3_All_NoAux"
    ),
    (
        "Auxiliary_with_digital",
        "M3_All_NoAux",
        "M4_All_Aux"
    ),
    (
        "Auxiliary_without_digital",
        "M2_History_Controls",
        "M5_History_Controls_Aux"
    ),
    (
        "Full_model_vs_history",
        "M1_History",
        "M4_All_Aux"
    )
]

for family in ["Ridge", "RandomForest"]:

    for objective in ["Direct", "Residual"]:

        prefix = f"{family}_{objective}_"

        planned.append((
            f"{family}_{objective}_Digital",
            prefix + "F2_History_Controls",
            prefix + "F3_All"
        ))

planned_records = []
planned_targets = []

for label, baseline, candidate in planned:

    i = models.index(baseline)
    j = models.index(candidate)

    for k, metric in enumerate(metrics):

        d = get_difference(
            overall[:, i, k],
            overall[:, j, k],
            k
        )

        lower, upper = interval(d[1:])

        entry = {
            "Comparison": label,
            "Baseline": baseline,
            "Candidate": candidate,
            "Metric": metric,
            "Baseline_value": overall[0, i, k],
            "Candidate_value": overall[0, j, k],
            "Observed_gain": d[0],
            "Bootstrap_SE": d[1:].std(ddof=1),
            "CI95_lower": lower,
            "CI95_upper": upper,
            "Bootstrap_fraction_positive":
                np.mean(d[1:] > 0),
            "Interpretation":
                "Favours candidate"
                if lower > 0
                else "Favours baseline"
                if upper < 0
                else "Interval includes zero"
        }

        if k == 0:

            sd = d[1:].std(ddof=1)

            entry["Simultaneous_lower"] = (
                d[0] - critical * sd
            )

            entry["Simultaneous_upper"] = (
                d[0] + critical * sd
            )

        planned_records.append(entry)

        for h, target in enumerate(targets):

            td = get_difference(
                P[:, i, h, k],
                P[:, j, h, k],
                k
            )

            lo, hi = interval(td[1:])

            planned_targets.append({
                "Comparison": label,
                "Target": target,
                "Metric": metric,
                "Observed_gain": td[0],
                "CI95_lower": lo,
                "CI95_upper": hi
            })

planned_results = pd.DataFrame(
    planned_records
)

planned_target_results = pd.DataFrame(
    planned_targets
)

planned_results.to_csv(
    OUT / "Step34_Substantive_Comparisons.csv",
    index=False
)

planned_target_results.to_csv(
    OUT / "Step34_Substantive_Target_Comparisons.csv",
    index=False
)

for metric in metrics:

    print("\n" + "=" * 115)
    print("SUBSTANTIVE COMPARISONS:", metric)
    print("=" * 115)

    selected = planned_results[
        planned_results["Metric"] == metric
    ]

    print(
        selected[
            [
                "Comparison",
                "Observed_gain",
                "CI95_lower",
                "CI95_upper",
                "Interpretation"
            ]
        ].round(7).to_string(index=False)
    )

print("\n" + "=" * 110)
print("MULTIPLICITY-ADJUSTED RMSE COMPARISONS")
print("=" * 110)

print(
    planned_results[
        planned_results["Metric"] == "RMSE"
    ][
        [
            "Comparison",
            "Observed_gain",
            "Simultaneous_lower",
            "Simultaneous_upper"
        ]
    ].round(7).to_string(index=False)
)

# ----------------------------------------------------------
# 11. Bootstrap ranking stability
# ----------------------------------------------------------

rank_records = []

for metric_index, metric in enumerate(metrics):

    values = overall[1:, :, metric_index]

    if metric == "R2":
        values = -values

    order = np.argsort(
        values,
        axis=1
    )

    ranks = np.argsort(
        order,
        axis=1
    ) + 1

    for i, model in enumerate(models):

        rank_records.append({
            "Model": model,
            "Metric": metric,
            "Mean_rank": ranks[:, i].mean(),
            "Median_rank": np.median(ranks[:, i]),
            "Rank_P025": np.quantile(
                ranks[:, i], 0.025
            ),
            "Rank_P975": np.quantile(
                ranks[:, i], 0.975
            ),
            "Best_rank_frequency_pct":
                100 * np.mean(ranks[:, i] == 1),
            "Top3_frequency_pct":
                100 * np.mean(ranks[:, i] <= 3),
            "Top5_frequency_pct":
                100 * np.mean(ranks[:, i] <= 5)
        })

rank_stability = pd.DataFrame(
    rank_records
)

rank_stability.to_csv(
    OUT / "Step34_Bootstrap_Rank_Stability.csv",
    index=False
)

print("\n" + "=" * 105)
print("BOOTSTRAP RMSE RANKING STABILITY")
print("=" * 105)

print(
    rank_stability[
        rank_stability["Metric"] == "RMSE"
    ].sort_values(
        "Mean_rank"
    ).round(5).to_string(index=False)
)

# ----------------------------------------------------------
# 12. Final validation and manifest
# ----------------------------------------------------------

if len(pairs) != 630:
    raise ValueError("Pairwise comparison mismatch.")

if len(target_pairs) != 1890:
    raise ValueError("Target comparison mismatch.")

if len(simultaneous) != 210:
    raise ValueError("Simultaneous comparison mismatch.")

if len(planned_results) != 42:
    raise ValueError("Substantive comparison mismatch.")

settings = {
    "Replications": B,
    "Seed": SEED,
    "Countries": G,
    "Models": len(models),
    "Targets": len(targets),
    "Evaluation_period": [2022, 2023, 2024],
    "Resampling_unit": "Country",
    "Matched_resampling": True,
    "Neural_aggregation":
        "Average seed-specific metrics",
    "Individual_intervals":
        "Percentile bootstrap 95%",
    "Simultaneous_RMSE_intervals":
        "Maximum absolute standardised bootstrap deviation",
    "Critical_value": float(critical),
    "Prediction_SHA256": prediction_hash,
    "Retraining": False
}

(
    OUT / "Step34_Bootstrap_Manifest.json"
).write_text(
    json.dumps(settings, indent=2),
    encoding="utf-8"
)

print("\n" + "=" * 100)
print("FINAL STEP 34 SUMMARY")
print("=" * 100)

print("Bootstrap replications:", B)
print("Countries resampled:", G)
print("Models evaluated:", len(models))
print("Point estimates reproduced:", len(checks))
print("Individual model intervals:", len(model_ci))
print("Target-specific intervals:", len(target_ci))
print("Overall pairwise comparisons:", len(pairs))
print("Target-specific comparisons:", len(target_pairs))
print("Simultaneous RMSE comparisons:", len(simultaneous))
print("Substantive metric comparisons:", len(planned_results))

print(
    "Simultaneous RMSE intervals excluding zero:",
    int(
        (
            (simultaneous["Simultaneous_CI95_lower"] > 0)
            |
            (simultaneous["Simultaneous_CI95_upper"] < 0)
        ).sum()
    )
)

print(
    "Runtime seconds:",
    round(time.perf_counter() - start, 2)
)

print("\nPositive gain favours the candidate.")
print("Negative gain favours the baseline.")

print(
    "Intervals quantify country-sampling variability "
    "conditional on fitted models and evaluation years."
)

print("Model retraining: 0")
print("Prediction integrity: PASS")
print("Results saved:", OUT)

print("=" * 100)
print("STEP 34 COMPLETED")
print("=" * 100)
