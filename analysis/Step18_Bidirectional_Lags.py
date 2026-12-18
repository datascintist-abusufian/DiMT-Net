import numpy as np
import pandas as pd
import statsmodels.api as sm

from pathlib import Path
from scipy.stats import t
from statsmodels.stats.sandwich_covariance import cov_cluster_2groups
from statsmodels.stats.multitest import multipletests

BASE = Path(r"E:\Haque-Dissertation")
REV = BASE / "DiMT-Net_Journal_Revision"
OUT = REV / "04_Endogeneity_Robustness"

df = pd.read_csv(
    BASE / "analysis_outputs" /
    "panel_analysis_sample_2000_2024.csv",
    low_memory=False
)

indices = pd.read_csv(
    REV / "02_Index_Validation" /
    "Step16_Alternative_Indices.csv"
)

df = df.merge(
    indices[["iso3", "year", "A2_Corrected"]],
    on=["iso3", "year"],
    how="left",
    validate="one_to_one"
)

if len(df) != 4457:
    raise ValueError("Unexpected analytical sample.")

if df["A2_Corrected"].isna().any():
    raise ValueError("Missing corrected index.")

df["ln_gdp_pc"] = np.log(df["gdp_pc_const"])
df["ln_population"] = np.log(df["population"])
df["asinh_inflation"] = np.arcsinh(df["inflation"])

platform = "A2_Corrected"

outcomes = [
    "polar_political",
    "polar_society",
    "party_hate_speech"
]

controls = [
    "internet_users_pct",
    "ln_gdp_pc",
    "gdp_growth",
    "ln_population",
    "urban_pct",
    "asinh_inflation",
    "v2x_polyarchy",
    "v2x_corr"
]

variables = [platform] + outcomes + controls

df = df[
    ["iso3", "year"] + variables
].copy()

df = df.replace([np.inf, -np.inf], np.nan)

df = df.sort_values(
    ["iso3", "year"]
).reset_index(drop=True)

if df.duplicated(["iso3", "year"]).any():
    raise ValueError("Duplicate country-year keys.")

print("=" * 80)
print("STEP 18: BIDIRECTIONAL TEMPORAL ASSOCIATIONS")
print("=" * 80)

print("Original observations:", len(df))
print("Countries:", df["iso3"].nunique())
print("Period:", df["year"].min(), "-", df["year"].max())

results = []
sample_records = []
diagnostics = []

for lag in [1, 2]:

    print("\n" + "=" * 70)
    print("LAG:", lag, "YEAR(S)")
    print("=" * 70)

    # Calendar-year matching prevents incorrect lags
    # where country-year observations are missing.

    previous = df.copy()

    previous["source_year"] = previous["year"]
    previous["year"] = previous["year"] + lag

    previous = previous.rename(
        columns={
            v: f"L{lag}_{v}"
            for v in variables
        }
    )

    matched = df.merge(
        previous,
        on=["iso3", "year"],
        how="inner",
        validate="one_to_one"
    )

    if not (
        matched["year"] - matched["source_year"] == lag
    ).all():
        raise ValueError("Calendar-year lag mismatch.")

    lag_controls = [
        f"L{lag}_{v}" for v in controls
    ]

    required = (
        [platform] + outcomes +
        [f"L{lag}_{platform}"] +
        [f"L{lag}_{v}" for v in outcomes] +
        lag_controls
    )

    data = (
        matched.dropna(subset=required)
        .sort_values(["iso3", "year"])
        .reset_index(drop=True)
    )

    print("Matched observations:", len(data))
    print("Countries:", data["iso3"].nunique())
    print("Years:", data["year"].nunique())
    print("Period:", data["year"].min(), "-", data["year"].max())

    sample_out = data[
        ["iso3", "year", "source_year"]
    ].copy()

    sample_out["Lag"] = lag
    sample_records.append(sample_out)

    data["year_centered"] = (
        data["year"] - data["year"].min()
    )

    country = pd.get_dummies(
        data["iso3"],
        prefix="country",
        drop_first=True,
        dtype=float
    )

    year = pd.get_dummies(
        data["year"],
        prefix="year",
        drop_first=True,
        dtype=float
    )

    trends = country.mul(
        data["year_centered"], axis=0
    )

    trends.columns = [
        "trend_" + c for c in country.columns
    ]

    g1 = pd.Categorical(data["iso3"]).codes.astype(int)
    g2 = pd.Categorical(data["year"]).codes.astype(int)

    df_t = min(
        len(np.unique(g1)),
        len(np.unique(g2))
    ) - 1

    critical = t.ppf(0.975, df_t)

    for outcome in outcomes:

        specifications = [
            (
                "Forward",
                f"L{lag}_{platform}",
                outcome
            ),
            (
                "Reverse",
                f"L{lag}_{outcome}",
                platform
            )
        ]

        for direction, predictor, target in specifications:

            print(
                "Running:",
                direction,
                "|",
                predictor,
                "->",
                target
            )

            X = pd.concat(
                [
                    data[
                        [predictor] + lag_controls
                    ].astype(float),
                    country,
                    year,
                    trends
                ],
                axis=1
            )

            X = sm.add_constant(
                X, has_constant="add"
            )

            model = sm.OLS(
                data[target], X
            ).fit()

            deficiency = X.shape[1] - model.model.rank

            if deficiency != 0:
                raise ValueError(
                    f"Rank deficiency: "
                    f"{direction}, {outcome}, lag {lag}. "
                    "Inspect country coverage before continuing."
                )

            cov, _, _ = cov_cluster_2groups(
                model, g1, g2,
                use_correction=True
            )

            pos = X.columns.get_loc(predictor)
            variance = cov[pos, pos]

            if not np.isfinite(variance) or variance <= 0:
                raise ValueError(
                    f"Invalid variance: "
                    f"{direction}, {outcome}, lag {lag}"
                )

            beta = model.params[predictor]
            se = np.sqrt(variance)
            statistic = beta / se
            p = 2 * t.sf(abs(statistic), df_t)

            scale = (
                data[predictor].std(ddof=1)
                / data[target].std(ddof=1)
            )

            results.append({
                "Political_outcome": outcome,
                "Direction": direction,
                "Lag_years": lag,
                "Predictor": predictor,
                "Target": target,
                "N": len(data),
                "Countries": data["iso3"].nunique(),
                "Years": data["year"].nunique(),
                "Start_year": data["year"].min(),
                "End_year": data["year"].max(),
                "Coefficient": beta,
                "TwoWay_SE": se,
                "CI95_lower": beta - critical * se,
                "CI95_upper": beta + critical * se,
                "Standardised_beta": beta * scale,
                "Standardised_CI_lower":
                    (beta - critical * se) * scale,
                "Standardised_CI_upper":
                    (beta + critical * se) * scale,
                "t_statistic": statistic,
                "df": df_t,
                "p_value": p,
                "R_squared": model.rsquared,
                "Adjusted_R_squared": model.rsquared_adj,
                "Rank_deficiency": deficiency
            })

            diagnostics.append({
                "Direction": direction,
                "Outcome": outcome,
                "Lag": lag,
                "N": len(data),
                "Matrix_columns": X.shape[1],
                "Matrix_rank": model.model.rank,
                "Rank_deficiency": deficiency,
                "Inference_df": df_t
            })

results = pd.DataFrame(results)

for method, name in [
    ("holm", "Holm"),
    ("fdr_bh", "BH"),
    ("bonferroni", "Bonferroni")
]:

    results[f"{name}_p_12"] = multipletests(
        results["p_value"],
        method=method
    )[1]

results.to_csv(
    OUT / "Step18_Bidirectional_Regression_Results.csv",
    index=False
)

pd.DataFrame(diagnostics).to_csv(
    OUT / "Step18_Model_Diagnostics.csv",
    index=False
)

pd.concat(sample_records, ignore_index=True).to_csv(
    OUT / "Step18_Estimation_Samples.csv",
    index=False
)

print("\n" + "=" * 80)
print("FORWARD TEMPORAL ASSOCIATIONS")
print("=" * 80)

columns = [
    "Political_outcome",
    "Lag_years",
    "N",
    "Coefficient",
    "TwoWay_SE",
    "CI95_lower",
    "CI95_upper",
    "p_value",
    "Holm_p_12"
]

print(
    results[
        results["Direction"] == "Forward"
    ][columns].round(7).to_string(index=False)
)

print("\n" + "=" * 80)
print("REVERSE TEMPORAL ASSOCIATIONS")
print("=" * 80)

print(
    results[
        results["Direction"] == "Reverse"
    ][columns].round(7).to_string(index=False)
)

print("\nSTANDARDISED COEFFICIENTS\n")

print(results[[
    "Political_outcome",
    "Direction",
    "Lag_years",
    "Standardised_beta",
    "Standardised_CI_lower",
    "Standardised_CI_upper",
    "Holm_p_12"
]].round(6).to_string(index=False))

print("\nSUMMARY")

print("Models completed:", len(results))

for direction in ["Forward", "Reverse"]:

    temp = results[
        results["Direction"] == direction
    ]

    print(
        direction,
        "| Positive:",
        (temp["Coefficient"] > 0).sum(),
        "/ 6",
        "| Nominally significant:",
        (temp["p_value"] < 0.05).sum(),
        "/ 6",
        "| Holm significant:",
        (temp["Holm_p_12"] < 0.05).sum(),
        "/ 6"
    )

print(
    "Maximum rank deficiency:",
    results["Rank_deficiency"].max()
)

print("\nResults saved:", OUT)
print("=" * 80)
print("STEP 18 COMPLETED")
print("=" * 80)
