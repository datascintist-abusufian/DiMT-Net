from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm

from scipy.stats import t, skew, kurtosis

from statsmodels.stats.sandwich_covariance import (
    cov_cluster,
    cov_cluster_2groups
)

REV = Path(
    r"E:\Haque-Dissertation\DiMT-Net_Journal_Revision"
)

SOURCE = (
    REV / "13_Source_Code" /
    "Step31B_Multicollinearity.py"
)

OUT = (
    REV / "03_Econometric_Analysis" /
    "Step31D_Residual_Diagnostics"
)

OUT.mkdir(parents=True, exist_ok=True)

print("=" * 90)
print("STEP 31D: PANEL RESIDUAL DIAGNOSTICS")
print("=" * 90)

# ----------------------------------------------------------
# 1. Recover the verified estimation sample
# ----------------------------------------------------------

source = SOURCE.read_text(encoding="utf-8-sig")

marker = "orthogonal_bases = {}"

if source.count(marker) != 1:
    raise RuntimeError("Setup extraction failed.")

setup = source.split(marker, 1)[0]

environment = {
    "__name__": "__main__",
    "__file__": str(SOURCE)
}

exec(
    compile(setup, str(SOURCE), "exec"),
    environment
)

data = environment["data"].copy()

controls = environment["controls"]
outcomes = environment["outcomes"]
exposure = environment["exposure"]

nuisance = environment["designs"][
    "Two_Way_FE_Trends"
]

predictors = [exposure] + controls

X = np.column_stack([
    data[predictors].to_numpy(dtype=float),
    nuisance
])

N, K = X.shape

rank = np.linalg.matrix_rank(X)

if (N, K, rank) != (3955, 372, 372):
    raise ValueError("Primary design matrix mismatch.")

country_codes = pd.factorize(data["iso3"])[0]
year_codes = pd.factorize(data["year"])[0]

n_countries = data["iso3"].nunique()
n_years = data["year"].nunique()

df_two = min(n_countries, n_years) - 1

print("\nESTIMATION SAMPLE")
print("Observations:", N)
print("Countries:", n_countries)
print("Years:", n_years)
print("Design columns:", K)
print("Matrix rank:", rank)
print("Rank deficiency:", K - rank)

references = {
    "polar_political": (0.295754, 0.086270),
    "polar_society": (0.407460, 0.090713),
    "party_hate_speech": (0.281113, 0.078547)
}

inference_records = []
serial_records = []
distribution_records = []
variance_records = []
country_results = []
year_results = []
residual_results = []
influence_results = []

# Hat matrix diagonal without constructing the full hat matrix.

Q, _ = np.linalg.qr(X, mode="reduced")

leverage = np.sum(Q ** 2, axis=1)

if not np.isclose(leverage.sum(), K, atol=1e-6):
    raise ValueError("Leverage verification failed.")

print("Leverage trace verification: PASS")

# ----------------------------------------------------------
# 2. Estimate primary models
# ----------------------------------------------------------

for outcome in outcomes:

    print("\n" + "=" * 85)
    print("OUTCOME:", outcome)
    print("=" * 85)

    y = data[outcome].to_numpy(dtype=float)

    model = sm.OLS(
        y,
        X,
        hasconst=True
    ).fit()

    beta = float(model.params[0])

    residual = np.asarray(model.resid)
    fitted = np.asarray(model.fittedvalues)

    conventional = float(model.bse[0])

    hc1 = float(
        model.get_robustcov_results(
            cov_type="HC1"
        ).bse[0]
    )

    country_cov = cov_cluster(
        model,
        country_codes,
        use_correction=True
    )

    year_cov = cov_cluster(
        model,
        year_codes,
        use_correction=True
    )

    two_cov, _, _ = cov_cluster_2groups(
        model,
        country_codes,
        year_codes,
        use_correction=True
    )

    variances = [
        country_cov[0, 0],
        year_cov[0, 0],
        two_cov[0, 0]
    ]

    if not all(
        np.isfinite(v) and v > 0
        for v in variances
    ):
        raise ValueError("Invalid clustered variance.")

    country_se = np.sqrt(country_cov[0, 0])
    year_se = np.sqrt(year_cov[0, 0])
    two_se = np.sqrt(two_cov[0, 0])

    ref_beta, ref_se = references[outcome]

    if (
        abs(beta - ref_beta) > 1e-6
        or abs(two_se - ref_se) > 1e-6
    ):
        raise ValueError(
            f"Regression reproduction failed: {outcome}"
        )

    print("Primary regression reproduction: PASS")

    methods = [
        ("Conventional", conventional, N - K),
        ("HC1", hc1, N - K),
        ("Country_clustered", country_se, n_countries - 1),
        ("Year_clustered", year_se, n_years - 1),
        ("Two_way_clustered", two_se, df_two)
    ]

    for method, se, df in methods:

        statistic = beta / se

        critical = t.ppf(0.975, df)

        p = 2 * t.sf(
            abs(statistic),
            df
        )

        inference_records.append({
            "Outcome": outcome,
            "Method": method,
            "Coefficient": beta,
            "SE": se,
            "Statistic": statistic,
            "df": df,
            "CI95_lower": beta - critical * se,
            "CI95_upper": beta + critical * se,
            "p_value": p,
            "SE_ratio_vs_conventional":
                se / conventional
        })

    # ------------------------------------------------------
    # 3. Residual distribution and observation influence
    # ------------------------------------------------------

    mse = float(model.mse_resid)

    valid = (
        (1 - leverage) > 1e-10
    )

    studentised = np.full(N, np.nan)
    cooks = np.full(N, np.nan)

    studentised[valid] = (
        residual[valid] /
        np.sqrt(mse * (1 - leverage[valid]))
    )

    cooks[valid] = (
        (residual[valid] ** 2 / (K * mse)) *
        leverage[valid] /
        (1 - leverage[valid]) ** 2
    )

    frame = data[["iso3", "year"]].copy()

    if "country" in data.columns:
        frame["country"] = data["country"]

    frame["Outcome"] = outcome
    frame["Actual"] = y
    frame["Fitted"] = fitted
    frame["Residual"] = residual
    frame["Squared_residual"] = residual ** 2
    frame["Leverage"] = leverage
    frame["Studentised_residual"] = studentised
    frame["Cooks_distance"] = cooks

    residual_results.append(frame.copy())

    distribution_records.append({
        "Outcome": outcome,
        "N": N,
        "Residual_mean": residual.mean(),
        "Residual_SD": residual.std(ddof=1),
        "Residual_RMSE": np.sqrt(np.mean(residual ** 2)),
        "Residual_skewness": skew(residual, bias=False),
        "Residual_excess_kurtosis":
            kurtosis(residual, bias=False),
        "Maximum_abs_studentised":
            np.nanmax(np.abs(studentised)),
        "Abs_studentised_above_3":
            int(np.sum(np.abs(studentised) > 3)),
        "Maximum_leverage": leverage.max(),
        "Mean_leverage": leverage.mean(),
        "Maximum_Cooks_distance": np.nanmax(cooks),
        "Cooks_above_4_N":
            int(np.sum(cooks > 4 / N)),
        "Undefined_influence":
            int(np.sum(~valid))
    })

    top = frame.nlargest(
        15,
        "Cooks_distance"
    ).copy()

    influence_results.append(top)

    # ------------------------------------------------------
    # 4. Within-country residual serial dependence
    # ------------------------------------------------------

    frame = frame.sort_values(
        ["iso3", "year"]
    ).reset_index(drop=True)

    for lag in [1, 2, 3]:

        previous = frame[
            ["iso3", "year", "Residual"]
        ].copy()

        previous["year"] += lag

        previous = previous.rename(
            columns={
                "Residual": "Lagged_residual"
            }
        )

        matched = frame.merge(
            previous,
            on=["iso3", "year"],
            how="inner",
            validate="one_to_one"
        )

        correlation = matched[
            "Residual"
        ].corr(
            matched["Lagged_residual"]
        )

        lag_X = sm.add_constant(
            matched[["Lagged_residual"]],
            has_constant="add"
        )

        lag_model = sm.OLS(
            matched["Residual"],
            lag_X
        ).fit()

        lag_country = pd.factorize(
            matched["iso3"]
        )[0]

        lag_year = pd.factorize(
            matched["year"]
        )[0]

        lag_cov, _, _ = cov_cluster_2groups(
            lag_model,
            lag_country,
            lag_year,
            use_correction=True
        )

        lag_beta = float(
            lag_model.params.iloc[1]
        )

        lag_variance = lag_cov[1, 1]

        lag_se = (
            np.sqrt(lag_variance)
            if lag_variance > 0
            else np.nan
        )

        lag_df = min(
            matched["iso3"].nunique(),
            matched["year"].nunique()
        ) - 1

        lag_critical = t.ppf(0.975, lag_df)

        serial_records.append({
            "Outcome": outcome,
            "Lag": lag,
            "Matched_pairs": len(matched),
            "Countries": matched["iso3"].nunique(),
            "Residual_correlation": correlation,
            "Residual_regression_beta": lag_beta,
            "Descriptive_clustered_SE": lag_se,
            "Descriptive_CI_lower":
                lag_beta - lag_critical * lag_se,
            "Descriptive_CI_upper":
                lag_beta + lag_critical * lag_se
        })

    # ------------------------------------------------------
    # 5. Residual variance heterogeneity
    # ------------------------------------------------------

    country_stats = frame.groupby(
        "iso3",
        as_index=False
    ).agg(
        N=("Residual", "size"),
        Residual_variance=("Residual", "var"),
        Residual_SD=("Residual", "std"),
        Mean_squared_residual=(
            "Squared_residual", "mean"
        ),
        Maximum_Cooks_distance=(
            "Cooks_distance", "max"
        )
    )

    country_stats["Outcome"] = outcome

    country_results.append(country_stats)

    year_stats = frame.groupby(
        "year",
        as_index=False
    ).agg(
        N=("Residual", "size"),
        Residual_variance=("Residual", "var"),
        Residual_SD=("Residual", "std"),
        Mean_squared_residual=(
            "Squared_residual", "mean"
        )
    )

    year_stats["Outcome"] = outcome

    year_results.append(year_stats)

    # Restrict country variance summaries to countries
    # with sufficient observed years.

    eligible = country_stats[
        country_stats["N"] >= 10
    ].copy()

    for grouping, group in [
        ("Country", eligible),
        ("Year", year_stats)
    ]:

        values = group[
            "Residual_variance"
        ].dropna()

        q10 = values.quantile(0.10)
        q25 = values.quantile(0.25)
        q50 = values.quantile(0.50)
        q75 = values.quantile(0.75)
        q90 = values.quantile(0.90)

        variance_records.append({
            "Outcome": outcome,
            "Grouping": grouping,
            "Groups": len(values),
            "Variance_P10": q10,
            "Variance_P25": q25,
            "Variance_median": q50,
            "Variance_P75": q75,
            "Variance_P90": q90,
            "Variance_P90_P10_ratio":
                q90 / q10 if q10 > 0 else np.nan,
            "Variance_P75_P25_ratio":
                q75 / q25 if q25 > 0 else np.nan
        })

    print("Residual diagnostics completed.")

# ----------------------------------------------------------
# 6. Save complete outputs
# ----------------------------------------------------------

inference = pd.DataFrame(inference_records)
serial = pd.DataFrame(serial_records)
distribution = pd.DataFrame(distribution_records)
variance = pd.DataFrame(variance_records)

country_table = pd.concat(
    country_results,
    ignore_index=True
)

year_table = pd.concat(
    year_results,
    ignore_index=True
)

residual_table = pd.concat(
    residual_results,
    ignore_index=True
)

influence = pd.concat(
    influence_results,
    ignore_index=True
)

tables = {
    "Step31D_Inference_Comparison.csv": inference,
    "Step31D_Residual_Serial_Dependence.csv": serial,
    "Step31D_Residual_Distribution.csv": distribution,
    "Step31D_Variance_Heterogeneity.csv": variance,
    "Step31D_Country_Residual_Variance.csv": country_table,
    "Step31D_Year_Residual_Variance.csv": year_table,
    "Step31D_All_Residuals.csv": residual_table,
    "Step31D_Top_Influential_Observations.csv": influence
}

for filename, table in tables.items():

    table.to_csv(
        OUT / filename,
        index=False
    )

# ----------------------------------------------------------
# 7. Console results
# ----------------------------------------------------------

print("\n" + "=" * 105)
print("STANDARD ERROR AND INFERENCE COMPARISON")
print("=" * 105)

print(
    inference[
        [
            "Outcome",
            "Method",
            "Coefficient",
            "SE",
            "CI95_lower",
            "CI95_upper",
            "p_value",
            "SE_ratio_vs_conventional"
        ]
    ].round(6).to_string(index=False)
)

print("\n" + "=" * 105)
print("WITHIN-COUNTRY RESIDUAL SERIAL DEPENDENCE")
print("=" * 105)

print(
    serial.round(6).to_string(index=False)
)

print("\n" + "=" * 105)
print("RESIDUAL VARIANCE HETEROGENEITY")
print("=" * 105)

print(
    variance.round(6).to_string(index=False)
)

print("\n" + "=" * 105)
print("RESIDUAL DISTRIBUTION")
print("=" * 105)

print(
    distribution.round(6).to_string(index=False)
)

print("\n" + "=" * 105)
print("TOP FIVE INFLUENTIAL OBSERVATIONS PER OUTCOME")
print("=" * 105)

top_five = influence.groupby(
    "Outcome",
    group_keys=False
).head(5)

print(
    top_five[
        [
            "Outcome",
            "iso3",
            "year",
            "Residual",
            "Studentised_residual",
            "Leverage",
            "Cooks_distance"
        ]
    ].round(6).to_string(index=False)
)

print("\nFINAL SUMMARY")

print("Primary models reproduced: 3 / 3")
print("Inference comparisons:", len(inference))
print("Serial dependence diagnostics:", len(serial))
print("Residual observations:", len(residual_table))
print("Output tables:", len(tables))

print(
    "Maximum absolute residual mean:",
    distribution["Residual_mean"].abs().max()
)

print(
    "Two-way significant coefficients:",
    int(
        (
            inference[
                inference["Method"] == "Two_way_clustered"
            ]["p_value"] < 0.05
        ).sum()
    ),
    "/ 3"
)

print(
    "Serial dependence and variance summaries are descriptive."
)

print(
    "No observations or countries were removed."
)

print("Results saved:", OUT)

print("=" * 90)
print("STEP 31D COMPLETED")
print("=" * 90)
