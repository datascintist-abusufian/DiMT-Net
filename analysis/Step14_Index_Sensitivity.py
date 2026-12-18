import numpy as np
import pandas as pd
import statsmodels.api as sm

from pathlib import Path
from scipy.stats import t
from statsmodels.stats.sandwich_covariance import cov_cluster_2groups

BASE = Path(r"E:\Haque-Dissertation")
REV = BASE / "DiMT-Net_Journal_Revision"
OUT = REV / "02_Index_Validation"

df = pd.read_csv(
    BASE / "analysis_outputs" /
    "panel_analysis_sample_2000_2024.csv",
    low_memory=False
)

sample = pd.read_csv(
    REV / "03_Econometric_Analysis" /
    "Step09_Primary_Estimation_Sample.csv"
)

reference = pd.read_csv(
    REV / "03_Econometric_Analysis" /
    "Step09_Primary_Reproduction_Check.csv"
).set_index("Outcome")

components = [
    "online_media_use",
    "sm_campaign_use",
    "sm_mobilisation_public"
]

political = [
    "sm_campaign_use",
    "sm_mobilisation_public"
]

if len(df) != 4457 or not df["year"].between(2000, 2024).all():
    raise ValueError("Unexpected analytical period or sample.")

if df[components].isna().any().any():
    raise ValueError("Missing index components.")

strict_ref = sample.merge(
    df,
    on=["iso3", "year"],
    how="left",
    validate="one_to_one"
)

def construct_index(data, reference_data, variables):

    means = reference_data[variables].mean()
    stds = reference_data[variables].std(ddof=1)

    if (stds <= 0).any():
        raise ValueError("Invalid standard deviation.")

    z = (data[variables] - means) / stds

    return z.mean(axis=1, skipna=False)

df["A1_Original"] = df["platform_intensity_idx"]

df["A2_Corrected"] = construct_index(
    df, df, components
)

df["A3_Strict"] = construct_index(
    df, strict_ref, components
)

df["A4_Political"] = construct_index(
    df, df, political
)

indices = [
    "A1_Original",
    "A2_Corrected",
    "A3_Strict",
    "A4_Political"
]

df[
    ["iso3", "year"] + components + indices
].to_csv(
    OUT / "Step14_Reconstructed_Platform_Indices.csv",
    index=False
)

data = sample.merge(
    df,
    on=["iso3", "year"],
    how="left",
    validate="one_to_one",
    indicator=True
)

if not data["_merge"].eq("both").all():
    raise ValueError("Sample matching failed.")

data = data.drop(columns="_merge")

data["ln_gdp_pc"] = np.log(data["gdp_pc_const"])
data["ln_population"] = np.log(data["population"])
data["asinh_inflation"] = np.arcsinh(data["inflation"])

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

if (len(data), data["iso3"].nunique(),
    data["year"].nunique()) != (3955, 170, 25):
    raise ValueError("Primary sample mismatch.")

if not np.isfinite(
    data[indices + controls + outcomes].to_numpy()
).all():
    raise ValueError("Missing or non-finite values.")

print("=" * 80)
print("STEP 14: INDEX STANDARDISATION AND SENSITIVITY")
print("=" * 80)

print("Observations:", len(data))
print("Countries:", data["iso3"].nunique())
print("Years:", data["year"].nunique())

print("\nINDEX DESCRIPTIVE STATISTICS")

descriptive = data[indices].describe().T

print(descriptive.round(6).to_string())

descriptive.to_csv(
    OUT / "Step14_Index_Descriptive_Statistics.csv"
)

print("\nINDEX CORRELATION MATRIX")

corr = data[indices].corr()

print(corr.round(7).to_string())

corr.to_csv(
    OUT / "Step14_Index_Correlation_Matrix.csv"
)

data["year_centered"] = data["year"] - data["year"].min()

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

trends = country.mul(data["year_centered"], axis=0)
trends.columns = ["trend_" + c for c in country.columns]

g1 = pd.Categorical(data["iso3"]).codes.astype(int)
g2 = pd.Categorical(data["year"]).codes.astype(int)

df_t = min(len(np.unique(g1)), len(np.unique(g2))) - 1
critical = t.ppf(0.975, df_t)

results = []

for index in indices:

    print("\nRunning:", index)

    X = pd.concat(
        [
            data[[index] + controls].astype(float),
            country,
            year,
            trends
        ],
        axis=1
    )

    X = sm.add_constant(X, has_constant="add")

    rank = np.linalg.matrix_rank(X.to_numpy())
    deficiency = X.shape[1] - rank

    if deficiency != 0:
        raise ValueError(f"Rank deficiency: {index}")

    pos = X.columns.get_loc(index)

    for outcome in outcomes:

        model = sm.OLS(data[outcome], X).fit()

        cov, _, _ = cov_cluster_2groups(
            model, g1, g2, use_correction=True
        )

        beta = model.params[index]
        variance = cov[pos, pos]

        if not np.isfinite(variance) or variance <= 0:
            raise ValueError("Invalid clustered variance.")

        se = np.sqrt(variance)
        statistic = beta / se
        p = 2 * t.sf(abs(statistic), df_t)

        exposure_sd = data[index].std(ddof=1)
        outcome_sd = data[outcome].std(ddof=1)

        if index == "A1_Original":

            if not np.isclose(
                beta,
                reference.loc[outcome, "Coefficient"],
                atol=1e-8,
                rtol=0
            ):
                raise ValueError("Original beta mismatch.")

            if not np.isclose(
                se,
                reference.loc[outcome, "TwoWay_SE"],
                atol=1e-8,
                rtol=0
            ):
                raise ValueError("Original SE mismatch.")

        results.append({
            "Index": index,
            "Outcome": outcome,
            "N": len(data),
            "Countries": data["iso3"].nunique(),
            "Years": data["year"].nunique(),
            "Coefficient": beta,
            "TwoWay_SE": se,
            "CI95_lower": beta - critical * se,
            "CI95_upper": beta + critical * se,
            "p_value": p,
            "Exposure_SD": exposure_sd,
            "Effect_per_SD": beta * exposure_sd,
            "Standardised_beta":
                beta * exposure_sd / outcome_sd,
            "R_squared": model.rsquared,
            "Adjusted_R_squared": model.rsquared_adj,
            "Rank_deficiency": deficiency
        })

results = pd.DataFrame(results)

original = results[
    results["Index"] == "A1_Original"
].set_index("Outcome")

results["Original_beta"] = results["Outcome"].map(
    original["Coefficient"]
)

results["Original_standardised_beta"] = results["Outcome"].map(
    original["Standardised_beta"]
)

results["Beta_change_pct"] = (
    100 * (
        results["Coefficient"] - results["Original_beta"]
    ) / results["Original_beta"]
)

results["Standardised_beta_change_pct"] = (
    100 * (
        results["Standardised_beta"] -
        results["Original_standardised_beta"]
    ) / results["Original_standardised_beta"]
)

results.to_csv(
    OUT / "Step14_Index_Sensitivity_Regression.csv",
    index=False
)

print("\n" + "=" * 80)
print("REGRESSION RESULTS")
print("=" * 80)

print(results[[
    "Index",
    "Outcome",
    "Coefficient",
    "TwoWay_SE",
    "CI95_lower",
    "CI95_upper",
    "p_value"
]].round(7).to_string(index=False))

print("\nSTANDARDISED EFFECT COMPARISON\n")

print(results[[
    "Index",
    "Outcome",
    "Standardised_beta",
    "Beta_change_pct",
    "Standardised_beta_change_pct"
]].round(6).to_string(index=False))

print("\nSUMMARY")

print("Models completed:", len(results))
print("Original regression reproduction: PASS")

print(
    "Positive coefficients:",
    (results["Coefficient"] > 0).sum(),
    "/ 12"
)

print(
    "Nominally significant coefficients:",
    (results["p_value"] < 0.05).sum(),
    "/ 12"
)

print(
    "Maximum rank deficiency:",
    results["Rank_deficiency"].max()
)

print(
    "Maximum absolute corrected beta change (%):",
    round(
        results.loc[
            results["Index"] == "A2_Corrected",
            "Beta_change_pct"
        ].abs().max(),
        6
    )
)

print("\nResults saved:", OUT)
print("=" * 80)
print("STEP 14 COMPLETED")
print("=" * 80)
