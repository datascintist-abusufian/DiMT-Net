import numpy as np
import pandas as pd
import statsmodels.api as sm

from pathlib import Path
from scipy.stats import t
from statsmodels.stats.sandwich_covariance import cov_cluster_2groups

BASE = Path(r"E:\Haque-Dissertation")
REV = BASE / "DiMT-Net_Journal_Revision"
OUT = REV / "03_Econometric_Analysis"

df = pd.read_csv(
    BASE / "analysis_outputs" /
    "panel_analysis_sample_2000_2024.csv",
    low_memory=False
)

# Original transformations
df["ln_gdp_pc"] = np.log(df["gdp_pc_const"])
df["ln_population"] = np.log(df["population"])
df["asinh_inflation"] = np.arcsinh(df["inflation"])

outcomes = [
    "polar_political",
    "polar_society",
    "party_hate_speech"
]

controls = [
    "ln_gdp_pc",
    "gdp_growth",
    "ln_population",
    "urban_pct",
    "asinh_inflation",
    "v2x_polyarchy",
    "v2x_corr"
]

exposure = "platform_intensity_idx"

predictors = [
    exposure,
    "internet_users_pct"
] + controls

required = outcomes + predictors + ["iso3", "year"]

if df.duplicated(["iso3", "year"]).any():
    raise ValueError("Duplicate country-year observations detected.")

data = (
    df[required]
    .dropna()
    .sort_values(["iso3", "year"])
    .reset_index(drop=True)
)

print("=" * 70)
print("STEP 09: PRIMARY REGRESSION REPRODUCTION")
print("=" * 70)

print("Observations:", len(data))
print("Countries:", data["iso3"].nunique())
print("Years:", data["year"].nunique())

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

X = pd.concat(
    [data[predictors].astype(float), country, year, trends],
    axis=1
)

X = sm.add_constant(X, has_constant="add")

if not np.isfinite(X.to_numpy()).all():
    raise ValueError("Non-finite predictor values detected.")

rank = np.linalg.matrix_rank(X.to_numpy())
deficiency = X.shape[1] - rank

print("Design matrix columns:", X.shape[1])
print("Matrix rank:", rank)
print("Rank deficiency:", deficiency)

if deficiency != 0:
    raise ValueError("Design matrix is rank deficient.")

g1 = pd.Categorical(data["iso3"]).codes.astype(int)
g2 = pd.Categorical(data["year"]).codes.astype(int)

df_t = min(len(np.unique(g1)), len(np.unique(g2))) - 1

print("Inference degrees of freedom:", df_t)

original = {
    "polar_political": (0.29714309584605325, 0.08670415917095832),
    "polar_society": (0.40946325394224936, 0.09118607415121402),
    "party_hate_speech": (0.28235922143083475, 0.07894217115488483)
}

results = []

for outcome in outcomes:

    model = sm.OLS(data[outcome], X).fit()

    cov, _, _ = cov_cluster_2groups(
        model, g1, g2, use_correction=True
    )

    for variable in predictors:

        pos = X.columns.get_loc(variable)
        beta = model.params[variable]
        variance = cov[pos, pos]

        se = np.sqrt(variance) if variance > 0 else np.nan
        statistic = beta / se
        p = 2 * t.sf(abs(statistic), df_t)
        critical = t.ppf(0.975, df_t)

        results.append({
            "Outcome": outcome,
            "Variable": variable,
            "N": len(data),
            "Countries": data["iso3"].nunique(),
            "Years": data["year"].nunique(),
            "Coefficient": beta,
            "TwoWay_SE": se,
            "t_statistic": statistic,
            "df": df_t,
            "CI95_lower": beta - critical * se,
            "CI95_upper": beta + critical * se,
            "p_value": p,
            "R_squared": model.rsquared,
            "Adjusted_R_squared": model.rsquared_adj,
            "Rank_deficiency": deficiency
        })

results = pd.DataFrame(results)

primary = results[
    results["Variable"] == exposure
].copy()

primary["Original_beta"] = primary["Outcome"].map(
    lambda x: original[x][0]
)

primary["Original_SE"] = primary["Outcome"].map(
    lambda x: original[x][1]
)

primary["Beta_difference"] = (
    primary["Coefficient"] - primary["Original_beta"]
).abs()

primary["SE_difference"] = (
    primary["TwoWay_SE"] - primary["Original_SE"]
).abs()

primary["Reproduced"] = (
    (primary["Beta_difference"] < 1e-8) &
    (primary["SE_difference"] < 1e-8) &
    (primary["N"] == 3955) &
    (primary["Countries"] == 170) &
    (primary["Years"] == 25)
)

results.to_csv(
    OUT / "Step09_All_Primary_Coefficients.csv",
    index=False
)

primary.to_csv(
    OUT / "Step09_Primary_Reproduction_Check.csv",
    index=False
)

data[["iso3", "year"]].to_csv(
    OUT / "Step09_Primary_Estimation_Sample.csv",
    index=False
)

print("\nPRIMARY REGRESSION RESULTS\n")

print(primary[[
    "Outcome", "Coefficient", "TwoWay_SE",
    "CI95_lower", "CI95_upper", "p_value",
    "R_squared"
]].round(7).to_string(index=False))

print("\nREPRODUCIBILITY CHECK\n")

print(primary[[
    "Outcome", "Beta_difference",
    "SE_difference", "Reproduced"
]].to_string(index=False))

print("\nINTERNET PENETRATION RESULTS\n")

print(results[
    results["Variable"] == "internet_users_pct"
][[
    "Outcome", "Coefficient", "TwoWay_SE",
    "CI95_lower", "CI95_upper", "p_value"
]].round(7).to_string(index=False))

print("\n" + "=" * 70)

if primary["Reproduced"].all():
    print("PASS: ALL THREE PRIMARY MODELS REPRODUCED")
else:
    print("WARNING: ORIGINAL RESULTS DIFFER FROM REPRODUCTION")

print("Results saved:", OUT)
print("=" * 70)
