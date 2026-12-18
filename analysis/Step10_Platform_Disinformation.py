import numpy as np
import pandas as pd
import statsmodels.api as sm

from pathlib import Path
from scipy.stats import t
from statsmodels.stats.sandwich_covariance import cov_cluster_2groups
from statsmodels.stats.multitest import multipletests

BASE = Path(r"E:\Haque-Dissertation")
REV = BASE / "DiMT-Net_Journal_Revision"
OUT = REV / "05_Joint_Regression_Models"

df = pd.read_csv(
    BASE / "analysis_outputs" /
    "panel_analysis_sample_2000_2024.csv",
    low_memory=False
)

sample = pd.read_csv(
    REV / "03_Econometric_Analysis" /
    "Step09_Primary_Estimation_Sample.csv"
)

data = sample.merge(
    df,
    on=["iso3", "year"],
    how="left",
    validate="one_to_one",
    indicator=True
)

if not data["_merge"].eq("both").all():
    raise ValueError("Primary sample matching failed.")

data = data.drop(columns="_merge")

data["ln_gdp_pc"] = np.log(data["gdp_pc_const"])
data["ln_population"] = np.log(data["population"])
data["asinh_inflation"] = np.arcsinh(data["inflation"])

mechanisms = {
    "disinfo_government": "Government disinformation",
    "disinfo_parties": "Political party disinformation",
    "disinfo_foreign": "Foreign government disinformation"
}

predictors = [
    "platform_intensity_idx",
    "internet_users_pct",
    "ln_gdp_pc",
    "gdp_growth",
    "ln_population",
    "urban_pct",
    "asinh_inflation",
    "v2x_polyarchy",
    "v2x_corr"
]

required = predictors + list(mechanisms)

if not np.isfinite(data[required].to_numpy()).all():
    raise ValueError("Missing or non-finite model values.")

if (len(data), data["iso3"].nunique(),
    data["year"].nunique()) != (3955, 170, 25):
    raise ValueError("Primary estimation sample mismatch.")

print("=" * 75)
print("STEP 10: PLATFORM ACTIVITY AND DISINFORMATION")
print("=" * 75)

print("Observations:", len(data))
print("Countries:", data["iso3"].nunique())
print("Years:", data["year"].nunique())
print("Primary sample matching: PASS")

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

rank = np.linalg.matrix_rank(X.to_numpy())
deficiency = X.shape[1] - rank

print("Design columns:", X.shape[1])
print("Matrix rank:", rank)
print("Rank deficiency:", deficiency)

if deficiency != 0:
    raise ValueError("Rank-deficient design matrix.")

g1 = pd.Categorical(data["iso3"]).codes.astype(int)
g2 = pd.Categorical(data["year"]).codes.astype(int)

df_t = min(len(np.unique(g1)), len(np.unique(g2))) - 1
critical = t.ppf(0.975, df_t)

print("Inference degrees of freedom:", df_t)

original = {
    "disinfo_government": 0.2312651675724184,
    "disinfo_parties": 0.2522074502675914,
    "disinfo_foreign": 0.2052621091596068
}

results = []

for mechanism, label in mechanisms.items():

    model = sm.OLS(data[mechanism], X).fit()

    cov, _, _ = cov_cluster_2groups(
        model, g1, g2, use_correction=True
    )

    for variable in predictors:

        pos = X.columns.get_loc(variable)
        beta = model.params[variable]
        variance = cov[pos, pos]

        if variable == "platform_intensity_idx":
            if not np.isfinite(variance) or variance <= 0:
                raise ValueError(
                    f"Invalid clustered variance: {mechanism}"
                )

        se = np.sqrt(variance) if variance > 0 else np.nan
        statistic = beta / se
        p = 2 * t.sf(abs(statistic), df_t)

        results.append({
            "Mechanism": label,
            "Mechanism_code": mechanism,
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

main = results[
    results["Variable"] == "platform_intensity_idx"
].copy()

main["Original_beta"] = main["Mechanism_code"].map(original)

main["Beta_change"] = (
    main["Coefficient"] - main["Original_beta"]
)

main["Holm_p"] = multipletests(
    main["p_value"], method="holm"
)[1]

main["BH_FDR_p"] = multipletests(
    main["p_value"], method="fdr_bh"
)[1]

main["Bonferroni_p"] = multipletests(
    main["p_value"], method="bonferroni"
)[1]

results.to_csv(
    OUT / "Step10_All_Coefficients.csv",
    index=False
)

main.to_csv(
    OUT / "Step10_Platform_Disinformation_Strict.csv",
    index=False
)

print("\nCORRECTED PLATFORM-TO-DISINFORMATION RESULTS\n")

print(main[[
    "Mechanism_code",
    "Coefficient",
    "TwoWay_SE",
    "CI95_lower",
    "CI95_upper",
    "p_value",
    "R_squared"
]].round(7).to_string(index=False))

print("\nORIGINAL VERSUS CORRECTED COEFFICIENTS\n")

print(main[[
    "Mechanism_code",
    "Original_beta",
    "Coefficient",
    "Beta_change"
]].round(7).to_string(index=False))

print("\nMULTIPLE TESTING CORRECTIONS\n")

print(main[[
    "Mechanism_code",
    "p_value",
    "Holm_p",
    "BH_FDR_p",
    "Bonferroni_p"
]].round(8).to_string(index=False))

print("\nINTERNET PENETRATION RESULTS\n")

print(results[
    results["Variable"] == "internet_users_pct"
][[
    "Mechanism_code",
    "Coefficient",
    "TwoWay_SE",
    "CI95_lower",
    "CI95_upper",
    "p_value"
]].round(7).to_string(index=False))

print("\n" + "=" * 75)
print("STEP 10 COMPLETED")
print("Results saved:", OUT)
print("=" * 75)
