import numpy as np
import pandas as pd
import statsmodels.api as sm

from pathlib import Path
from scipy.stats import t
from statsmodels.stats.sandwich_covariance import cov_cluster_2groups
from statsmodels.stats.multitest import multipletests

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

components = {
    "online_media_use": "Z_Online",
    "sm_campaign_use": "Z_Campaign",
    "sm_mobilisation_public": "Z_Mobilisation"
}

if len(df) != 4457 or not df["year"].between(2000, 2024).all():
    raise ValueError("Unexpected analytical sample.")

for raw, new in components.items():

    df[new] = (
        (df[raw] - df[raw].mean())
        / df[raw].std(ddof=1)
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

features = list(components.values())

if (len(data), data["iso3"].nunique(),
    data["year"].nunique()) != (3955, 170, 25):
    raise ValueError("Sample mismatch.")

if not np.isfinite(
    data[features + controls + outcomes].to_numpy()
).all():
    raise ValueError("Non-finite model values.")

print("=" * 80)
print("STEP 15: SIMULTANEOUS PLATFORM COMPONENT REGRESSION")
print("=" * 80)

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
    [
        data[features + controls].astype(float),
        country,
        year,
        trends
    ],
    axis=1
)

X = sm.add_constant(X, has_constant="add")

rank = np.linalg.matrix_rank(X.to_numpy())
deficiency = X.shape[1] - rank

print("Design matrix columns:", X.shape[1])
print("Matrix rank:", rank)
print("Rank deficiency:", deficiency)

if deficiency != 0:
    raise ValueError("Rank deficient design matrix.")

g1 = pd.Categorical(data["iso3"]).codes.astype(int)
g2 = pd.Categorical(data["year"]).codes.astype(int)

df_t = min(len(np.unique(g1)), len(np.unique(g2))) - 1
critical = t.ppf(0.975, df_t)

print("Inference degrees of freedom:", df_t)

results = []
contrasts = []

comparisons = [
    ("Z_Campaign", "Z_Online"),
    ("Z_Mobilisation", "Z_Online"),
    ("Z_Campaign", "Z_Mobilisation")
]

for outcome in outcomes:

    print("\nRunning:", outcome)

    model = sm.OLS(data[outcome], X).fit()

    cov, _, _ = cov_cluster_2groups(
        model, g1, g2, use_correction=True
    )

    for variable in features + ["internet_users_pct"]:

        pos = X.columns.get_loc(variable)
        beta = model.params[variable]
        variance = cov[pos, pos]

        if not np.isfinite(variance) or variance <= 0:
            raise ValueError(
                f"Invalid variance: {outcome}, {variable}"
            )

        se = np.sqrt(variance)
        statistic = beta / se
        p = 2 * t.sf(abs(statistic), df_t)

        results.append({
            "Outcome": outcome,
            "Variable": variable,
            "N": len(data),
            "Countries": data["iso3"].nunique(),
            "Years": data["year"].nunique(),
            "Coefficient": beta,
            "TwoWay_SE": se,
            "CI95_lower": beta - critical * se,
            "CI95_upper": beta + critical * se,
            "t_statistic": statistic,
            "p_value": p,
            "R_squared": model.rsquared,
            "Adjusted_R_squared": model.rsquared_adj,
            "Rank_deficiency": deficiency
        })

    for a, b in comparisons:

        i = X.columns.get_loc(a)
        j = X.columns.get_loc(b)

        difference = model.params[a] - model.params[b]

        variance = (
            cov[i, i] + cov[j, j] - 2 * cov[i, j]
        )

        if not np.isfinite(variance) or variance <= 0:
            raise ValueError(
                f"Invalid contrast variance: {a} versus {b}"
            )

        se = np.sqrt(variance)
        statistic = difference / se
        p = 2 * t.sf(abs(statistic), df_t)

        contrasts.append({
            "Outcome": outcome,
            "Comparison": f"{a} minus {b}",
            "Beta_difference": difference,
            "TwoWay_SE": se,
            "CI95_lower": difference - critical * se,
            "CI95_upper": difference + critical * se,
            "t_statistic": statistic,
            "p_value": p
        })

results = pd.DataFrame(results)
contrasts = pd.DataFrame(contrasts)

main = results[
    results["Variable"].isin(features)
].copy()

internet = results[
    results["Variable"] == "internet_users_pct"
].copy()

for table in [main, contrasts, internet]:

    table["Holm_p"] = multipletests(
        table["p_value"],
        method="holm"
    )[1]

    table["BH_FDR_p"] = multipletests(
        table["p_value"],
        method="fdr_bh"
    )[1]

    table["Bonferroni_p"] = multipletests(
        table["p_value"],
        method="bonferroni"
    )[1]

main.to_csv(
    OUT / "Step15_Simultaneous_Component_Regression.csv",
    index=False
)

contrasts.to_csv(
    OUT / "Step15_Component_Coefficient_Contrasts.csv",
    index=False
)

internet.to_csv(
    OUT / "Step15_Internet_Penetration_Results.csv",
    index=False
)

print("\n" + "=" * 80)
print("SIMULTANEOUS COMPONENT RESULTS")
print("=" * 80)

print(main[[
    "Outcome",
    "Variable",
    "Coefficient",
    "TwoWay_SE",
    "CI95_lower",
    "CI95_upper",
    "p_value",
    "Holm_p"
]].round(7).to_string(index=False))

print("\nFORMAL COEFFICIENT DIFFERENCE TESTS\n")

print(contrasts[[
    "Outcome",
    "Comparison",
    "Beta_difference",
    "CI95_lower",
    "CI95_upper",
    "p_value",
    "Holm_p"
]].round(7).to_string(index=False))

print("\nINTERNET PENETRATION RESULTS\n")

print(internet[[
    "Outcome",
    "Coefficient",
    "TwoWay_SE",
    "CI95_lower",
    "CI95_upper",
    "p_value",
    "Holm_p"
]].round(7).to_string(index=False))

print("\nSUMMARY")

for variable in features:

    temp = main[main["Variable"] == variable]

    print(
        variable,
        "| Nominally significant:",
        (temp["p_value"] < 0.05).sum(),
        "/ 3",
        "| Holm significant:",
        (temp["Holm_p"] < 0.05).sum(),
        "/ 3"
    )

print(
    "\nSignificant coefficient differences:",
    (contrasts["p_value"] < 0.05).sum(),
    "/ 9"
)

print(
    "Holm-significant differences:",
    (contrasts["Holm_p"] < 0.05).sum(),
    "/ 9"
)

print("\nResults saved:", OUT)

print("=" * 80)
print("STEP 15 COMPLETED")
print("=" * 80)
