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

reference = pd.read_csv(
    REV / "03_Econometric_Analysis" /
    "Step09_Primary_Reproduction_Check.csv"
).set_index("Outcome")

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

mechanisms = [
    "disinfo_government",
    "disinfo_parties",
    "disinfo_foreign"
]

exposure = "platform_intensity_idx"

predictors = [
    exposure,
    "internet_users_pct",
    "ln_gdp_pc",
    "gdp_growth",
    "ln_population",
    "urban_pct",
    "asinh_inflation",
    "v2x_polyarchy",
    "v2x_corr"
]

required = outcomes + mechanisms + predictors

if not np.isfinite(data[required].to_numpy()).all():
    raise ValueError("Non-finite values detected.")

if (len(data), data["iso3"].nunique(),
    data["year"].nunique()) != (3955, 170, 25):
    raise ValueError("Estimation sample mismatch.")

print("=" * 80)
print("STEP 11: CORRECTED NINE JOINT REGRESSION MODELS")
print("=" * 80)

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

X_base = pd.concat(
    [data[predictors].astype(float), country, year, trends],
    axis=1
)

X_base = sm.add_constant(X_base, has_constant="add")

g1 = pd.Categorical(data["iso3"]).codes.astype(int)
g2 = pd.Categorical(data["year"]).codes.astype(int)

df_t = min(len(np.unique(g1)), len(np.unique(g2))) - 1
critical = t.ppf(0.975, df_t)

def fit_model(y, X):

    model = sm.OLS(y, X).fit()

    cov, _, _ = cov_cluster_2groups(
        model, g1, g2, use_correction=True
    )

    return model, cov

def extract(model, cov, X, variable):

    pos = X.columns.get_loc(variable)
    beta = model.params[variable]
    variance = cov[pos, pos]

    if not np.isfinite(variance) or variance <= 0:
        raise ValueError(
            f"Invalid variance for {variable}"
        )

    se = np.sqrt(variance)
    statistic = beta / se
    p = 2 * t.sf(abs(statistic), df_t)

    return {
        "beta": beta,
        "SE": se,
        "CI_lower": beta - critical * se,
        "CI_upper": beta + critical * se,
        "p": p
    }

baseline = {}

print("\nVERIFYING BASELINE MODELS")

for outcome in outcomes:

    model, cov = fit_model(data[outcome], X_base)

    b = extract(model, cov, X_base, exposure)

    if not np.isclose(
        b["beta"],
        reference.loc[outcome, "Coefficient"],
        atol=1e-8,
        rtol=0
    ):
        raise ValueError("Baseline coefficient mismatch.")

    if not np.isclose(
        b["SE"],
        reference.loc[outcome, "TwoWay_SE"],
        atol=1e-8,
        rtol=0
    ):
        raise ValueError("Baseline standard error mismatch.")

    baseline[outcome] = b

    print(outcome, "PASS")

results = []
all_coefficients = []

for mechanism in mechanisms:

    X_joint = pd.concat(
        [X_base, data[[mechanism]].astype(float)],
        axis=1
    )

    rank = np.linalg.matrix_rank(X_joint.to_numpy())
    deficiency = X_joint.shape[1] - rank

    if deficiency != 0:
        raise ValueError(
            f"Rank deficiency detected: {mechanism}"
        )

    for outcome in outcomes:

        print("\nRunning:", outcome, "+", mechanism)

        model, cov = fit_model(data[outcome], X_joint)

        b = baseline[outcome]

        a = extract(
            model, cov, X_joint, exposure
        )

        m = extract(
            model, cov, X_joint, mechanism
        )

        attenuation = (
            (b["beta"] - a["beta"])
            / b["beta"]
        ) * 100

        results.append({
            "Outcome": outcome,
            "Mechanism": mechanism,
            "N": len(data),
            "Countries": data["iso3"].nunique(),
            "Years": data["year"].nunique(),
            "Baseline_beta": b["beta"],
            "Baseline_SE": b["SE"],
            "Baseline_CI_lower": b["CI_lower"],
            "Baseline_CI_upper": b["CI_upper"],
            "Baseline_p": b["p"],
            "Adjusted_beta": a["beta"],
            "Adjusted_SE": a["SE"],
            "Adjusted_CI_lower": a["CI_lower"],
            "Adjusted_CI_upper": a["CI_upper"],
            "Adjusted_p": a["p"],
            "Disinfo_beta": m["beta"],
            "Disinfo_SE": m["SE"],
            "Disinfo_CI_lower": m["CI_lower"],
            "Disinfo_CI_upper": m["CI_upper"],
            "Disinfo_p": m["p"],
            "Attenuation_pct": attenuation,
            "R_squared": model.rsquared,
            "Adjusted_R_squared": model.rsquared_adj,
            "Rank_deficiency": deficiency,
            "df": df_t
        })

        for variable in predictors + [mechanism]:

            pos = X_joint.columns.get_loc(variable)
            variance = cov[pos, pos]

            beta = model.params[variable]
            se = np.sqrt(variance) if variance > 0 else np.nan
            p = 2 * t.sf(abs(beta / se), df_t)

            all_coefficients.append({
                "Outcome": outcome,
                "Mechanism": mechanism,
                "Variable": variable,
                "Coefficient": beta,
                "TwoWay_SE": se,
                "CI_lower": beta - critical * se,
                "CI_upper": beta + critical * se,
                "p_value": p,
                "N": len(data)
            })

results = pd.DataFrame(results)

for prefix, column in [
    ("Disinfo", "Disinfo_p"),
    ("Adjusted_platform", "Adjusted_p")
]:

    for label, method in [
        ("Holm", "holm"),
        ("BH", "fdr_bh"),
        ("Bonferroni", "bonferroni")
    ]:

        results[f"{prefix}_{label}_p"] = multipletests(
            results[column],
            method=method
        )[1]

results = results.sort_values(
    ["Outcome", "Mechanism"]
).reset_index(drop=True)

results.to_csv(
    OUT / "Step11_Nine_Joint_Models_Strict.csv",
    index=False
)

pd.DataFrame(all_coefficients).to_csv(
    OUT / "Step11_All_Joint_Model_Coefficients.csv",
    index=False
)

print("\n" + "=" * 80)
print("JOINT REGRESSION RESULTS")
print("=" * 80)

print(results[[
    "Outcome",
    "Mechanism",
    "Baseline_beta",
    "Adjusted_beta",
    "Adjusted_p",
    "Disinfo_beta",
    "Disinfo_p",
    "Attenuation_pct"
]].round(6).to_string(index=False))

print("\nDISINFORMATION CONFIDENCE INTERVALS\n")

print(results[[
    "Outcome",
    "Mechanism",
    "Disinfo_beta",
    "Disinfo_SE",
    "Disinfo_CI_lower",
    "Disinfo_CI_upper",
    "R_squared"
]].round(6).to_string(index=False))

print("\nMULTIPLE TESTING CORRECTIONS\n")

print(results[[
    "Outcome",
    "Mechanism",
    "Disinfo_p",
    "Disinfo_Holm_p",
    "Disinfo_BH_p",
    "Disinfo_Bonferroni_p",
    "Adjusted_platform_Holm_p"
]].round(7).to_string(index=False))

print("\nSUMMARY")

print("Models completed:", len(results))

print(
    "Significant disinformation coefficients:",
    (results["Disinfo_p"] < 0.05).sum(),
    "/ 9"
)

print(
    "Holm-significant disinformation coefficients:",
    (results["Disinfo_Holm_p"] < 0.05).sum(),
    "/ 9"
)

print(
    "Significant adjusted platform coefficients:",
    (results["Adjusted_p"] < 0.05).sum(),
    "/ 9"
)

print(
    "Minimum attenuation:",
    round(results["Attenuation_pct"].min(), 4), "%"
)

print(
    "Maximum attenuation:",
    round(results["Attenuation_pct"].max(), 4), "%"
)

print(
    "Maximum rank deficiency:",
    results["Rank_deficiency"].max()
)

print("\nResults saved:", OUT)
print("STEP 11 COMPLETED")
print("=" * 80)
