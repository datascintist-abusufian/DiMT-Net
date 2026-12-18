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

indices = pd.read_csv(
    REV / "02_Index_Validation" /
    "Step16_Alternative_Indices.csv"
)

reference = pd.read_csv(
    REV / "02_Index_Validation" /
    "Step14_Index_Sensitivity_Regression.csv"
)

reference = reference[
    reference["Index"] == "A2_Corrected"
].set_index("Outcome")

data = sample.merge(
    df,
    on=["iso3", "year"],
    how="left",
    validate="one_to_one"
)

data = data.merge(
    indices[["iso3", "year", "A2_Corrected"]],
    on=["iso3", "year"],
    how="left",
    validate="one_to_one"
)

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

exposure = "A2_Corrected"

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
    raise ValueError("Missing or invalid model values.")

if (len(data), data["iso3"].nunique(),
    data["year"].nunique()) != (3955, 170, 25):
    raise ValueError("Primary sample mismatch.")

print("=" * 80)
print("STEP 17: FINAL A2 DISINFORMATION PATHWAY ANALYSIS")
print("=" * 80)

print("Observations:", len(data))
print("Countries:", data["iso3"].nunique())
print("Years:", data["year"].nunique())
print("Primary index: A2_Corrected")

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
    [
        data[predictors].astype(float),
        country,
        year,
        trends
    ],
    axis=1
)

X_base = sm.add_constant(X_base, has_constant="add")

g1 = pd.Categorical(data["iso3"]).codes.astype(int)
g2 = pd.Categorical(data["year"]).codes.astype(int)

df_t = min(len(np.unique(g1)), len(np.unique(g2))) - 1
critical = t.ppf(0.975, df_t)

all_results = []
diagnostics = []

def fit_model(target, X, model_name, variables):

    model = sm.OLS(data[target], X).fit()

    deficiency = X.shape[1] - model.model.rank

    if deficiency != 0:
        raise ValueError(f"Rank deficiency: {model_name}")

    cov, _, _ = cov_cluster_2groups(
        model, g1, g2, use_correction=True
    )

    diagnostics.append({
        "Model": model_name,
        "Target": target,
        "N": len(data),
        "Countries": data["iso3"].nunique(),
        "Years": data["year"].nunique(),
        "Columns": X.shape[1],
        "Rank": model.model.rank,
        "Rank_deficiency": deficiency,
        "R_squared": model.rsquared,
        "Adjusted_R_squared": model.rsquared_adj
    })

    estimates = {}

    for variable in variables:

        pos = X.columns.get_loc(variable)
        beta = model.params[variable]
        variance = cov[pos, pos]

        se = (
            np.sqrt(variance)
            if np.isfinite(variance) and variance > 0
            else np.nan
        )

        if variable in [exposure] + mechanisms and not np.isfinite(se):
            raise ValueError(
                f"Invalid variance: {model_name}, {variable}"
            )

        p = 2 * t.sf(abs(beta / se), df_t)

        entry = {
            "Model": model_name,
            "Target": target,
            "Variable": variable,
            "Coefficient": beta,
            "TwoWay_SE": se,
            "CI95_lower": beta - critical * se,
            "CI95_upper": beta + critical * se,
            "p_value": p,
            "N": len(data),
            "Countries": data["iso3"].nunique(),
            "Years": data["year"].nunique(),
            "df": df_t,
            "R_squared": model.rsquared
        }

        estimates[variable] = entry
        all_results.append(entry)

    return estimates

def corrections(table, column, prefix):

    for method, name in [
        ("holm", "Holm"),
        ("fdr_bh", "BH"),
        ("bonferroni", "Bonferroni")
    ]:

        table[f"{prefix}_{name}_p"] = multipletests(
            table[column],
            method=method
        )[1]

    return table

# 1. Primary A2 regression verification

baseline = {}

print("\nPRIMARY A2 MODEL VERIFICATION")

for y in outcomes:

    estimates = fit_model(
        y, X_base, "Primary_A2", predictors
    )

    b = estimates[exposure]

    for key in ["Coefficient", "TwoWay_SE"]:

        if not np.isclose(
            b[key],
            reference.loc[y, key],
            atol=1e-8,
            rtol=0
        ):
            raise ValueError(f"Reference mismatch: {y}, {key}")

    baseline[y] = b

    print(y, "PASS")

# 2. Platform-to-disinformation models

stage1 = []

for m in mechanisms:

    estimates = fit_model(
        m, X_base, "Platform_to_disinformation", predictors
    )

    stage1.append(estimates[exposure].copy())

stage1 = pd.DataFrame(stage1)

stage1 = corrections(stage1, "p_value", "Platform")

# 3. Nine individual joint models

joint = []

for m in mechanisms:

    X = pd.concat(
        [X_base, data[[m]].astype(float)],
        axis=1
    )

    for y in outcomes:

        print("Running joint model:", y, "+", m)

        estimates = fit_model(
            y, X, "Joint_" + m, predictors + [m]
        )

        b = baseline[y]
        a = estimates[exposure]
        d = estimates[m]

        attenuation = (
            100 * (b["Coefficient"] - a["Coefficient"])
            / b["Coefficient"]
        )

        joint.append({
            "Outcome": y,
            "Mechanism": m,
            "N": len(data),
            "Countries": data["iso3"].nunique(),
            "Baseline_beta": b["Coefficient"],
            "Baseline_SE": b["TwoWay_SE"],
            "Adjusted_beta": a["Coefficient"],
            "Adjusted_SE": a["TwoWay_SE"],
            "Adjusted_CI_lower": a["CI95_lower"],
            "Adjusted_CI_upper": a["CI95_upper"],
            "Adjusted_p": a["p_value"],
            "Disinfo_beta": d["Coefficient"],
            "Disinfo_SE": d["TwoWay_SE"],
            "Disinfo_CI_lower": d["CI95_lower"],
            "Disinfo_CI_upper": d["CI95_upper"],
            "Disinfo_p": d["p_value"],
            "Attenuation_pct": attenuation,
            "R_squared": d["R_squared"]
        })

joint = pd.DataFrame(joint)

joint = corrections(joint, "Disinfo_p", "Disinfo")
joint = corrections(joint, "Adjusted_p", "Adjusted")

# 4. All three disinformation measures simultaneously

X_all = pd.concat(
    [X_base, data[mechanisms].astype(float)],
    axis=1
)

combined = []

for y in outcomes:

    print("Running simultaneous model:", y)

    estimates = fit_model(
        y,
        X_all,
        "All_disinformation",
        predictors + mechanisms
    )

    b = baseline[y]["Coefficient"]
    a = estimates[exposure]["Coefficient"]

    attenuation = 100 * (b - a) / b

    for variable in [exposure] + mechanisms:

        entry = estimates[variable].copy()

        entry["Baseline_platform_beta"] = b
        entry["Combined_attenuation_pct"] = attenuation

        combined.append(entry)

combined = pd.DataFrame(combined)

combined_disinfo = combined[
    combined["Variable"].isin(mechanisms)
].copy()

combined_platform = combined[
    combined["Variable"] == exposure
].copy()

combined_disinfo = corrections(
    combined_disinfo, "p_value", "Combined"
)

combined_platform = corrections(
    combined_platform, "p_value", "Combined"
)

combined = pd.concat(
    [combined_platform, combined_disinfo],
    ignore_index=True
)

# Save all results

stage1.to_csv(
    OUT / "Step17_A2_Platform_Disinformation.csv",
    index=False
)

joint.to_csv(
    OUT / "Step17_A2_Nine_Joint_Models.csv",
    index=False
)

combined.to_csv(
    OUT / "Step17_A2_All_Disinformation_Models.csv",
    index=False
)

pd.DataFrame(all_results).to_csv(
    OUT / "Step17_A2_All_Coefficients.csv",
    index=False
)

diagnostics = pd.DataFrame(diagnostics)

diagnostics.to_csv(
    OUT / "Step17_A2_Model_Diagnostics.csv",
    index=False
)

print("\n" + "=" * 80)
print("STAGE 1: PLATFORM TO DISINFORMATION")
print("=" * 80)

print(stage1[[
    "Target", "Coefficient", "TwoWay_SE",
    "CI95_lower", "CI95_upper",
    "p_value", "Platform_Holm_p"
]].round(7).to_string(index=False))

print("\n" + "=" * 80)
print("STAGE 2: NINE JOINT MODELS")
print("=" * 80)

print(joint[[
    "Outcome",
    "Mechanism",
    "Baseline_beta",
    "Adjusted_beta",
    "Adjusted_p",
    "Disinfo_beta",
    "Disinfo_p",
    "Disinfo_Holm_p",
    "Attenuation_pct"
]].round(7).to_string(index=False))

print("\n" + "=" * 80)
print("ALL THREE DISINFORMATION VARIABLES SIMULTANEOUSLY")
print("=" * 80)

print(combined[[
    "Target",
    "Variable",
    "Coefficient",
    "TwoWay_SE",
    "CI95_lower",
    "CI95_upper",
    "p_value",
    "Combined_Holm_p",
    "Combined_attenuation_pct"
]].round(7).to_string(index=False))

print("\nSUMMARY")

print("Models completed:", len(diagnostics))

print(
    "Stage 1 Holm significant:",
    (stage1["Platform_Holm_p"] < 0.05).sum(), "/ 3"
)

print(
    "Joint disinformation Holm significant:",
    (joint["Disinfo_Holm_p"] < 0.05).sum(), "/ 9"
)

print(
    "Adjusted platform Holm significant:",
    (joint["Adjusted_Holm_p"] < 0.05).sum(), "/ 9"
)

print(
    "Joint disinformation Bonferroni significant:",
    (joint["Disinfo_Bonferroni_p"] < 0.05).sum(), "/ 9"
)

print(
    "Combined disinformation Holm significant:",
    (combined_disinfo["Combined_Holm_p"] < 0.05).sum(), "/ 9"
)

print(
    "Minimum individual attenuation:",
    round(joint["Attenuation_pct"].min(), 4), "%"
)

print(
    "Maximum individual attenuation:",
    round(joint["Attenuation_pct"].max(), 4), "%"
)

print(
    "Maximum rank deficiency:",
    diagnostics["Rank_deficiency"].max()
)

print("\nResults saved:", OUT)

print("=" * 80)
print("STEP 17 COMPLETED")
print("=" * 80)
