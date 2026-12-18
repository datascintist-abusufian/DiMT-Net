from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm

from scipy.stats import t
from statsmodels.stats.sandwich_covariance import (
    cov_cluster_2groups
)
from statsmodels.stats.multitest import multipletests

REV = Path(
    r"E:\Haque-Dissertation\DiMT-Net_Journal_Revision"
)

SOURCE = (
    REV / "13_Source_Code" /
    "Step31B_Multicollinearity.py"
)

OUT = (
    REV / "03_Econometric_Analysis" /
    "Step31C_Control_Sensitivity"
)

OUT.mkdir(parents=True, exist_ok=True)

print("=" * 95)
print("STEP 31C: CONTROL SENSITIVITY AND MODEL PROGRESSION")
print("=" * 95)

# ----------------------------------------------------------
# 1. Reuse verified Step31B sample and design matrices
# ----------------------------------------------------------

source = SOURCE.read_text(encoding="utf-8-sig")

marker = "orthogonal_bases = {}"

if source.count(marker) != 1:
    raise RuntimeError("Step31B extraction marker mismatch.")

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

designs = environment["designs"]

if (
    len(data),
    data["iso3"].nunique(),
    data["year"].nunique()
) != (3955, 170, 25):
    raise ValueError("Original sample mismatch.")

if exposure != "A2_Corrected":
    raise ValueError("Incorrect platform index.")

if len(controls) != 8:
    raise ValueError("Expected eight controls.")

country_codes = pd.factorize(
    data["iso3"]
)[0]

year_codes = pd.factorize(
    data["year"]
)[0]

df_inference = min(
    data["iso3"].nunique() - 1,
    data["year"].nunique() - 1
)

critical = t.ppf(
    0.975,
    df_inference
)

print("\nESTIMATION SAMPLE")
print("Observations:", len(data))
print("Countries:", data["iso3"].nunique())
print("Years:", data["year"].nunique())
print("Primary exposure:", exposure)
print("Inference degrees of freedom:", df_inference)

# ----------------------------------------------------------
# 2. Define control blocks
# ----------------------------------------------------------

gdp = [
    "ln_gdp_pc",
    "gdp_growth"
]

demographic = [
    "ln_population",
    "urban_pct"
]

inflation = [
    "asinh_inflation"
]

political = [
    "v2x_polyarchy",
    "v2x_corr"
]

internet = [
    "internet_users_pct"
]

def exclude(variables):
    return [
        c for c in controls
        if c not in variables
    ]

strict = "Two_Way_FE_Trends"

specifications = [
    (
        "M01",
        "Pooled_no_controls",
        "Pooled",
        []
    ),
    (
        "M02",
        "Pooled_full_controls",
        "Pooled",
        controls
    ),
    (
        "M03",
        "Country_FE_full_controls",
        "Country_FE",
        controls
    ),
    (
        "M04",
        "TWFE_full_controls",
        "Two_Way_FE",
        controls
    ),
    (
        "M05",
        "Trends_no_controls",
        strict,
        []
    ),
    (
        "M06",
        "Trends_internet_only",
        strict,
        internet
    ),
    (
        "M07",
        "Primary_full_model",
        strict,
        controls
    ),
    (
        "M08",
        "Exclude_GDP_block",
        strict,
        exclude(gdp)
    ),
    (
        "M09",
        "Exclude_demographic_block",
        strict,
        exclude(demographic)
    ),
    (
        "M10",
        "Exclude_inflation",
        strict,
        exclude(inflation)
    ),
    (
        "M11",
        "Exclude_political_block",
        strict,
        exclude(political)
    ),
    (
        "M12",
        "Exclude_internet",
        strict,
        exclude(internet)
    ),
    (
        "M13",
        "Exclude_macro_demographics",
        strict,
        exclude(gdp + demographic + inflation)
    )
]

for number, variable in enumerate(
    controls,
    start=14
):
    specifications.append(
        (
            f"M{number:02d}",
            f"Drop_{variable}",
            strict,
            exclude([variable])
        )
    )

if len(specifications) != 21:
    raise ValueError("Specification count mismatch.")

# Identify duplicate specifications transparently.
# M10 and M12 overlap individual-control exclusions.

manifest = []

seen = {}

for model_id, name, adjustment, included in specifications:

    key = (
        adjustment,
        tuple(sorted(included))
    )

    duplicate_of = seen.get(key, "")

    if not duplicate_of:
        seen[key] = model_id

    manifest.append({
        "Model": model_id,
        "Specification": name,
        "Adjustment": adjustment,
        "Controls_N": len(included),
        "Included_controls": ", ".join(included),
        "Excluded_controls": ", ".join(
            c for c in controls
            if c not in included
        ),
        "Duplicate_of": duplicate_of,
        "Unique_specification": duplicate_of == ""
    })

manifest = pd.DataFrame(manifest)

manifest.to_csv(
    OUT / "Step31C_Specification_Manifest.csv",
    index=False
)

print("\nSPECIFICATION MANIFEST")

print(
    manifest[
        [
            "Model",
            "Specification",
            "Controls_N",
            "Duplicate_of"
        ]
    ].to_string(index=False)
)

print("\nReported specifications:", len(specifications))
print("Unique specifications:", len(seen))

# ----------------------------------------------------------
# 3. Estimate models using two-way clustered inference
# ----------------------------------------------------------

records = []
coefficient_records = []
cache = {}

for model_id, name, adjustment, included in specifications:

    key = (
        adjustment,
        tuple(sorted(included))
    )

    print("\nRunning:", model_id, name)

    if key in cache:

        previous, previous_controls = cache[key]

        for entry in previous:

            copied = entry.copy()

            copied["Model"] = model_id
            copied["Specification"] = name
            copied["Unique_specification"] = False

            records.append(copied)

        for entry in previous_controls:

            copied = entry.copy()

            copied["Model"] = model_id
            copied["Specification"] = name

            coefficient_records.append(copied)

        print("Identical specification reused.")

        continue

    nuisance = designs[adjustment]

    predictor_names = [exposure] + included

    substantive = data[
        predictor_names
    ].to_numpy(dtype=float)

    X = np.column_stack([
        substantive,
        nuisance
    ])

    rank = np.linalg.matrix_rank(X)

    deficiency = X.shape[1] - rank

    print(
        "Design columns:", X.shape[1],
        "| Rank:", rank,
        "| Deficiency:", deficiency
    )

    if deficiency != 0:
        raise ValueError(
            f"Rank deficiency in {model_id}"
        )

    current_results = []
    current_controls = []

    for outcome in outcomes:

        y = data[outcome].to_numpy(dtype=float)

        model = sm.OLS(
            y,
            X,
            hasconst=True
        ).fit()

        covariance, _, _ = cov_cluster_2groups(
            model,
            country_codes,
            year_codes,
            use_correction=True
        )

        beta = float(model.params[0])

        variance = float(covariance[0, 0])

        if not np.isfinite(variance) or variance <= 0:
            raise ValueError(
                f"Invalid exposure variance: {model_id}, {outcome}"
            )

        se = np.sqrt(variance)

        statistic = beta / se

        p_value = 2 * t.sf(
            abs(statistic),
            df_inference
        )

        lower = beta - critical * se
        upper = beta + critical * se

        entry = {
            "Model": model_id,
            "Specification": name,
            "Adjustment": adjustment,
            "Outcome": outcome,
            "N": int(model.nobs),
            "Countries": data["iso3"].nunique(),
            "Years": data["year"].nunique(),
            "Controls_N": len(included),
            "Coefficient": beta,
            "TwoWay_SE": se,
            "Statistic": statistic,
            "Inference_df": df_inference,
            "CI95_lower": lower,
            "CI95_upper": upper,
            "p_value": p_value,
            "R_squared": float(model.rsquared),
            "Adjusted_R_squared":
                float(model.rsquared_adj),
            "Residual_RMSE":
                float(np.sqrt(np.mean(model.resid ** 2))),
            "Design_columns": X.shape[1],
            "Matrix_rank": rank,
            "Rank_deficiency": deficiency,
            "Unique_specification": True
        }

        records.append(entry)
        current_results.append(entry.copy())

        for j, variable in enumerate(predictor_names):

            b = float(model.params[j])
            v = float(covariance[j, j])

            valid = np.isfinite(v) and v > 0

            s = np.sqrt(v) if valid else np.nan

            p = (
                2 * t.sf(abs(b / s), df_inference)
                if valid else np.nan
            )

            item = {
                "Model": model_id,
                "Specification": name,
                "Outcome": outcome,
                "Variable": variable,
                "Coefficient": b,
                "TwoWay_SE": s,
                "CI95_lower": b - critical * s,
                "CI95_upper": b + critical * s,
                "p_value": p,
                "Valid_cluster_variance": valid
            }

            coefficient_records.append(item)
            current_controls.append(item.copy())

        print(
            outcome,
            "| Beta:", round(beta, 6),
            "| SE:", round(se, 6),
            "| p:", round(p_value, 7)
        )

    cache[key] = (
        current_results,
        current_controls
    )

    pd.DataFrame(records).to_csv(
        OUT / "Step31C_Progress.csv",
        index=False
    )

# ----------------------------------------------------------
# 4. Verify corrected primary regression
# ----------------------------------------------------------

results = pd.DataFrame(records)

all_coefficients = pd.DataFrame(
    coefficient_records
)

if len(results) != 63:
    raise ValueError("Expected 63 reported estimates.")

primary = results[
    results["Model"] == "M07"
].set_index("Outcome")

references = {
    "polar_political": (0.295754, 0.086270),
    "polar_society": (0.407460, 0.090713),
    "party_hate_speech": (0.281113, 0.078547)
}

print("\n" + "=" * 90)
print("PRIMARY MODEL REPRODUCTION")
print("=" * 90)

for outcome, (beta_ref, se_ref) in references.items():

    beta_found = primary.loc[
        outcome, "Coefficient"
    ]

    se_found = primary.loc[
        outcome, "TwoWay_SE"
    ]

    passed = (
        abs(beta_found - beta_ref) < 1e-6
        and abs(se_found - se_ref) < 1e-6
    )

    print(
        outcome,
        "| Beta:", round(beta_found, 7),
        "| SE:", round(se_found, 7),
        "|", "PASS" if passed else "CHECK"
    )

    if not passed:
        raise ValueError(
            f"Primary reproduction failed: {outcome}"
        )

# ----------------------------------------------------------
# 5. Calculate coefficient sensitivity
# ----------------------------------------------------------

reference_map = primary[
    "Coefficient"
].to_dict()

results["Primary_beta"] = results[
    "Outcome"
].map(reference_map)

results["Beta_difference"] = (
    results["Coefficient"] -
    results["Primary_beta"]
)

results["Beta_change_pct"] = (
    100 * results["Beta_difference"] /
    results["Primary_beta"]
)

results["Absolute_beta_change_pct"] = (
    results["Beta_change_pct"].abs()
)

results["Positive"] = (
    results["Coefficient"] > 0
)

results["Nominal_significant"] = (
    results["p_value"] < 0.05
)

# Adjust across the unique strict specifications only.

strict_mask = (
    (results["Adjustment"] == strict) &
    results["Unique_specification"]
)

results["Strict_Holm_p"] = np.nan
results["Strict_BH_p"] = np.nan

pvals = results.loc[
    strict_mask, "p_value"
].to_numpy()

results.loc[
    strict_mask, "Strict_Holm_p"
] = multipletests(
    pvals,
    method="holm"
)[1]

results.loc[
    strict_mask, "Strict_BH_p"
] = multipletests(
    pvals,
    method="fdr_bh"
)[1]

results.to_csv(
    OUT / "Step31C_All_Model_Results.csv",
    index=False
)

all_coefficients.to_csv(
    OUT / "Step31C_All_Control_Coefficients.csv",
    index=False
)

# ----------------------------------------------------------
# 6. Model progression
# ----------------------------------------------------------

progression = results[
    results["Model"].isin([
        "M01", "M02", "M03", "M04",
        "M05", "M06", "M07"
    ])
].copy()

progression.to_csv(
    OUT / "Step31C_Model_Progression.csv",
    index=False
)

print("\n" + "=" * 110)
print("MODEL PROGRESSION")
print("=" * 110)

print(
    progression[
        [
            "Model",
            "Outcome",
            "Coefficient",
            "TwoWay_SE",
            "CI95_lower",
            "CI95_upper",
            "p_value",
            "R_squared"
        ]
    ].round(6).to_string(index=False)
)

# ----------------------------------------------------------
# 7. Control block exclusions
# ----------------------------------------------------------

blocks = results[
    results["Model"].isin([
        "M07", "M08", "M09", "M10",
        "M11", "M12", "M13"
    ])
].copy()

blocks.to_csv(
    OUT / "Step31C_Control_Block_Sensitivity.csv",
    index=False
)

print("\n" + "=" * 110)
print("CONTROL BLOCK SENSITIVITY")
print("=" * 110)

print(
    blocks[
        [
            "Specification",
            "Outcome",
            "Coefficient",
            "TwoWay_SE",
            "p_value",
            "Beta_change_pct"
        ]
    ].round(6).to_string(index=False)
)

# ----------------------------------------------------------
# 8. Leave-one-control-out
# ----------------------------------------------------------

leave_one = results[
    results["Model"].isin([
        f"M{i:02d}" for i in range(14, 22)
    ])
].copy()

leave_one.to_csv(
    OUT / "Step31C_Leave_One_Control_Out.csv",
    index=False
)

print("\n" + "=" * 110)
print("LEAVE-ONE-CONTROL-OUT RESULTS")
print("=" * 110)

print(
    leave_one[
        [
            "Specification",
            "Outcome",
            "Coefficient",
            "p_value",
            "Beta_change_pct"
        ]
    ].round(6).to_string(index=False)
)

# ----------------------------------------------------------
# 9. Unique strict specification summary
# ----------------------------------------------------------

strict_results = results.loc[
    strict_mask
].copy()

strict_results["Holm_significant"] = (
    strict_results["Strict_Holm_p"] < 0.05
)

strict_results["BH_significant"] = (
    strict_results["Strict_BH_p"] < 0.05
)

strict_results.to_csv(
    OUT / "Step31C_Unique_Strict_Models.csv",
    index=False
)

summary = strict_results.groupby(
    "Outcome",
    as_index=False
).agg(
    Specifications=("Model", "size"),
    Primary_beta=("Primary_beta", "first"),
    Minimum_beta=("Coefficient", "min"),
    Maximum_beta=("Coefficient", "max"),
    Mean_beta=("Coefficient", "mean"),
    Maximum_change_pct=(
        "Absolute_beta_change_pct", "max"
    ),
    Positive=("Positive", "sum"),
    Nominal_significant=(
        "Nominal_significant", "sum"
    ),
    Holm_significant=("Holm_significant", "sum"),
    BH_significant=("BH_significant", "sum")
)

summary.to_csv(
    OUT / "Step31C_Control_Sensitivity_Summary.csv",
    index=False
)

print("\n" + "=" * 110)
print("STRICT CONTROL SENSITIVITY SUMMARY")
print("=" * 110)

print(summary.round(6).to_string(index=False))

print("\nFINAL SUMMARY")

print("Reported regression estimates:", len(results))
print("Unique regression estimates:",
      int(results["Unique_specification"].sum()))

print(
    "Unique strict regression estimates:",
    len(strict_results)
)

print(
    "Positive strict coefficients:",
    int(strict_results["Positive"].sum())
)

print(
    "Nominally significant strict coefficients:",
    int(strict_results["Nominal_significant"].sum())
)

print(
    "Holm-significant strict coefficients:",
    int(strict_results["Holm_significant"].sum())
)

print(
    "BH-significant strict coefficients:",
    int(strict_results["BH_significant"].sum())
)

print(
    "Maximum rank deficiency:",
    results["Rank_deficiency"].max()
)

print(
    "Maximum leave-one-control-out change (%):",
    leave_one["Absolute_beta_change_pct"].max()
)

print(
    "Invalid substantive coefficient variances:",
    int(
        (~all_coefficients[
            "Valid_cluster_variance"
        ]).sum()
    )
)

print("Primary regression reproduction: PASS")
print("Constant estimation sample: PASS")

print("\nResults saved:", OUT)

print("=" * 95)
print("STEP 31C COMPLETED")
print("=" * 95)
