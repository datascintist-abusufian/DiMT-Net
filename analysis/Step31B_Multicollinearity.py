from pathlib import Path
import ast
import numpy as np
import pandas as pd

REV = Path(
    r"E:\Haque-Dissertation\DiMT-Net_Journal_Revision"
)

SOURCE = (
    REV / "13_Source_Code" /
    "Step17_Final_A2_Pathways.py"
)

OUT = (
    REV / "03_Econometric_Analysis" /
    "Step31B_Multicollinearity"
)

OUT.mkdir(parents=True, exist_ok=True)

print("=" * 90)
print("STEP 31B: MULTICOLLINEARITY AND FIXED-EFFECTS DIAGNOSTICS")
print("=" * 90)

# ----------------------------------------------------------
# 1. Reuse original Step17 preparation
# ----------------------------------------------------------

source = SOURCE.read_text(encoding="utf-8-sig")

tree = ast.parse(source)

functions = [
    node for node in tree.body
    if isinstance(node, ast.FunctionDef)
    and node.name == "fit_model"
]

if len(functions) != 1:
    raise RuntimeError("Cannot identify Step17 setup.")

setup = "".join(
    source.splitlines(keepends=True)[
        :functions[0].lineno - 1
    ]
)

if ".to_csv(" in setup or ".to_excel(" in setup:
    raise RuntimeError(
        "Unexpected output instruction in extracted setup."
    )

environment = {
    "__name__": "__main__",
    "__file__": str(SOURCE)
}

exec(
    compile(setup, str(SOURCE), "exec"),
    environment
)

data = environment["data"].copy()

data = data.reset_index(drop=True)

exposure = "A2_Corrected"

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

mechanisms = [
    "disinfo_government",
    "disinfo_parties",
    "disinfo_foreign"
]

components = [
    "online_media_use",
    "sm_campaign_use",
    "sm_mobilisation_public"
]

outcomes = [
    "polar_political",
    "polar_society",
    "party_hate_speech"
]

# Recover component variables if Step17 retained
# only the primary regression variables.

missing_components = [
    c for c in components
    if c not in data.columns
]

if missing_components:

    original = environment["df"].copy()

    data = data.merge(
        original[
            ["iso3", "year"] + missing_components
        ],
        on=["iso3", "year"],
        how="left",
        validate="one_to_one",
        sort=False
    )

required = (
    [exposure] +
    controls +
    mechanisms +
    components +
    outcomes
)

missing = set(required) - set(data.columns)

if missing:
    raise ValueError(
        f"Missing required variables: {missing}"
    )

if (
    len(data),
    data["iso3"].nunique(),
    data["year"].nunique()
) != (3955, 170, 25):
    raise ValueError("Primary sample mismatch.")

if data.duplicated(["iso3", "year"]).any():
    raise ValueError("Duplicate country-year records.")

if not np.isfinite(
    data[required].to_numpy(dtype=float)
).all():
    raise ValueError("Invalid predictor values.")

original_predictors = list(environment["predictors"])

if set(original_predictors) != set(
    [exposure] + controls
):
    print("Original predictors:", original_predictors)
    raise ValueError("Step17 predictor mismatch.")

print("\nPRIMARY SAMPLE VERIFICATION")
print("Observations:", len(data))
print("Countries:", data["iso3"].nunique())
print("Years:", data["year"].nunique())
print("Period:", data["year"].min(), "-", data["year"].max())
print("Step17 predictor matching: PASS")
print("Missing values: 0")
print("Duplicated country-years: 0")

# ----------------------------------------------------------
# 2. Construct fixed effects and country trends
# ----------------------------------------------------------

country = pd.get_dummies(
    data["iso3"],
    drop_first=True,
    dtype=float
)

year = pd.get_dummies(
    data["year"],
    drop_first=True,
    dtype=float
)

centred_year = (
    data["year"] - data["year"].min()
)

trends = country.mul(
    centred_year,
    axis=0
)

constant = np.ones((len(data), 1))

D_country = np.column_stack([
    constant,
    country.to_numpy()
])

D_twfe = np.column_stack([
    constant,
    country.to_numpy(),
    year.to_numpy()
])

D_trends = np.column_stack([
    constant,
    country.to_numpy(),
    year.to_numpy(),
    trends.to_numpy()
])

print("\nNUISANCE DESIGN MATRICES")

designs = {
    "Pooled": constant,
    "Country_FE": D_country,
    "Two_Way_FE": D_twfe,
    "Two_Way_FE_Trends": D_trends
}

orthogonal_bases = {}

for name, design in designs.items():

    rank = np.linalg.matrix_rank(design)

    print(
        name,
        "| Columns:", design.shape[1],
        "| Rank:", rank,
        "| Deficiency:", design.shape[1] - rank
    )

    if rank != design.shape[1]:
        raise ValueError(
            f"Rank deficiency in {name}"
        )

    Q, _ = np.linalg.qr(
        design,
        mode="reduced"
    )

    orthogonal_bases[name] = Q

# ----------------------------------------------------------
# 3. Regression specifications
# ----------------------------------------------------------

specifications = {
    "M1_Primary":
        [exposure] + controls,

    "M2_All_Disinformation":
        [exposure] + controls + mechanisms,

    "M3_Individual_Components":
        components + controls + mechanisms
}

all_variables = list(dict.fromkeys(
    [exposure] + controls + mechanisms + components
))

X_all = data[all_variables].to_numpy(dtype=float)

residualised = {}

variation_records = []

for adjustment, Q in orthogonal_bases.items():

    residuals = X_all - Q @ (Q.T @ X_all)

    residualised[adjustment] = pd.DataFrame(
        residuals,
        columns=all_variables
    )

    max_projection_error = np.max(
        np.abs(Q.T @ residuals)
    )

    print(
        f"{adjustment} residualisation error:",
        max_projection_error
    )

    for j, variable in enumerate(all_variables):

        raw_sd = np.std(
            X_all[:, j],
            ddof=1
        )

        residual_sd = np.std(
            residuals[:, j],
            ddof=1
        )

        variation_records.append({
            "Adjustment": adjustment,
            "Variable": variable,
            "Original_SD": raw_sd,
            "Residual_SD": residual_sd,
            "Remaining_variance_pct":
                100 * (residual_sd / raw_sd) ** 2,
            "Remaining_SD_pct":
                100 * residual_sd / raw_sd,
            "Projection_error":
                max_projection_error
        })

variation = pd.DataFrame(variation_records)

variation.to_csv(
    OUT / "Step31B_Remaining_Variation.csv",
    index=False
)

# ----------------------------------------------------------
# 4. VIF and correlation analysis
# ----------------------------------------------------------

vif_records = []
condition_records = []
pair_records = []
summary_records = []

for model_name, variables in specifications.items():

    print("\n" + "=" * 80)
    print("MODEL:", model_name)
    print("Predictors:", len(variables))
    print("=" * 80)

    for adjustment, frame in residualised.items():

        values = frame[variables].to_numpy(dtype=float)

        sd = values.std(axis=0, ddof=1)

        if np.any(sd < 1e-12):
            raise ValueError(
                f"Near-zero variation: {model_name}, {adjustment}"
            )

        Z = (
            values - values.mean(axis=0)
        ) / sd

        rank = np.linalg.matrix_rank(Z)

        if rank != len(variables):
            raise ValueError(
                f"Predictor rank deficiency: {model_name}, {adjustment}"
            )

        C = np.corrcoef(Z, rowvar=False)

        corr = pd.DataFrame(
            C,
            index=variables,
            columns=variables
        )

        corr.to_csv(
            OUT /
            f"Step31B_Correlation_{model_name}_{adjustment}.csv"
        )

        inverse_C = np.linalg.inv(C)

        vif_values = np.diag(inverse_C)

        # Verify the matrix-based VIF against
        # individual auxiliary regressions.

        for j, variable in enumerate(variables):

            y = Z[:, j]

            others = np.delete(Z, j, axis=1)

            coefficients = np.linalg.lstsq(
                others,
                y,
                rcond=None
            )[0]

            errors = y - others @ coefficients

            r_squared = (
                1 -
                np.sum(errors ** 2) /
                np.sum(y ** 2)
            )

            vif_direct = 1 / (1 - r_squared)

            vif_matrix = float(vif_values[j])

            if not np.isclose(
                vif_direct,
                vif_matrix,
                atol=1e-7,
                rtol=1e-7
            ):
                raise ValueError(
                    f"VIF verification failed: {variable}"
                )

            vif_records.append({
                "Model": model_name,
                "Adjustment": adjustment,
                "Variable": variable,
                "VIF": vif_matrix,
                "Tolerance": 1 / vif_matrix,
                "Auxiliary_R_squared": r_squared,
                "VIF_direct": vif_direct,
                "Verification_difference":
                    abs(vif_direct - vif_matrix),
                "VIF_above_5": vif_matrix > 5,
                "VIF_above_10": vif_matrix > 10
            })

        eigenvalues = np.linalg.eigvalsh(C)[::-1]

        if eigenvalues.min() <= 0:
            raise ValueError(
                "Non-positive correlation eigenvalue."
            )

        condition_indices = np.sqrt(
            eigenvalues.max() / eigenvalues
        )

        for dimension, (value, index) in enumerate(
            zip(eigenvalues, condition_indices),
            start=1
        ):

            condition_records.append({
                "Model": model_name,
                "Adjustment": adjustment,
                "Dimension": dimension,
                "Eigenvalue": value,
                "Condition_index": index
            })

        local_pairs = []

        for i in range(len(variables)):

            for j in range(i + 1, len(variables)):

                record = {
                    "Model": model_name,
                    "Adjustment": adjustment,
                    "Variable_1": variables[i],
                    "Variable_2": variables[j],
                    "Correlation": C[i, j],
                    "Absolute_correlation": abs(C[i, j])
                }

                pair_records.append(record)
                local_pairs.append(record)

        strongest = max(
            local_pairs,
            key=lambda x: x["Absolute_correlation"]
        )

        summary_records.append({
            "Model": model_name,
            "Adjustment": adjustment,
            "N": len(data),
            "Predictors": len(variables),
            "Rank": rank,
            "Maximum_VIF": max(vif_values),
            "Mean_VIF": np.mean(vif_values),
            "Median_VIF": np.median(vif_values),
            "Minimum_tolerance":
                1 / max(vif_values),
            "VIF_above_5":
                int(np.sum(vif_values > 5)),
            "VIF_above_10":
                int(np.sum(vif_values > 10)),
            "Maximum_condition_index":
                max(condition_indices),
            "Maximum_abs_correlation":
                strongest["Absolute_correlation"],
            "Strongest_pair":
                strongest["Variable_1"] +
                " / " +
                strongest["Variable_2"]
        })

        print(
            adjustment,
            "| Max VIF:", round(max(vif_values), 4),
            "| Mean VIF:", round(np.mean(vif_values), 4),
            "| Max CI:", round(max(condition_indices), 4)
        )

vif = pd.DataFrame(vif_records)

conditions = pd.DataFrame(condition_records)

pairs = pd.DataFrame(pair_records)

summary = pd.DataFrame(summary_records)

vif.to_csv(
    OUT / "Step31B_All_VIF_Results.csv",
    index=False
)

conditions.to_csv(
    OUT / "Step31B_Condition_Indices.csv",
    index=False
)

pairs.to_csv(
    OUT / "Step31B_All_Correlation_Pairs.csv",
    index=False
)

summary.to_csv(
    OUT / "Step31B_Diagnostic_Summary.csv",
    index=False
)

# ----------------------------------------------------------
# 5. Main model diagnostics
# ----------------------------------------------------------

print("\n" + "=" * 100)
print("PRIMARY MODEL VIF COMPARISON")
print("=" * 100)

primary = vif[
    vif["Model"] == "M1_Primary"
].pivot(
    index="Variable",
    columns="Adjustment",
    values="VIF"
)

primary = primary[
    [
        "Pooled",
        "Country_FE",
        "Two_Way_FE",
        "Two_Way_FE_Trends"
    ]
]

print(primary.round(5).to_string())

primary.to_csv(
    OUT / "Step31B_Primary_VIF_Comparison.csv"
)

# ----------------------------------------------------------
# 6. Fully adjusted models
# ----------------------------------------------------------

print("\n" + "=" * 100)
print("FULLY ADJUSTED VIF AND TOLERANCE")
print("=" * 100)

strict = vif[
    vif["Adjustment"] == "Two_Way_FE_Trends"
].copy()

strict = strict.sort_values(
    ["Model", "VIF"],
    ascending=[True, False]
)

print(
    strict[
        [
            "Model",
            "Variable",
            "VIF",
            "Tolerance",
            "Auxiliary_R_squared"
        ]
    ].round(5).to_string(index=False)
)

strict.to_csv(
    OUT / "Step31B_Strict_Model_VIF.csv",
    index=False
)

# ----------------------------------------------------------
# 7. Reviewer-specific correlations
# ----------------------------------------------------------

print("\n" + "=" * 100)
print("REVIEWER-SPECIFIC ECONOMIC CORRELATIONS")
print("=" * 100)

economic_pairs = [
    ("ln_population", "urban_pct"),
    ("ln_gdp_pc", "gdp_growth"),
    ("ln_gdp_pc", "asinh_inflation"),
    ("gdp_growth", "asinh_inflation"),
    ("ln_gdp_pc", "urban_pct"),
    ("internet_users_pct", "ln_gdp_pc"),
    ("A2_Corrected", "internet_users_pct")
]

reviewer_records = []

for adjustment, frame in residualised.items():

    for a, b in economic_pairs:

        reviewer_records.append({
            "Adjustment": adjustment,
            "Variable_1": a,
            "Variable_2": b,
            "Correlation": frame[a].corr(frame[b])
        })

reviewer = pd.DataFrame(reviewer_records)

reviewer_table = reviewer.pivot(
    index=["Variable_1", "Variable_2"],
    columns="Adjustment",
    values="Correlation"
)

reviewer_table = reviewer_table[
    [
        "Pooled",
        "Country_FE",
        "Two_Way_FE",
        "Two_Way_FE_Trends"
    ]
]

print(reviewer_table.round(5).to_string())

reviewer_table.to_csv(
    OUT / "Step31B_Reviewer_Economic_Correlations.csv"
)

# ----------------------------------------------------------
# 8. Remaining variation
# ----------------------------------------------------------

print("\n" + "=" * 100)
print("REMAINING VARIATION AFTER FIXED EFFECTS AND TRENDS")
print("=" * 100)

remaining = variation[
    variation["Adjustment"] == "Two_Way_FE_Trends"
].copy()

print(
    remaining[
        [
            "Variable",
            "Original_SD",
            "Residual_SD",
            "Remaining_variance_pct"
        ]
    ].round(6).to_string(index=False)
)

remaining.to_csv(
    OUT / "Step31B_Strict_Remaining_Variation.csv",
    index=False
)

# ----------------------------------------------------------
# 9. Final diagnostic summary
# ----------------------------------------------------------

print("\n" + "=" * 100)
print("FINAL MULTICOLLINEARITY DIAGNOSTIC SUMMARY")
print("=" * 100)

print(
    summary[
        [
            "Model",
            "Adjustment",
            "Maximum_VIF",
            "Mean_VIF",
            "VIF_above_5",
            "VIF_above_10",
            "Maximum_condition_index",
            "Maximum_abs_correlation"
        ]
    ].round(5).to_string(index=False)
)

print("\nFINAL CHECKS")

print("Regression specifications:", len(specifications))
print("Adjustment specifications:", len(designs))
print("VIF calculations:", len(vif))

print(
    "Maximum VIF verification difference:",
    vif["Verification_difference"].max()
)

print(
    "Fully adjusted VIF above 5:",
    int(strict["VIF_above_5"].sum())
)

print(
    "Fully adjusted VIF above 10:",
    int(strict["VIF_above_10"].sum())
)

print(
    "Maximum fully adjusted VIF:",
    strict["VIF"].max()
)

print(
    "Maximum fully adjusted condition index:",
    summary.loc[
        summary["Adjustment"] == "Two_Way_FE_Trends",
        "Maximum_condition_index"
    ].max()
)

print("\nAll predictor rank checks: PASS")
print("Independent VIF reproduction: PASS")

print(
    "Saved CSV files:",
    len(list(OUT.glob("*.csv")))
)

print("Results saved:", OUT)

print("=" * 90)
print("STEP 31B COMPLETED")
print("=" * 90)
