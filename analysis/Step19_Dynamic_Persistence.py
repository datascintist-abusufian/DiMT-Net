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

samples = pd.read_csv(
    OUT / "Step18_Estimation_Samples.csv"
)

reference = pd.read_csv(
    OUT / "Step18_Bidirectional_Regression_Results.csv"
)

df = df.merge(
    indices[["iso3", "year", "A2_Corrected"]],
    on=["iso3", "year"],
    how="left",
    validate="one_to_one"
)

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

df = df[["iso3", "year"] + variables].copy()

print("=" * 85)
print("STEP 19: DYNAMIC PANEL AND OUTCOME PERSISTENCE")
print("=" * 85)

results = []
all_estimates = []
diagnostics = []

for lag in [1, 2]:

    keys = samples[
        samples["Lag"] == lag
    ][["iso3", "year", "source_year"]].copy()

    if not (
        keys["year"] - keys["source_year"] == lag
    ).all():
        raise ValueError("Source year mismatch.")

    data = keys.merge(
        df,
        on=["iso3", "year"],
        how="left",
        validate="one_to_one"
    )

    previous = df.rename(
        columns={
            "year": "source_year",
            **{v: f"L{lag}_{v}" for v in variables}
        }
    )

    data = data.merge(
        previous,
        on=["iso3", "source_year"],
        how="left",
        validate="one_to_one"
    )

    data = data.sort_values(
        ["iso3", "year"]
    ).reset_index(drop=True)

    lag_controls = [
        f"L{lag}_{v}" for v in controls
    ]

    required = (
        [platform] + outcomes +
        [f"L{lag}_{platform}"] +
        [f"L{lag}_{v}" for v in outcomes] +
        lag_controls
    )

    if not np.isfinite(data[required].to_numpy()).all():
        raise ValueError("Invalid model values.")

    expected_n = {1: 3801, 2: 3647}[lag]

    if len(data) != expected_n:
        raise ValueError("Step 18 sample mismatch.")

    print("\n" + "=" * 75)
    print("LAG:", lag)
    print("Observations:", len(data))
    print("Countries:", data["iso3"].nunique())
    print("Years:", data["year"].nunique())
    print("Step 18 sample matching: PASS")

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

    def fit_model(target, predictors):

        X = pd.concat(
            [
                data[predictors].astype(float),
                country,
                year,
                trends
            ],
            axis=1
        )

        X = sm.add_constant(X, has_constant="add")

        model = sm.OLS(data[target], X).fit()

        deficiency = X.shape[1] - model.model.rank

        if deficiency != 0:
            raise ValueError(
                f"Rank deficiency for {target}"
            )

        cov, _, _ = cov_cluster_2groups(
            model, g1, g2, use_correction=True
        )

        return model, cov, X

    def extract(model, cov, X, variable):

        pos = X.columns.get_loc(variable)
        beta = model.params[variable]
        variance = cov[pos, pos]

        if not np.isfinite(variance) or variance <= 0:
            raise ValueError(
                f"Invalid covariance for {variable}"
            )

        se = np.sqrt(variance)
        p = 2 * t.sf(abs(beta / se), df_t)

        return {
            "beta": beta,
            "SE": se,
            "CI_lower": beta - critical * se,
            "CI_upper": beta + critical * se,
            "p": p
        }

    for outcome in outcomes:

        specifications = [
            (
                "Forward",
                f"L{lag}_{platform}",
                f"L{lag}_{outcome}",
                outcome
            ),
            (
                "Reverse",
                f"L{lag}_{outcome}",
                f"L{lag}_{platform}",
                platform
            )
        ]

        for direction, predictor, own_lag, target in specifications:

            print("Running:", direction, outcome)

            ref = reference[
                (reference["Political_outcome"] == outcome) &
                (reference["Direction"] == direction) &
                (reference["Lag_years"] == lag)
            ]

            if len(ref) != 1:
                raise ValueError("Reference row mismatch.")

            ref = ref.iloc[0]

            base_vars = [predictor] + lag_controls

            base_model, base_cov, base_X = fit_model(
                target, base_vars
            )

            base_est = extract(
                base_model, base_cov, base_X, predictor
            )

            if not np.isclose(
                base_est["beta"],
                ref["Coefficient"],
                atol=1e-8,
                rtol=0
            ):
                raise ValueError(
                    "Step 18 coefficient reproduction failed."
                )

            if not np.isclose(
                base_est["SE"],
                ref["TwoWay_SE"],
                atol=1e-8,
                rtol=0
            ):
                raise ValueError(
                    "Step 18 SE reproduction failed."
                )

            dynamic_vars = [
                predictor, own_lag
            ] + lag_controls

            model, cov, X = fit_model(
                target, dynamic_vars
            )

            effect = extract(
                model, cov, X, predictor
            )

            persistence = extract(
                model, cov, X, own_lag
            )

            scale = (
                data[predictor].std(ddof=1) /
                data[target].std(ddof=1)
            )

            results.append({
                "Outcome": outcome,
                "Direction": direction,
                "Lag_years": lag,
                "N": len(data),
                "Countries": data["iso3"].nunique(),
                "Years": data["year"].nunique(),
                "Predictor": predictor,
                "Target": target,
                "Own_lag": own_lag,
                "Step18_beta": base_est["beta"],
                "Step18_p": base_est["p"],
                "Dynamic_beta": effect["beta"],
                "Dynamic_SE": effect["SE"],
                "CI95_lower": effect["CI_lower"],
                "CI95_upper": effect["CI_upper"],
                "Dynamic_p": effect["p"],
                "Standardised_beta": effect["beta"] * scale,
                "Persistence_beta": persistence["beta"],
                "Persistence_SE": persistence["SE"],
                "Persistence_CI_lower": persistence["CI_lower"],
                "Persistence_CI_upper": persistence["CI_upper"],
                "Persistence_p": persistence["p"],
                "Coefficient_change":
                    effect["beta"] - base_est["beta"],
                "Step18_R_squared": base_model.rsquared,
                "Dynamic_R_squared": model.rsquared,
                "Delta_R_squared":
                    model.rsquared - base_model.rsquared,
                "Adjusted_R_squared": model.rsquared_adj,
                "Inference_df": df_t,
                "Rank_deficiency":
                    X.shape[1] - model.model.rank
            })

            for variable in dynamic_vars:

                position = X.columns.get_loc(variable)
                variance = cov[position, position]

                se = (
                    np.sqrt(variance)
                    if np.isfinite(variance) and variance > 0
                    else np.nan
                )

                beta = model.params[variable]

                all_estimates.append({
                    "Outcome": outcome,
                    "Direction": direction,
                    "Lag": lag,
                    "Variable": variable,
                    "Coefficient": beta,
                    "TwoWay_SE": se,
                    "CI95_lower": beta - critical * se,
                    "CI95_upper": beta + critical * se,
                    "p_value": 2 * t.sf(abs(beta / se), df_t)
                })

            diagnostics.append({
                "Outcome": outcome,
                "Direction": direction,
                "Lag": lag,
                "N": len(data),
                "Matrix_columns": X.shape[1],
                "Matrix_rank": model.model.rank,
                "Rank_deficiency":
                    X.shape[1] - model.model.rank,
                "Step18_reproduced": True
            })

results = pd.DataFrame(results)

for method, label in [
    ("holm", "Holm"),
    ("fdr_bh", "BH"),
    ("bonferroni", "Bonferroni")
]:

    results[f"Dynamic_{label}_p"] = multipletests(
        results["Dynamic_p"],
        method=method
    )[1]

    results[f"Persistence_{label}_p"] = multipletests(
        results["Persistence_p"],
        method=method
    )[1]

results.to_csv(
    OUT / "Step19_Dynamic_Persistence_Results.csv",
    index=False
)

pd.DataFrame(all_estimates).to_csv(
    OUT / "Step19_All_Dynamic_Coefficients.csv",
    index=False
)

pd.DataFrame(diagnostics).to_csv(
    OUT / "Step19_Dynamic_Diagnostics.csv",
    index=False
)

print("\n" + "=" * 85)
print("FORWARD MODELS AFTER PERSISTENCE ADJUSTMENT")
print("=" * 85)

columns = [
    "Outcome",
    "Lag_years",
    "Step18_beta",
    "Dynamic_beta",
    "Dynamic_SE",
    "CI95_lower",
    "CI95_upper",
    "Dynamic_p",
    "Dynamic_Holm_p"
]

print(
    results[
        results["Direction"] == "Forward"
    ][columns].round(7).to_string(index=False)
)

print("\n" + "=" * 85)
print("REVERSE MODELS AFTER PERSISTENCE ADJUSTMENT")
print("=" * 85)

print(
    results[
        results["Direction"] == "Reverse"
    ][columns].round(7).to_string(index=False)
)

print("\nOUTCOME PERSISTENCE ESTIMATES\n")

print(results[[
    "Outcome",
    "Direction",
    "Lag_years",
    "Persistence_beta",
    "Persistence_SE",
    "Persistence_p",
    "Persistence_Holm_p"
]].round(7).to_string(index=False))

print("\nMODEL FIT COMPARISON\n")

print(results[[
    "Outcome",
    "Direction",
    "Lag_years",
    "Step18_R_squared",
    "Dynamic_R_squared",
    "Delta_R_squared"
]].round(7).to_string(index=False))

print("\nSUMMARY")

print("Step 18 reproduction: PASS")
print("Dynamic models completed:", len(results))

for direction in ["Forward", "Reverse"]:

    temp = results[
        results["Direction"] == direction
    ]

    print(
        direction,
        "| Positive:",
        (temp["Dynamic_beta"] > 0).sum(),
        "/ 6",
        "| Nominally significant:",
        (temp["Dynamic_p"] < 0.05).sum(),
        "/ 6",
        "| Holm significant:",
        (temp["Dynamic_Holm_p"] < 0.05).sum(),
        "/ 6"
    )

print(
    "Holm-significant persistence coefficients:",
    (results["Persistence_Holm_p"] < 0.05).sum(),
    "/ 12"
)

print(
    "Maximum rank deficiency:",
    results["Rank_deficiency"].max()
)

print("\nResults saved:", OUT)

print("=" * 85)
print("STEP 19 COMPLETED")
print("=" * 85)
