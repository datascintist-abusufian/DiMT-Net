import numpy as np
import pandas as pd
import statsmodels.api as sm

from pathlib import Path
from scipy.stats import t
from sklearn.decomposition import PCA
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

reference = pd.read_csv(
    OUT / "Step14_Index_Sensitivity_Regression.csv"
)

components = [
    "online_media_use",
    "sm_campaign_use",
    "sm_mobilisation_public"
]

if len(df) != 4457 or not df["year"].between(2000, 2024).all():
    raise ValueError("Unexpected analytical period.")

if df[components].isna().any().any():
    raise ValueError("Missing platform components.")

Z = (
    (df[components] - df[components].mean())
    / df[components].std(ddof=1)
)

df["A2_Corrected"] = Z.mean(axis=1)

df["A4_No_Online"] = Z[
    ["sm_campaign_use", "sm_mobilisation_public"]
].mean(axis=1)

df["A5_No_Campaign"] = Z[
    ["online_media_use", "sm_mobilisation_public"]
].mean(axis=1)

df["A6_No_Mobilisation"] = Z[
    ["online_media_use", "sm_campaign_use"]
].mean(axis=1)

# Principal component analysis
pca = PCA(
    n_components=3,
    svd_solver="full"
)

scores = pca.fit_transform(Z)

weights = pca.components_.copy()

# Orient PC1 consistently with the original construct
if np.corrcoef(
    scores[:, 0],
    df["A2_Corrected"]
)[0, 1] < 0:

    scores[:, 0] *= -1
    weights[0, :] *= -1

df["A7_PCA"] = scores[:, 0]

indices = [
    "A2_Corrected",
    "A4_No_Online",
    "A5_No_Campaign",
    "A6_No_Mobilisation",
    "A7_PCA"
]

print("=" * 80)
print("STEP 16: PCA AND LEAVE-ONE-COMPONENT-OUT VALIDATION")
print("=" * 80)

pca_summary = pd.DataFrame({
    "Component": ["PC1", "PC2", "PC3"],
    "Eigenvalue": pca.explained_variance_,
    "Explained_variance_pct":
        pca.explained_variance_ratio_ * 100,
    "Cumulative_variance_pct":
        np.cumsum(pca.explained_variance_ratio_) * 100
})

print("\nPCA EXPLAINED VARIANCE\n")
print(pca_summary.round(6).to_string(index=False))

pca_summary.to_csv(
    OUT / "Step16_PCA_Explained_Variance.csv",
    index=False
)

loadings = pd.DataFrame({
    "Variable": components,
    "PC1_weight": weights[0],
    "PC1_loading":
        weights[0] * np.sqrt(pca.explained_variance_[0]),
    "PC2_loading":
        weights[1] * np.sqrt(pca.explained_variance_[1]),
    "PC3_loading":
        weights[2] * np.sqrt(pca.explained_variance_[2])
})

print("\nPCA WEIGHTS AND LOADINGS\n")
print(loadings.round(6).to_string(index=False))

loadings.to_csv(
    OUT / "Step16_PCA_Component_Loadings.csv",
    index=False
)

df[
    ["iso3", "year"] + indices
].to_csv(
    OUT / "Step16_Alternative_Indices.csv",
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
    raise ValueError("Sample mismatch.")

if not np.isfinite(
    data[indices + controls + outcomes].to_numpy()
).all():
    raise ValueError("Invalid model values.")

print("\nREGRESSION SAMPLE")
print("Observations:", len(data))
print("Countries:", data["iso3"].nunique())
print("Years:", data["year"].nunique())

corr = data[indices].corr()

print("\nALTERNATIVE INDEX CORRELATIONS\n")
print(corr.round(6).to_string())

corr.to_csv(
    OUT / "Step16_Alternative_Index_Correlations.csv"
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

        scale = exposure_sd / outcome_sd

        if index in ["A2_Corrected", "A4_No_Online"]:

            ref_name = (
                "A4_Political"
                if index == "A4_No_Online"
                else "A2_Corrected"
            )

            ref = reference[
                (reference["Index"] == ref_name) &
                (reference["Outcome"] == outcome)
            ].iloc[0]

            if not np.isclose(
                beta, ref["Coefficient"],
                atol=1e-8, rtol=0
            ):
                raise ValueError("Step 14 beta mismatch.")

            if not np.isclose(
                se, ref["TwoWay_SE"],
                atol=1e-8, rtol=0
            ):
                raise ValueError("Step 14 SE mismatch.")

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
            "Standardised_beta": beta * scale,
            "Std_CI95_lower":
                (beta - critical * se) * scale,
            "Std_CI95_upper":
                (beta + critical * se) * scale,
            "R_squared": model.rsquared,
            "Adjusted_R_squared": model.rsquared_adj,
            "Rank_deficiency": deficiency
        })

results = pd.DataFrame(results)

results["Holm_p_15"] = multipletests(
    results["p_value"],
    method="holm"
)[1]

results["BH_FDR_p_15"] = multipletests(
    results["p_value"],
    method="fdr_bh"
)[1]

results["Bonferroni_p_15"] = multipletests(
    results["p_value"],
    method="bonferroni"
)[1]

results.to_csv(
    OUT / "Step16_PCA_LOCO_Regression_Results.csv",
    index=False
)

print("\n" + "=" * 80)
print("PCA AND LEAVE-ONE-OUT REGRESSION RESULTS")
print("=" * 80)

print(results[[
    "Index",
    "Outcome",
    "Coefficient",
    "TwoWay_SE",
    "CI95_lower",
    "CI95_upper",
    "p_value",
    "Holm_p_15"
]].round(7).to_string(index=False))

print("\nSTANDARDISED COEFFICIENTS\n")

comparison = results.pivot(
    index="Index",
    columns="Outcome",
    values="Standardised_beta"
)

print(comparison.round(6).to_string())

comparison.to_csv(
    OUT / "Step16_Standardised_Effect_Comparison.csv"
)

print("\nSUMMARY")

print("Step 14 reproduction: PASS")

print(
    "PC1 explained variance (%):",
    round(pca.explained_variance_ratio_[0] * 100, 4)
)

print("Models completed:", len(results))

print(
    "Positive coefficients:",
    (results["Coefficient"] > 0).sum(), "/ 15"
)

print(
    "Nominally significant:",
    (results["p_value"] < 0.05).sum(), "/ 15"
)

print(
    "Holm significant:",
    (results["Holm_p_15"] < 0.05).sum(), "/ 15"
)

print(
    "BH-FDR significant:",
    (results["BH_FDR_p_15"] < 0.05).sum(), "/ 15"
)

print(
    "Bonferroni significant:",
    (results["Bonferroni_p_15"] < 0.05).sum(), "/ 15"
)

print(
    "Maximum rank deficiency:",
    results["Rank_deficiency"].max()
)

print("\nResults saved:", OUT)
print("=" * 80)
print("STEP 16 COMPLETED")
print("=" * 80)
