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

df = pd.read_csv(BASE / "analysis_outputs" / "panel_analysis_sample_2000_2024.csv", low_memory=False)
sample = pd.read_csv(REV / "03_Econometric_Analysis" / "Step09_Primary_Estimation_Sample.csv")
indices = pd.read_csv(REV / "02_Index_Validation" / "Step16_Alternative_Indices.csv")
data = sample.merge(df, on=["iso3", "year"], how="left", validate="one_to_one")
data = data.merge(indices[["iso3", "year", "A2_Corrected"]], on=["iso3", "year"], how="left", validate="one_to_one")
data["ln_gdp_pc"] = np.log(data["gdp_pc_const"])
data["ln_population"] = np.log(data["population"])
data["asinh_inflation"] = np.arcsinh(data["inflation"])

outcomes = {"polar_political": "Political", "polar_society": "Societal", "party_hate_speech": "Hate speech"}
exposure = "A2_Corrected"
predictors = [exposure, "internet_users_pct", "ln_gdp_pc", "gdp_growth", "ln_population",
              "urban_pct", "asinh_inflation", "v2x_polyarchy", "v2x_corr"]
if (len(data), data["iso3"].nunique(), data["year"].nunique()) != (3955, 170, 25):
    raise ValueError("Primary sample mismatch.")
regions = {1: "Eastern Europe and Central Asia", 2: "Latin America and the Caribbean",
           3: "Middle East and North Africa", 4: "Sub-Saharan Africa",
           5: "Western Europe and North America", 6: "Asia and the Pacific"}

def fit(sub, outcome):
    sub = sub.sort_values(["iso3", "year"]).reset_index(drop=True)
    sub = sub.assign(yc=sub["year"] - sub["year"].min())
    c = pd.get_dummies(sub["iso3"], prefix="c", drop_first=True, dtype=float)
    y = pd.get_dummies(sub["year"], prefix="y", drop_first=True, dtype=float)
    tr = c.mul(sub["yc"], axis=0); tr.columns = ["tr_" + k for k in c.columns]
    X = sm.add_constant(pd.concat([sub[predictors].astype(float), c, y, tr], axis=1), has_constant="add")
    rank = np.linalg.matrix_rank(X.to_numpy())
    m = sm.OLS(sub[outcome], X).fit()
    g1 = pd.Categorical(sub["iso3"]).codes.astype(int); g2 = pd.Categorical(sub["year"]).codes.astype(int)
    cov, _, _ = cov_cluster_2groups(m, g1, g2, use_correction=True)
    dft = min(len(np.unique(g1)), len(np.unique(g2))) - 1
    p = X.columns.get_loc(exposure); b = m.params[exposure]; se = np.sqrt(cov[p, p]); cr = t.ppf(0.975, dft)
    return {"N": len(sub), "Countries": sub["iso3"].nunique(), "Rank": rank, "Columns": X.shape[1],
            "Coefficient": b, "SE": se, "CI_lower": b - cr * se, "CI_upper": b + cr * se,
            "p_value": 2 * t.sf(abs(b / se), dft)}

samples = [("Full 2000-2024", data), ("2005-2024", data[data["year"] >= 2005]),
           ("2010-2024", data[data["year"] >= 2010])]
for code in sorted(data["vdem_region6"].dropna().unique()):
    samples.append(("Excl. " + regions.get(int(code), str(code)), data[data["vdem_region6"] != code]))

rows = []
for label, sub in samples:
    for o, ol in outcomes.items():
        r = fit(sub, o); r.update({"Sample": label, "Outcome": ol}); rows.append(r)
res = pd.DataFrame(rows)
rob = res[res["Sample"] != "Full 2000-2024"].copy()
rob["Holm_p"] = multipletests(rob["p_value"], method="holm")[1]
res = res.merge(rob[["Sample", "Outcome", "Holm_p"]], on=["Sample", "Outcome"], how="left")
res.to_csv(OUT / "Step36_Subperiod_Region_Robustness.csv", index=False)
pd.set_option("display.width", 200)
print(res[["Sample", "Outcome", "N", "Countries", "Rank", "Columns", "Coefficient", "SE",
           "CI_lower", "CI_upper", "p_value", "Holm_p"]].round(4).to_string(index=False))
