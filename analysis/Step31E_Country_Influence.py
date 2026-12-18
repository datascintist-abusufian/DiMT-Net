from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t

REV = Path(
    r"E:\Haque-Dissertation\DiMT-Net_Journal_Revision"
)

SOURCE = (
    REV / "13_Source_Code" /
    "Step31B_Multicollinearity.py"
)

OUT = (
    REV / "03_Econometric_Analysis" /
    "Step31E_Country_Influence"
)

OUT.mkdir(parents=True, exist_ok=True)

print("=" * 95)
print("STEP 31E: LEAVE-ONE-COUNTRY-OUT INFLUENCE ANALYSIS")
print("=" * 95)

# ----------------------------------------------------------
# 1. Recover verified regression sample
# ----------------------------------------------------------

source = SOURCE.read_text(encoding="utf-8-sig")

marker = "orthogonal_bases = {}"

if source.count(marker) != 1:
    raise RuntimeError("Step31B setup extraction failed.")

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

data = data.sort_values(
    ["iso3", "year"]
).reset_index(drop=True)

if (
    len(data),
    data["iso3"].nunique(),
    data["year"].nunique()
) != (3955, 170, 25):
    raise ValueError("Primary sample mismatch.")

if data.duplicated(["iso3", "year"]).any():
    raise ValueError("Duplicated country-year observations.")

countries = sorted(data["iso3"].unique())

years = sorted(data["year"].unique())

print("\nORIGINAL SAMPLE")
print("Observations:", len(data))
print("Countries:", len(countries))
print("Years:", len(years))
print("Exposure:", exposure)
print("Expected exclusion models:", len(countries)*3)

# ----------------------------------------------------------
# 2. Identify high-leverage observations from Step31D
# ----------------------------------------------------------

residual_file = (
    REV / "03_Econometric_Analysis" /
    "Step31D_Residual_Diagnostics" /
    "Step31D_All_Residuals.csv"
)

residuals = pd.read_csv(residual_file)

high_leverage = residuals.loc[
    residuals["Leverage"] >= 1 - 1e-10,
    ["iso3", "year", "Leverage"]
].drop_duplicates(
    subset=["iso3", "year"]
)

coverage = data.groupby(
    "iso3",
    as_index=False
).agg(
    Observations=("year", "size"),
    First_year=("year", "min"),
    Last_year=("year", "max")
)

high_leverage = high_leverage.merge(
    coverage,
    on="iso3",
    how="left"
)

high_leverage.to_csv(
    OUT / "Step31E_High_Leverage_Observations.csv",
    index=False
)

coverage.to_csv(
    OUT / "Step31E_Country_Coverage.csv",
    index=False
)

print("\nOBSERVATIONS WITH UNIT LEVERAGE")

print(
    high_leverage.to_string(index=False)
)

print("\nCOUNTRIES WITH FEWER THAN TEN OBSERVATIONS")

print(
    coverage[
        coverage["Observations"] < 10
    ].to_string(index=False)
)

# ----------------------------------------------------------
# 3. Construct equivalent regression design
#
# Remove each country's intercept and linear trend.
# Omit two year indicators because the common intercept
# and common linear trend have already been absorbed.
# ----------------------------------------------------------

predictors = [exposure] + controls

year_dummies = pd.get_dummies(
    data["year"],
    dtype=float
).reindex(
    columns=years,
    fill_value=0
)

year_dummies = year_dummies.iloc[:, 2:]

X_raw = np.column_stack([
    data[predictors].to_numpy(dtype=float),
    year_dummies.to_numpy(dtype=float)
])

Y_raw = data[outcomes].to_numpy(dtype=float)

Z_raw = np.column_stack([X_raw, Y_raw])

Z_within = np.empty_like(Z_raw)

country_rank = {}

for iso, group in data.groupby("iso3"):

    idx = group.index.to_numpy()

    local_year = group["year"].to_numpy(dtype=float)

    local_year = local_year - local_year.mean()

    D = np.column_stack([
        np.ones(len(group)),
        local_year
    ])

    local_rank = np.linalg.matrix_rank(D)

    country_rank[iso] = local_rank

    local_coef = np.linalg.lstsq(
        D,
        Z_raw[idx],
        rcond=None
    )[0]

    Z_within[idx] = (
        Z_raw[idx] - D @ local_coef
    )

X = Z_within[:, :X_raw.shape[1]]

Y = Z_within[:, X_raw.shape[1]:]

codes = data["iso3"].to_numpy()

year_values = data["year"].to_numpy()

if not np.isfinite(Z_within).all():
    raise ValueError("Non-finite transformed values.")

print("\nWITHIN-COUNTRY DETRENDING")
print("Transformed X shape:", X.shape)
print("Transformed Y shape:", Y.shape)
print("Transformed predictor rank:", np.linalg.matrix_rank(X))
print("Absorbed country parameters:", sum(country_rank.values()))

# ----------------------------------------------------------
# 4. Exact two-way clustered exposure variance
# ----------------------------------------------------------

def clustered_variance(score, groups, n, k):

    group_index, inverse = np.unique(
        groups,
        return_inverse=True
    )

    G = len(group_index)

    sums = np.bincount(
        inverse,
        weights=score
    )

    correction = (
        G / (G - 1)
    ) * (
        (n - 1) / (n - k)
    )

    return correction * np.dot(sums, sums)


def estimate(mask):

    x = X[mask]
    y = Y[mask]

    country = codes[mask]
    year = year_values[mask]

    retained = np.unique(country)

    n = len(x)

    n_country = len(retained)
    n_year = len(np.unique(year))

    if n_year != 25:
        raise ValueError("Year coverage changed.")

    rank = np.linalg.matrix_rank(x)

    if rank != x.shape[1]:
        raise ValueError(
            "Transformed predictor rank deficiency."
        )

    absorbed = sum(
        country_rank[c] for c in retained
    )

    k = rank + absorbed

    # Stable QR estimation of all three outcomes.

    Q, R = np.linalg.qr(
        x,
        mode="reduced"
    )

    coefficients = np.linalg.solve(
        R,
        Q.T @ y
    )

    residual = y - x @ coefficients

    e1 = np.zeros(R.shape[0])
    e1[0] = 1.0

    influence_weight = Q @ np.linalg.solve(
        R.T,
        e1
    )

    degrees = min(
        n_country,
        n_year
    ) - 1

    critical = t.ppf(0.975, degrees)

    output = []

    for j, outcome in enumerate(outcomes):

        beta = float(coefficients[0, j])

        score = (
            influence_weight * residual[:, j]
        )

        country_var = clustered_variance(
            score, country, n, k
        )

        year_var = clustered_variance(
            score, year, n, k
        )

        # Every country-year key is unique.

        intersection_var = (
            n / (n - k)
        ) * np.dot(score, score)

        variance = (
            country_var +
            year_var -
            intersection_var
        )

        if not np.isfinite(variance) or variance <= 0:
            raise ValueError(
                f"Invalid clustered variance: {outcome}"
            )

        se = np.sqrt(variance)

        p_value = 2 * t.sf(
            abs(beta / se),
            degrees
        )

        y_original = Y_raw[mask, j]

        total_ss = np.sum(
            (y_original - y_original.mean()) ** 2
        )

        residual_ss = np.sum(
            residual[:, j] ** 2
        )

        r_squared = 1 - residual_ss / total_ss

        output.append({
            "Outcome": outcome,
            "N": n,
            "Countries": n_country,
            "Years": n_year,
            "Design_rank": k,
            "Coefficient": beta,
            "TwoWay_SE": se,
            "CI95_lower": beta - critical * se,
            "CI95_upper": beta + critical * se,
            "p_value": p_value,
            "R_squared": r_squared,
            "Inference_df": degrees
        })

    return output

# ----------------------------------------------------------
# 5. Reproduce primary regression
# ----------------------------------------------------------

baseline = pd.DataFrame(
    estimate(
        np.ones(len(data), dtype=bool)
    )
)

references = {
    "polar_political": (0.295754, 0.086270),
    "polar_society": (0.407460, 0.090713),
    "party_hate_speech": (0.281113, 0.078547)
}

print("\n" + "=" * 90)
print("PRIMARY REGRESSION REPRODUCTION")
print("=" * 90)

for _, row in baseline.iterrows():

    outcome = row["Outcome"]

    ref_beta, ref_se = references[outcome]

    passed = (
        abs(row["Coefficient"] - ref_beta) < 1e-6
        and abs(row["TwoWay_SE"] - ref_se) < 1e-6
        and row["Design_rank"] == 372
    )

    print(
        outcome,
        "| Beta:", round(row["Coefficient"], 7),
        "| SE:", round(row["TwoWay_SE"], 7),
        "|", "PASS" if passed else "CHECK"
    )

    if not passed:
        raise ValueError(
            f"Primary model reproduction failed: {outcome}"
        )

baseline.to_csv(
    OUT / "Step31E_Primary_Reproduction.csv",
    index=False
)

beta_map = baseline.set_index(
    "Outcome"
)["Coefficient"].to_dict()

se_map = baseline.set_index(
    "Outcome"
)["TwoWay_SE"].to_dict()

# ----------------------------------------------------------
# 6. Leave-one-country-out analysis
# ----------------------------------------------------------

records = []

print("\nRUNNING COUNTRY EXCLUSIONS")

for i, iso in enumerate(countries, start=1):

    mask = codes != iso

    excluded_n = int((~mask).sum())

    estimates = estimate(mask)

    for entry in estimates:

        outcome = entry["Outcome"]

        reference_beta = beta_map[outcome]

        difference = (
            entry["Coefficient"] -
            reference_beta
        )

        entry.update({
            "Excluded_ISO3": iso,
            "Excluded_observations": excluded_n,
            "Primary_beta": reference_beta,
            "Primary_SE": se_map[outcome],
            "Beta_difference": difference,
            "Beta_change_pct":
                100 * difference / reference_beta,
            "Absolute_change_pct":
                abs(100 * difference / reference_beta),
            "Change_in_primary_SE_units":
                difference / se_map[outcome],
            "Positive": entry["Coefficient"] > 0,
            "Significant": entry["p_value"] < 0.05
        })

        records.append(entry)

    if i % 10 == 0 or i == len(countries):

        print(
            f"Completed {i}/{len(countries)} countries",
            f"| Regression estimates: {len(records)}"
        )

        pd.DataFrame(records).to_csv(
            OUT / "Step31E_Progress.csv",
            index=False
        )

results = pd.DataFrame(records)

if len(results) != 510:
    raise ValueError("Expected 510 exclusion estimates.")

if results.duplicated(
    ["Excluded_ISO3", "Outcome"]
).any():
    raise ValueError("Duplicate country exclusions.")

if not (results["Countries"] == 169).all():
    raise ValueError("Country count mismatch.")

results.to_csv(
    OUT / "Step31E_All_Country_Exclusions.csv",
    index=False
)

# ----------------------------------------------------------
# 7. Influence summary
# ----------------------------------------------------------

summary = results.groupby(
    "Outcome",
    as_index=False
).agg(
    Exclusions=("Excluded_ISO3", "size"),
    Primary_beta=("Primary_beta", "first"),
    Minimum_beta=("Coefficient", "min"),
    Maximum_beta=("Coefficient", "max"),
    Mean_beta=("Coefficient", "mean"),
    SD_beta=("Coefficient", "std"),
    Minimum_SE=("TwoWay_SE", "min"),
    Maximum_SE=("TwoWay_SE", "max"),
    Maximum_p=("p_value", "max"),
    Maximum_change_pct=("Absolute_change_pct", "max"),
    Positive=("Positive", "sum"),
    Significant=("Significant", "sum")
)

summary.to_csv(
    OUT / "Step31E_Country_Influence_Summary.csv",
    index=False
)

top = results.sort_values(
    ["Outcome", "Absolute_change_pct"],
    ascending=[True, False]
).groupby(
    "Outcome",
    group_keys=False
).head(10)

top.to_csv(
    OUT / "Step31E_Top_Influential_Countries.csv",
    index=False
)

print("\n" + "=" * 110)
print("LEAVE-ONE-COUNTRY-OUT SUMMARY")
print("=" * 110)

print(summary.round(7).to_string(index=False))

print("\n" + "=" * 110)
print("TEN MOST INFLUENTIAL COUNTRIES PER OUTCOME")
print("=" * 110)

print(
    top[
        [
            "Outcome",
            "Excluded_ISO3",
            "Excluded_observations",
            "Coefficient",
            "TwoWay_SE",
            "p_value",
            "Beta_change_pct",
            "Change_in_primary_SE_units"
        ]
    ].round(6).to_string(index=False)
)

# ----------------------------------------------------------
# 8. Descriptive sensitivity thresholds
# ----------------------------------------------------------

threshold_records = []

for outcome, group in results.groupby("Outcome"):

    for threshold in [1, 2, 5, 10, 15, 20]:

        count = int(
            (group["Absolute_change_pct"] > threshold).sum()
        )

        threshold_records.append({
            "Outcome": outcome,
            "Threshold_pct": threshold,
            "Countries_above_threshold": count,
            "Percentage_of_countries":
                100 * count / len(group)
        })

thresholds = pd.DataFrame(threshold_records)

thresholds.to_csv(
    OUT / "Step31E_Influence_Thresholds.csv",
    index=False
)

print("\nINFLUENCE THRESHOLDS")

print(
    thresholds.round(4).to_string(index=False)
)

print("\n" + "=" * 90)
print("FINAL SUMMARY")
print("=" * 90)

print("Primary regressions reproduced: 3 / 3")
print("Country exclusions:", len(countries))
print("Regression estimates:", len(results))

print(
    "Positive coefficients:",
    int(results["Positive"].sum()),
    "/ 510"
)

print(
    "Nominally significant coefficients:",
    int(results["Significant"].sum()),
    "/ 510"
)

print(
    "Maximum absolute coefficient change (%):",
    results["Absolute_change_pct"].max()
)

print(
    "Maximum absolute change in primary SE units:",
    results["Change_in_primary_SE_units"].abs().max()
)

print(
    "Maximum p-value:",
    results["p_value"].max()
)

print(
    "Unit-leverage observations:",
    len(high_leverage)
)

print("Original estimation sample preserved: YES")
print("Results saved:", OUT)

print("=" * 90)
print("STEP 31E COMPLETED")
print("=" * 90)
