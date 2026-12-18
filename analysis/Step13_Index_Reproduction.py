import numpy as np
import pandas as pd
from pathlib import Path

BASE = Path(r"E:\Haque-Dissertation")
REV = BASE / "DiMT-Net_Journal_Revision"
OUT = REV / "02_Index_Validation"

full = pd.read_csv(
    BASE / "panel_ai_platforms_2000_2025_CLEAN.csv",
    low_memory=False
)

analysis = pd.read_csv(
    BASE / "analysis_outputs" /
    "panel_analysis_sample_2000_2024.csv",
    low_memory=False
)

sample = pd.read_csv(
    REV / "03_Econometric_Analysis" /
    "Step09_Primary_Estimation_Sample.csv"
)

strict = sample.merge(
    analysis,
    on=["iso3", "year"],
    how="left",
    validate="one_to_one",
    indicator=True
)

if not strict["_merge"].eq("both").all():
    raise ValueError("Strict sample matching failed.")

strict = strict.drop(columns="_merge")

components = [
    "online_media_use",
    "sm_campaign_use",
    "sm_mobilisation_public"
]

index = "platform_intensity_idx"

print("=" * 75)
print("STEP 13: ORIGINAL PLATFORM INDEX REPRODUCTION")
print("=" * 75)

print("\nDATASET COVERAGE")

for name, data in [
    ("Original", full),
    ("Analytical", analysis),
    ("Strict", strict)
]:
    print(
        name,
        "| Rows:", len(data),
        "| Countries:", data["iso3"].nunique(),
        "| Years:", data["year"].min(),
        "-", data["year"].max()
    )

    if data.duplicated(["iso3", "year"]).any():
        raise ValueError(f"Duplicate country-year keys: {name}")

print("\nVARIABLE DIRECTION VERIFICATION")

mapping = {
    "polar_political": ("v2cacamps", 1),
    "polar_society": ("v2smpolsoc", -1),
    "party_hate_speech": ("v2smpolhate", -1),
    "online_media_use": ("v2smonex", 1),
    "sm_campaign_use": ("v2smcamp", 1),
    "sm_mobilisation_public": ("v2smorgavgact", 1),
    "disinfo_government": ("v2smgovdom", -1),
    "disinfo_parties": ("v2smpardom", -1),
    "disinfo_foreign": ("v2smfordom", -1)
}

direction_results = []

for derived, (raw, sign) in mapping.items():

    expected = analysis[raw] * sign
    observed = analysis[derived]

    matches = np.isclose(
        expected,
        observed,
        atol=1e-10,
        rtol=0,
        equal_nan=True
    )

    direction_results.append({
        "Variable": derived,
        "Source": raw,
        "Multiplier": sign,
        "Mismatches": int((~matches).sum()),
        "Reproduced": bool(matches.all())
    })

direction = pd.DataFrame(direction_results)

print(direction.to_string(index=False))

direction.to_csv(
    OUT / "Step13_Variable_Direction_Check.csv",
    index=False
)

print("\nINDEX REPRODUCTION BY STANDARDISATION SAMPLE")

results = []

reconstructed = analysis[
    ["iso3", "year", index]
].copy()

for name, reference in [
    ("Original_2000_2025", full),
    ("Analytical_2000_2024", analysis),
    ("Strict_3955", strict)
]:

    for ddof in [1, 0]:

        means = reference[components].mean()
        stds = reference[components].std(ddof=ddof)

        if (stds <= 0).any():
            raise ValueError("Invalid component SD.")

        z = (analysis[components] - means) / stds

        calculated = z.mean(
            axis=1,
            skipna=False
        )

        observed = analysis[index]

        diff = (observed - calculated).abs()

        matches = np.isclose(
            observed,
            calculated,
            atol=1e-8,
            rtol=0,
            equal_nan=True
        )

        results.append({
            "Reference": name,
            "ddof": ddof,
            "Reference_N": len(reference),
            "Max_abs_difference": diff.max(),
            "Mean_abs_difference": diff.mean(),
            "Correlation": observed.corr(calculated),
            "Mismatches": int((~matches).sum()),
            "Exact_reproduction": bool(matches.all())
        })

        reconstructed[f"{name}_ddof{ddof}"] = calculated

results = pd.DataFrame(results)

print(results.to_string(index=False))

results.to_csv(
    OUT / "Step13_Index_Reproduction_Comparison.csv",
    index=False
)

reconstructed.to_csv(
    OUT / "Step13_Reconstructed_Indices.csv",
    index=False
)

print("\nCOMPONENT DESCRIPTIVE STATISTICS")

descriptive = analysis[
    components + [index]
].describe().T

print(descriptive.round(6).to_string())

descriptive.to_csv(
    OUT / "Step13_Index_Descriptive_Statistics.csv"
)

print("\nCOMPONENT CORRELATION MATRIX")

corr = analysis[components + [index]].corr()

print(corr.round(6).to_string())

corr.to_csv(
    OUT / "Step13_Index_Correlation_Matrix.csv"
)

print("\nCOMPONENT MISSING VALUES")

print(
    analysis[components + [index]]
    .isna()
    .sum()
    .to_string()
)

print("\nSTANDARDISATION REPRODUCTION SUMMARY")

matched = results[results["Exact_reproduction"]]

if len(matched) > 0:

    print(
        matched[
            ["Reference", "ddof", "Mismatches"]
        ].to_string(index=False)
    )

else:
    print("WARNING: No exact reconstruction identified.")

print("\nDirection checks passed:",
      direction["Reproduced"].sum(), "/", len(direction))

print("\nResults saved:", OUT)

print("=" * 75)
print("STEP 13 COMPLETED")
print("=" * 75)
