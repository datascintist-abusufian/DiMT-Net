import numpy as np
import pandas as pd

from pathlib import Path

BASE = Path(r"E:\Haque-Dissertation")
REV = BASE / "DiMT-Net_Journal_Revision"

SPLITS = BASE / "analysis_outputs" / "ai_models" / "splits"

OUT = REV / "06_ML_Benchmarks" / "Extended_Data"
OUT.mkdir(parents=True, exist_ok=True)

print("=" * 85)
print("STEP 24: HISTORICAL OUTCOME FEATURE CONSTRUCTION")
print("=" * 85)

panel = pd.read_csv(
    BASE / "analysis_outputs" /
    "panel_analysis_sample_2000_2024.csv",
    low_memory=False
)

metadata = pd.read_csv(
    SPLITS / "DiMTNet_temporal_split_metadata.csv"
)

with np.load(
    SPLITS / "DiMTNet_sequences_unscaled.npz",
    allow_pickle=False
) as source:

    X_original = source["X_imputed"].astype(float)
    M_original = source["X_missing_mask"].astype(float)
    Y = source["Y"].astype(float)

    years = source["target_year"].astype(int)
    countries = source["iso3"].astype(str)

    train_mask = source["train_mask"].astype(bool)
    val_mask = source["val_mask"].astype(bool)
    test_mask = source["test_mask"].astype(bool)

    feature_names = source["feature_names"].astype(str)
    target_names = source["target_names"].astype(str)

primary = [
    "polar_political",
    "polar_society",
    "party_hate_speech"
]

auxiliary = [
    "disinfo_government",
    "disinfo_parties",
    "disinfo_foreign"
]

print("\nORIGINAL ARRAY STRUCTURE")

print("Original features:", X_original.shape)
print("Original missing masks:", M_original.shape)
print("Original targets:", Y.shape)

print("\nORIGINAL FEATURE NAMES")

for i, name in enumerate(feature_names, 1):
    print(i, name)

print("\nORIGINAL TARGET NAMES")

for i, name in enumerate(target_names, 1):
    print(i, name)

if X_original.shape != (3561, 5, 15):
    raise ValueError("Unexpected original input dimensions.")

if M_original.shape != X_original.shape:
    raise ValueError("Missing-mask dimensions differ.")

if Y.shape != (3561, 6):
    raise ValueError("Unexpected target dimensions.")

if not np.isin(M_original, [0, 1]).all():
    raise ValueError("Unexpected missing-mask values.")

if set(primary).intersection(feature_names):
    raise ValueError("Historical outcomes already exist in inputs.")

if not set(primary + auxiliary).issubset(set(target_names)):
    raise ValueError("Unexpected target names.")

primary_idx = [
    list(target_names).index(name)
    for name in primary
]

aux_idx = [
    list(target_names).index(name)
    for name in auxiliary
]

masks = {
    "Train": train_mask,
    "Validation": val_mask,
    "Test": test_mask
}

if not (
    train_mask.astype(int)
    + val_mask.astype(int)
    + test_mask.astype(int)
    == 1
).all():
    raise ValueError("Overlapping temporal splits.")

if not np.array_equal(
    train_mask,
    (years >= 2005) & (years <= 2018)
):
    raise ValueError("Training years mismatch.")

if not np.array_equal(
    val_mask,
    (years >= 2019) & (years <= 2021)
):
    raise ValueError("Validation years mismatch.")

if not np.array_equal(
    test_mask,
    (years >= 2022) & (years <= 2024)
):
    raise ValueError("Test years mismatch.")

print("\nTEMPORAL SPLIT VERIFICATION")

for name, mask in masks.items():

    print(
        name,
        "| N:", mask.sum(),
        "| Years:", years[mask].min(),
        "-", years[mask].max()
    )

if tuple(int(m.sum()) for m in masks.values()) != (
    2488, 537, 536
):
    raise ValueError("Unexpected split counts.")

# Check sequence alignment against original metadata.

sequence = pd.DataFrame({
    "iso3": countries,
    "target_year": years,
    "array_position": np.arange(len(years))
})

if sequence.duplicated(["iso3", "target_year"]).any():
    raise ValueError("Duplicate array keys.")

alignment = sequence.merge(
    metadata,
    on=["iso3", "target_year"],
    how="left",
    validate="one_to_one",
    indicator=True
)

if (
    len(metadata) != len(sequence)
    or not alignment["_merge"].eq("both").all()
):
    raise ValueError("Metadata matching failed.")

if not (
    alignment["input_start_year"]
    == alignment["target_year"] - 5
).all():
    raise ValueError("Input start year mismatch.")

if not (
    alignment["input_end_year"]
    == alignment["target_year"] - 1
).all():
    raise ValueError("Input end year mismatch.")

print("Sequence metadata alignment: PASS")

if panel.duplicated(["iso3", "year"]).any():
    raise ValueError("Duplicate panel keys.")

lookup = panel.set_index(["iso3", "year"])

# Verify primary outcomes against the original panel.

current_keys = pd.MultiIndex.from_arrays(
    [countries, years],
    names=["iso3", "year"]
)

current = lookup.reindex(
    current_keys
)[primary].to_numpy(dtype=float)

Y_primary = Y[:, primary_idx]
Y_auxiliary = Y[:, aux_idx]

if not np.isfinite(current).all():
    raise ValueError("Missing current primary outcomes.")

if not np.isfinite(Y).all():
    raise ValueError("Non-finite original targets.")

max_difference = np.max(
    np.abs(current - Y_primary)
)

print("\nTARGET VERIFICATION")

print("Maximum target difference:", max_difference)

if max_difference > 1e-5:
    raise ValueError("Original outcome alignment failed.")

print("Primary target alignment: PASS")

# Construct five-year historical political outcomes.

N = len(years)

history = np.full(
    (N, 5, 3),
    np.nan,
    dtype=float
)

history_years = np.zeros(
    (N, 5),
    dtype=int
)

for position, lag in enumerate([5, 4, 3, 2, 1]):

    historical_year = years - lag

    historical_keys = pd.MultiIndex.from_arrays(
        [countries, historical_year],
        names=["iso3", "year"]
    )

    history[:, position, :] = lookup.reindex(
        historical_keys
    )[primary].to_numpy(dtype=float)

    history_years[:, position] = historical_year

if not (history_years < years[:, None]).all():
    raise ValueError("Future outcome leakage detected.")

if not np.array_equal(
    history_years[:, -1],
    years - 1
):
    raise ValueError("Previous-year alignment failed.")

print("\nHISTORICAL FEATURE VERIFICATION")

print("Historical outcomes:", history.shape)
print("All historical years precede target year: PASS")

coverage = []

for position, lag in enumerate([5, 4, 3, 2, 1]):

    for j, target in enumerate(primary):

        for split, mask in masks.items():

            values = history[mask, position, j]

            coverage.append({
                "Target": target,
                "Lag": lag,
                "Split": split,
                "N": len(values),
                "Missing": np.isnan(values).sum(),
                "Available": np.isfinite(values).sum(),
                "Missing_pct":
                    100 * np.isnan(values).mean()
            })

coverage = pd.DataFrame(coverage)

print("\nHISTORICAL MISSINGNESS BY LAG")

print(
    coverage.groupby(
        ["Target", "Lag"]
    )[["N", "Missing", "Available"]]
    .sum()
    .to_string()
)

coverage.to_csv(
    OUT / "Step24_Historical_Feature_Coverage.csv",
    index=False
)

# Restore missing positions in the original inputs.
# This permits fold-specific preprocessing later.

X_raw = X_original.copy()

X_raw[M_original == 1] = np.nan

if not np.isfinite(
    X_raw[M_original == 0]
).all():
    raise ValueError("Non-finite observed original values.")

history_missing = np.isnan(history).astype(float)

X_extended_raw = np.concatenate(
    [X_raw, history],
    axis=2
)

M_extended = np.concatenate(
    [M_original, history_missing],
    axis=2
)

extended_names = list(feature_names) + [
    "history_polar_political",
    "history_polar_society",
    "history_party_hate_speech"
]

# Training-only preprocessing.

medians = np.nanmedian(
    X_extended_raw[train_mask].reshape(-1, 18),
    axis=0
)

if not np.isfinite(medians).all():
    raise ValueError("Invalid training medians.")

X_imputed = np.where(
    np.isnan(X_extended_raw),
    medians[None, None, :],
    X_extended_raw
)

training_values = X_imputed[
    train_mask
].reshape(-1, 18)

means = training_values.mean(axis=0)
stds = training_values.std(axis=0, ddof=0)

if not np.isfinite(stds).all() or (stds <= 0).any():
    raise ValueError("Invalid training standard deviations.")

X_scaled = (
    X_imputed - means[None, None, :]
) / stds[None, None, :]

X_neural = np.concatenate(
    [X_scaled, M_extended],
    axis=2
).astype(np.float32)

X_tabular = X_neural.reshape(N, -1)

if not np.isfinite(X_neural).all():
    raise ValueError("Invalid scaled inputs.")

# Construct persistence and change targets.

Y_previous = history[:, -1, :]

if not np.isfinite(Y_previous).all():
    raise ValueError("Missing one-year historical outcomes.")

Y_delta = Y_primary - Y_previous

if not np.allclose(
    Y_previous + Y_delta,
    Y_primary,
    atol=1e-8,
    rtol=0
):
    raise ValueError("Residual reconstruction failed.")

print("\nRESIDUAL TARGET VERIFICATION")
print("Previous outcome shape:", Y_previous.shape)
print("Residual target shape:", Y_delta.shape)
print("Residual reconstruction: PASS")

# Verify persistence against Step 21.

previous_results = pd.read_csv(
    REV / "06_ML_Benchmarks" /
    "Step21_All_Eight_Model_Predictions.csv"
)

previous_results = previous_results[
    previous_results["Model"] == "Persistence"
]

for j, target in enumerate(primary):

    temp = pd.DataFrame({
        "iso3": countries[test_mask],
        "target_year": years[test_mask],
        "Reconstructed": Y_previous[test_mask, j]
    })

    ref = previous_results[
        previous_results["Target"] == target
    ][["iso3", "target_year", "Predicted"]]

    check = temp.merge(
        ref,
        on=["iso3", "target_year"],
        how="inner",
        validate="one_to_one"
    )

    if len(check) != 536:
        raise ValueError("Persistence sample mismatch.")

    if not np.allclose(
        check["Reconstructed"],
        check["Predicted"],
        atol=1e-6,
        rtol=0
    ):
        raise ValueError("Persistence reconstruction failed.")

    print(target, "persistence reproduction: PASS")

# Save training-only preprocessing parameters.

scaling = pd.DataFrame({
    "Feature": extended_names,
    "Training_median": medians,
    "Training_mean": means,
    "Training_SD": stds,
    "Training_missing_pct":
        100 * M_extended[train_mask].mean(axis=(0, 1))
})

scaling.to_csv(
    OUT / "Step24_Training_Only_Scaling.csv",
    index=False
)

# Summarise residual distributions.

residual_summary = []

for split, mask in masks.items():

    for j, target in enumerate(primary):

        delta = Y_delta[mask, j]

        residual_summary.append({
            "Split": split,
            "Target": target,
            "N": len(delta),
            "Mean_change": delta.mean(),
            "SD_change": delta.std(ddof=1),
            "Mean_absolute_change": np.abs(delta).mean(),
            "RMSE_persistence":
                np.sqrt(np.mean(delta ** 2)),
            "Unchanged_pct":
                100 * np.isclose(
                    delta, 0, atol=1e-6, rtol=0
                ).mean(),
            "Positive_change_pct":
                100 * (delta > 1e-6).mean(),
            "Negative_change_pct":
                100 * (delta < -1e-6).mean()
        })

residual_summary = pd.DataFrame(residual_summary)

residual_summary.to_csv(
    OUT / "Step24_Residual_Target_Distribution.csv",
    index=False
)

print("\nRESIDUAL TARGET DISTRIBUTIONS")

print(
    residual_summary.round(6).to_string(index=False)
)

# Save raw and processed arrays.

np.savez_compressed(
    OUT / "Step24_Extended_DiMTNet_Arrays.npz",

    X_raw=X_extended_raw,
    X_missing=M_extended.astype(np.float32),
    X_scaled=X_scaled.astype(np.float32),
    X_neural=X_neural,
    X_tabular=X_tabular,

    Y_primary=Y_primary,
    Y_auxiliary=Y_auxiliary,
    Y_previous=Y_previous,
    Y_delta=Y_delta,

    iso3=countries,
    target_year=years,
    historical_years=history_years,

    train_mask=train_mask,
    val_mask=val_mask,
    test_mask=test_mask,

    feature_names=np.array(extended_names),
    primary_names=np.array(primary),
    auxiliary_names=np.array(auxiliary),

    training_median=medians,
    training_mean=means,
    training_std=stds
)

summary = []

for split, mask in masks.items():

    summary.append({
        "Split": split,
        "Sequences": int(mask.sum()),
        "Countries": len(np.unique(countries[mask])),
        "First_year": years[mask].min(),
        "Last_year": years[mask].max(),
        "Window": X_neural.shape[1],
        "Neural_channels": X_neural.shape[2],
        "Tabular_features": X_tabular.shape[1]
    })

summary = pd.DataFrame(summary)

summary.to_csv(
    OUT / "Step24_Extended_Data_Summary.csv",
    index=False
)

print("\n" + "=" * 85)
print("FINAL EXTENDED DATASET")
print("=" * 85)

print(summary.to_string(index=False))

print("\nOriginal substantive features:", len(feature_names))
print("Extended substantive features:", len(extended_names))
print("Extended neural array:", X_neural.shape)
print("Extended tabular array:", X_tabular.shape)
print("Historical outcome array:", history.shape)
print("Primary target array:", Y_primary.shape)
print("Auxiliary target array:", Y_auxiliary.shape)
print("Residual target array:", Y_delta.shape)

print("\nTraining-only preprocessing: PASS")
print("Historical year verification: PASS")
print("Target reconstruction: PASS")
print("Persistence reproduction: PASS")
print("Models trained: 0")

print("\nResults saved:", OUT)
print("=" * 85)
print("STEP 24 COMPLETED")
print("=" * 85)
