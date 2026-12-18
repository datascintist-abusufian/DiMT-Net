from pathlib import Path
import numpy as np
import pandas as pd

REV = Path(
    r"E:\Haque-Dissertation\DiMT-Net_Journal_Revision"
)

EXTENDED = (
    REV / "06_ML_Benchmarks" /
    "Extended_Data"
)

OUT = (
    REV / "06_ML_Benchmarks" /
    "Step33_Final_Matched_Evaluation" /
    "Step33A_Data"
)

OUT.mkdir(parents=True, exist_ok=True)

files = list(
    EXTENDED.rglob(
        "Step24_Extended_DiMTNet_Arrays.npz"
    )
)

if len(files) != 1:
    raise FileNotFoundError(
        "Expected exactly one Step24 dataset."
    )

SOURCE = files[0]

print("=" * 95)
print("STEP 33A: FINAL DEVELOPMENT AND EVALUATION DATASETS")
print("=" * 95)

print("Source:", SOURCE)
print("Training: DISABLED")
print("Hyperparameter tuning: DISABLED")

# ----------------------------------------------------------
# 1. Load original extended sequences
# ----------------------------------------------------------

with np.load(
    SOURCE,
    allow_pickle=False
) as a:

    X = a["X_raw"].astype(np.float64)

    missing = a["X_missing"].astype(bool)

    Y = a["Y_primary"].astype(np.float64)

    auxiliary = a["Y_auxiliary"].astype(np.float64)

    previous = a["Y_previous"].astype(np.float64)

    delta = a["Y_delta"].astype(np.float64)

    iso = a["iso3"].astype(str)

    years = a["target_year"].astype(int)

    history_years = a["historical_years"].astype(int)

    features = a["feature_names"].astype(str)

    targets = a["primary_names"].astype(str)

    auxiliary_names = a["auxiliary_names"].astype(str)

    original_train = a["train_mask"].astype(bool)

    original_val = a["val_mask"].astype(bool)

    original_test = a["test_mask"].astype(bool)

if X.shape != (3561, 5, 18):
    raise ValueError("Unexpected extended feature shape.")

if missing.shape != X.shape:
    raise ValueError("Missingness mask mismatch.")

X[missing] = np.nan

if np.isnan(X).sum() != missing.sum():
    raise ValueError("Missingness restoration failed.")

if np.isinf(X).any():
    raise ValueError("Infinite features detected.")

if not np.isfinite(Y).all():
    raise ValueError("Invalid primary target values.")

if not np.isfinite(auxiliary).all():
    raise ValueError("Invalid auxiliary targets.")

# ----------------------------------------------------------
# 2. Freeze temporal development and evaluation samples
# ----------------------------------------------------------

development = (
    (years >= 2005) &
    (years <= 2021)
)

evaluation = (
    (years >= 2022) &
    (years <= 2024)
)

if development.sum() != 3025:
    raise ValueError("Development sample mismatch.")

if evaluation.sum() != 536:
    raise ValueError("Evaluation sample mismatch.")

if not np.array_equal(
    development,
    original_train | original_val
):
    raise ValueError("Development split mismatch.")

if not np.array_equal(
    evaluation,
    original_test
):
    raise ValueError("Evaluation split mismatch.")

if (development & evaluation).any():
    raise ValueError("Overlapping temporal samples.")

if not (development | evaluation).all():
    raise ValueError("Unassigned observations.")

expected_years = (
    years[:, None] -
    np.arange(5, 0, -1)[None, :]
)

if not np.array_equal(
    history_years,
    expected_years
):
    raise ValueError("Historical year mismatch.")

if not (
    history_years < years[:, None]
).all():
    raise ValueError("Future-year leakage.")

keys = pd.DataFrame({
    "iso3": iso,
    "Year": years
})

if keys.duplicated().any():
    raise ValueError("Duplicate sequence keys.")

print("\nTEMPORAL SAMPLE VERIFICATION")

print(
    "Development:",
    development.sum(),
    "| Years:",
    years[development].min(),
    "-",
    years[development].max()
)

print(
    "Evaluation:",
    evaluation.sum(),
    "| Years:",
    years[evaluation].min(),
    "-",
    years[evaluation].max()
)

print(
    "Development countries:",
    len(np.unique(iso[development]))
)

print(
    "Evaluation countries:",
    len(np.unique(iso[evaluation]))
)

print("Original development matching: PASS")
print("Original evaluation matching: PASS")
print("Historical window verification: PASS")
print("Duplicate sequence keys: 0")

# ----------------------------------------------------------
# 3. Historical political outcomes
# ----------------------------------------------------------

history_names = [
    "history_polar_political",
    "history_polar_society",
    "history_party_hate_speech"
]

history_indices = [
    list(features).index(name)
    for name in history_names
]

history = X[:, :, history_indices]

if not np.isfinite(history).all():
    raise ValueError("Missing historical outcomes.")

if not np.allclose(
    history[:, -1, :],
    previous,
    atol=1e-6,
    rtol=0
):
    raise ValueError("Historical target mismatch.")

if not np.allclose(
    previous + delta,
    Y,
    atol=1e-6,
    rtol=0
):
    raise ValueError("Residual reconstruction failed.")

print("\nTARGET INTEGRITY")
print("Historical outcomes: PASS")
print("Previous-year alignment: PASS")
print("Residual reconstruction: PASS")

# ----------------------------------------------------------
# 4. Development-only feature preprocessing
# ----------------------------------------------------------

development_flat = X[
    development
].reshape(-1, 18)

median = np.nanmedian(
    development_flat,
    axis=0
)

if not np.isfinite(median).all():
    raise ValueError("Invalid development medians.")

X_imputed = np.where(
    np.isnan(X),
    median,
    X
)

development_imputed = X_imputed[
    development
].reshape(-1, 18)

mean = development_imputed.mean(axis=0)

std = development_imputed.std(
    axis=0,
    ddof=0
)

constant_features = std < 1e-12

std = np.where(
    constant_features,
    1.0,
    std
)

X_scaled = (
    X_imputed - mean
) / std

X_neural = np.concatenate(
    [
        X_scaled,
        missing.astype(float)
    ],
    axis=2
).astype(np.float32)

X_tabular = X_neural.reshape(
    len(X_neural),
    -1
)

if not np.isfinite(X_neural).all():
    raise ValueError("Non-finite neural features.")

if X_neural.shape != (3561, 5, 36):
    raise ValueError("Neural feature dimension mismatch.")

if X_tabular.shape != (3561, 180):
    raise ValueError("Tabular dimension mismatch.")

check = X_scaled[
    development
].reshape(-1, 18)

mean_error = np.max(
    np.abs(check.mean(axis=0))
)

std_error = np.max(
    np.abs(
        check.std(axis=0)[~constant_features] - 1
    )
)

if mean_error > 1e-7:
    raise ValueError("Development scaling mean mismatch.")

if std_error > 1e-7:
    raise ValueError("Development scaling SD mismatch.")

print("\nDEVELOPMENT-ONLY PREPROCESSING")

print("Maximum mean error:", mean_error)
print("Maximum SD error:", std_error)

print(
    "Development missing percentage:",
    round(100 * missing[development].mean(), 6)
)

print(
    "Evaluation missing percentage:",
    round(100 * missing[evaluation].mean(), 6)
)

print("Development-only imputation: PASS")
print("Development-only standardisation: PASS")

# ----------------------------------------------------------
# 5. Target scaling
# ----------------------------------------------------------

primary_mean = Y[development].mean(axis=0)
primary_std = Y[development].std(axis=0)

aux_mean = auxiliary[development].mean(axis=0)
aux_std = auxiliary[development].std(axis=0)

delta_mean = delta[development].mean(axis=0)
delta_std = delta[development].std(axis=0)

for values in [
    primary_std,
    aux_std,
    delta_std
]:

    if (
        not np.isfinite(values).all()
        or (values <= 0).any()
    ):
        raise ValueError("Invalid target scaling.")

# ----------------------------------------------------------
# 6. Matched feature sets
# ----------------------------------------------------------

expected_features = [
    "online_media_use",
    "sm_campaign_use",
    "sm_mobilisation_public",
    "disinfo_government",
    "disinfo_parties",
    "disinfo_foreign",
    "internet_users_pct",
    "mobile_subs_per100",
    "ln_gdp_pc",
    "gdp_growth",
    "ln_population",
    "urban_pct",
    "asinh_inflation",
    "v2x_polyarchy",
    "v2x_corr",
    "history_polar_political",
    "history_polar_society",
    "history_party_hate_speech"
]

if list(features) != expected_features:
    raise ValueError("Feature ordering mismatch.")

F1 = np.arange(15, 18)

F2 = np.arange(6, 18)

F3 = np.arange(18)

print("\nMATCHED FEATURE SETS")

for name, indices in [
    ("F1_History", F1),
    ("F2_History_Controls", F2),
    ("F3_All", F3)
]:

    print(
        name,
        "| Variables:", len(indices),
        "| Neural channels:", len(indices) * 2,
        "| Tabular features:", len(indices) * 10
    )

# ----------------------------------------------------------
# 7. Reproduce previously evaluated persistence benchmark
# ----------------------------------------------------------

reference = {
    "polar_political": 0.415669,
    "polar_society": 0.372438,
    "party_hate_speech": 0.346550
}

persistence_records = []

for j, target in enumerate(targets):

    actual = Y[evaluation, j]

    predicted = previous[evaluation, j]

    error = predicted - actual

    rmse = np.sqrt(np.mean(error ** 2))

    mae = np.mean(np.abs(error))

    difference = abs(
        rmse - reference[target]
    )

    persistence_records.append({
        "Target": target,
        "N": len(actual),
        "MAE": mae,
        "RMSE": rmse,
        "Original_RMSE": reference[target],
        "Absolute_difference": difference,
        "Reproduced": difference < 1e-5
    })

persistence = pd.DataFrame(persistence_records)

print("\nPERSISTENCE REPRODUCTION")

print(
    persistence.round(8).to_string(index=False)
)

if not persistence["Reproduced"].all():
    raise ValueError("Persistence reproduction failed.")

# ----------------------------------------------------------
# 8. Save final development/evaluation arrays
# ----------------------------------------------------------

destination = OUT / "Step33A_Final_Matched_Arrays.npz"

np.savez_compressed(
    destination,

    X_train=X_neural[development],
    X_val=X_neural[evaluation],

    X_tabular_train=X_tabular[development],
    X_tabular_val=X_tabular[evaluation],

    Y_train=Y[development],
    Y_val=Y[evaluation],

    Aux_train=auxiliary[development],
    Aux_val=auxiliary[evaluation],

    Previous_train=previous[development],
    Previous_val=previous[evaluation],

    Delta_train=delta[development],
    Delta_val=delta[evaluation],

    History_train=history[development],
    History_val=history[evaluation],

    ISO_train=iso[development],
    ISO_val=iso[evaluation],

    Year_train=years[development],
    Year_val=years[evaluation],

    Historical_years_train=history_years[development],
    Historical_years_val=history_years[evaluation],

    Feature_names=features,
    Primary_names=targets,
    Auxiliary_names=auxiliary_names,

    F1_indices=F1,
    F2_indices=F2,
    F3_indices=F3,

    Training_median=median,
    Training_mean=mean,
    Training_std=std,

    Primary_mean=primary_mean,
    Primary_std=primary_std,

    Auxiliary_mean=aux_mean,
    Auxiliary_std=aux_std,

    Delta_mean=delta_mean,
    Delta_std=delta_std
)

# ----------------------------------------------------------
# 9. Save supporting tables
# ----------------------------------------------------------

scaling = pd.DataFrame({
    "Variable": features,
    "Development_median": median,
    "Development_mean": mean,
    "Development_SD": std,
    "Development_missing_pct":
        missing[development].mean(axis=(0, 1)) * 100,
    "Evaluation_missing_pct":
        missing[evaluation].mean(axis=(0, 1)) * 100
})

scaling.to_csv(
    OUT / "Step33A_Feature_Scaling.csv",
    index=False
)

persistence.to_csv(
    OUT / "Step33A_Persistence_Reproduction.csv",
    index=False
)

metadata = pd.DataFrame({
    "iso3": iso,
    "Target_year": years,
    "Input_start": history_years[:, 0],
    "Input_end": history_years[:, -1],
    "Split": np.where(
        development,
        "Development",
        "Evaluation"
    )
})

metadata.to_csv(
    OUT / "Step33A_Final_Metadata.csv",
    index=False
)

coverage = metadata.groupby(
    ["Split", "Target_year"],
    as_index=False
).agg(
    Sequences=("iso3", "size"),
    Countries=("iso3", "nunique")
)

coverage.to_csv(
    OUT / "Step33A_Year_Coverage.csv",
    index=False
)

print("\nYEAR-SPECIFIC COVERAGE")

print(coverage.to_string(index=False))

# ----------------------------------------------------------
# 10. Verify saved arrays
# ----------------------------------------------------------

with np.load(
    destination,
    allow_pickle=False
) as check:

    if check["X_train"].shape != (3025, 5, 36):
        raise ValueError("Saved development shape mismatch.")

    if check["X_val"].shape != (536, 5, 36):
        raise ValueError("Saved evaluation shape mismatch.")

    if not np.array_equal(
        check["X_train"],
        X_neural[development]
    ):
        raise ValueError("Development array corruption.")

    if not np.array_equal(
        check["X_val"],
        X_neural[evaluation]
    ):
        raise ValueError("Evaluation array corruption.")

    if check["Year_train"].max() != 2021:
        raise ValueError("Development year mismatch.")

    if check["Year_val"].min() != 2022:
        raise ValueError("Evaluation year mismatch.")

print("\n" + "=" * 95)
print("FINAL STEP 33A SUMMARY")
print("=" * 95)

print("Development sequences:", development.sum())
print("Evaluation sequences:", evaluation.sum())
print("Evaluation target records:", evaluation.sum() * 3)

print(
    "Development neural shape:",
    X_neural[development].shape
)

print(
    "Evaluation neural shape:",
    X_neural[evaluation].shape
)

print(
    "Development tabular shape:",
    X_tabular[development].shape
)

print(
    "Evaluation tabular shape:",
    X_tabular[evaluation].shape
)

print(
    "Mean persistence RMSE:",
    persistence["RMSE"].mean()
)

print("Temporal-order verification: PASS")
print("Development-only preprocessing: PASS")
print("Persistence verification: PASS")
print("Saved arrays verification: PASS")

print("Models trained: 0")
print("Hyperparameter tuning: 0")

print("Dataset saved:", destination)

print("=" * 95)
print("STEP 33A COMPLETED")
print("=" * 95)
