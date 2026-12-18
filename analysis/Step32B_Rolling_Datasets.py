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

FILES = list(
    EXTENDED.rglob("Step24_Extended_DiMTNet_Arrays.npz")
)

if len(FILES) != 1:
    raise FileNotFoundError(
        f"Expected one Step24 array file. Found {len(FILES)}."
    )

SOURCE = FILES[0]

OUT = (
    REV / "06_ML_Benchmarks" /
    "Step32_Rolling_Origin" /
    "Fold_Data"
)

OUT.mkdir(parents=True, exist_ok=True)

print("=" * 95)
print("STEP 32B: LEAKAGE-CONTROLLED ROLLING-ORIGIN DATASETS")
print("=" * 95)

print("Source:", SOURCE)
print("Model training: DISABLED")
print("Test performance evaluation: DISABLED")

# ----------------------------------------------------------
# 1. Load development sequences
# ----------------------------------------------------------

with np.load(SOURCE, allow_pickle=False) as archive:

    all_years = archive["target_year"].astype(int)

    development = (
        (all_years >= 2005) &
        (all_years <= 2021)
    )

    years = all_years[development]

    iso = archive["iso3"][development].astype(str)

    historical_years = archive[
        "historical_years"
    ][development].astype(int)

    X_raw = archive["X_raw"][
        development
    ].astype(np.float64)

    missing = archive["X_missing"][
        development
    ].astype(np.float64)

    Y_primary = archive["Y_primary"][
        development
    ].astype(np.float64)

    Y_auxiliary = archive["Y_auxiliary"][
        development
    ].astype(np.float64)

    Y_previous = archive["Y_previous"][
        development
    ].astype(np.float64)

    Y_delta = archive["Y_delta"][
        development
    ].astype(np.float64)

    feature_names = archive[
        "feature_names"
    ].astype(str)

    primary_names = archive[
        "primary_names"
    ].astype(str)

    auxiliary_names = archive[
        "auxiliary_names"
    ].astype(str)

    original_neural = archive[
        "X_neural"
    ][development].astype(np.float64)

    original_train = archive[
        "train_mask"
    ][development].astype(bool)

    original_val = archive[
        "val_mask"
    ][development].astype(bool)

    original_median = archive[
        "training_median"
    ].astype(np.float64)

    original_mean = archive[
        "training_mean"
    ].astype(np.float64)

    original_std = archive[
        "training_std"
    ].astype(np.float64)

print("\nDEVELOPMENT DATA")

print("Sequences:", len(years))
print("Countries:", len(np.unique(iso)))
print("Target period:", years.min(), "-", years.max())
print("Raw features:", X_raw.shape)
print("Missing masks:", missing.shape)
print("Primary outcomes:", Y_primary.shape)
print("Auxiliary outcomes:", Y_auxiliary.shape)

if X_raw.shape != (3025, 5, 18):
    raise ValueError("Development shape mismatch.")

if missing.shape != X_raw.shape:
    raise ValueError("Missing-mask shape mismatch.")

if Y_primary.shape != (3025, 3):
    raise ValueError("Primary target shape mismatch.")

if Y_auxiliary.shape != (3025, 3):
    raise ValueError("Auxiliary target shape mismatch.")

if not np.isin(missing, [0, 1]).all():
    raise ValueError("Missing masks are not binary.")

if not np.isfinite(Y_primary).all():
    raise ValueError("Invalid primary targets.")

if not np.isfinite(Y_auxiliary).all():
    raise ValueError("Invalid auxiliary targets.")

# ----------------------------------------------------------
# 2. Restore original missing observations
# ----------------------------------------------------------

X = X_raw.copy()

X[missing.astype(bool)] = np.nan

unexpected = (
    np.isnan(X) &
    (missing == 0)
)

if unexpected.any():
    raise ValueError("Unexpected missing observations.")

if np.isinf(X).any():
    raise ValueError("Infinite feature values detected.")

print("\nMISSINGNESS RESTORATION")

print(
    "Missing masked observations:",
    int(missing.sum())
)

print(
    "Restored missing observations:",
    int(np.isnan(X).sum())
)

if np.isnan(X).sum() != missing.sum():
    raise ValueError("Missingness restoration failed.")

print("Missingness restoration: PASS")

# ----------------------------------------------------------
# 3. Temporal integrity checks
# ----------------------------------------------------------

expected_history = (
    years[:, None] -
    np.arange(5, 0, -1)[None, :]
)

if not np.array_equal(
    historical_years,
    expected_history
):
    raise ValueError("Incorrect historical sequence ordering.")

if not (
    historical_years < years[:, None]
).all():
    raise ValueError("Future information detected.")

keys = pd.DataFrame({
    "iso3": iso,
    "target_year": years
})

if keys.duplicated().any():
    raise ValueError("Duplicate country-year keys.")

history_names = [
    "history_polar_political",
    "history_polar_society",
    "history_party_hate_speech"
]

history_indices = [
    list(feature_names).index(name)
    for name in history_names
]

history = X[:, :, history_indices]

if not np.isfinite(history).all():
    raise ValueError("Incomplete historical outcomes.")

if not np.allclose(
    history[:, -1, :],
    Y_previous,
    atol=1e-6,
    rtol=0
):
    raise ValueError("Previous outcome alignment failed.")

if not np.allclose(
    Y_previous + Y_delta,
    Y_primary,
    atol=1e-6,
    rtol=0
):
    raise ValueError("Residual target reconstruction failed.")

print("\nTEMPORAL INTEGRITY")

print("Five-year window verification: PASS")
print("All input years precede target year: PASS")
print("Duplicate country-year keys: 0")
print("Historical outcome alignment: PASS")
print("Residual reconstruction: PASS")

# ----------------------------------------------------------
# 4. Feature sets
# ----------------------------------------------------------

F1 = np.array(history_indices, dtype=int)

F2 = np.array(
    list(range(6, 15)) + history_indices,
    dtype=int
)

F3 = np.arange(18, dtype=int)

expected_digital = [
    "online_media_use",
    "sm_campaign_use",
    "sm_mobilisation_public",
    "disinfo_government",
    "disinfo_parties",
    "disinfo_foreign"
]

if list(feature_names[:6]) != expected_digital:
    raise ValueError("Digital predictor ordering mismatch.")

feature_sets = {
    "F1_History": F1,
    "F2_History_Controls": F2,
    "F3_All": F3
}

print("\nFEATURE SETS")

feature_records = []

for name, indices in feature_sets.items():

    print(
        name,
        "| Variables:", len(indices),
        "| Neural channels:", len(indices) * 2,
        "| Tabular features:", len(indices) * 10
    )

    for idx in indices:

        feature_records.append({
            "Feature_set": name,
            "Variable": feature_names[idx],
            "Feature_index": int(idx),
            "Missing_indicator_index": int(idx + 18)
        })

pd.DataFrame(feature_records).to_csv(
    OUT / "Step32B_Feature_Sets.csv",
    index=False
)

# ----------------------------------------------------------
# 5. Define expanding-window folds
# ----------------------------------------------------------

folds = [
    (1, 2005, 2009, 2010, 2012, 885, 532),
    (2, 2005, 2012, 2013, 2015, 1417, 534),
    (3, 2005, 2015, 2016, 2018, 1951, 537),
    (4, 2005, 2018, 2019, 2021, 2488, 537)
]

fold_records = []
scaling_records = []
missing_records = []
target_records = []
validation_keys = []
comparison_records = []

# ----------------------------------------------------------
# 6. Fold-specific preprocessing
# ----------------------------------------------------------

for (
    fold,
    train_start,
    train_end,
    val_start,
    val_end,
    expected_train,
    expected_val
) in folds:

    print("\n" + "=" * 85)
    print(f"FOLD {fold}")
    print("=" * 85)

    train = (
        (years >= train_start) &
        (years <= train_end)
    )

    val = (
        (years >= val_start) &
        (years <= val_end)
    )

    if train.sum() != expected_train:
        raise ValueError(f"Fold {fold}: training N mismatch.")

    if val.sum() != expected_val:
        raise ValueError(f"Fold {fold}: validation N mismatch.")

    if (train & val).any():
        raise ValueError("Training-validation overlap.")

    if years[train].max() >= years[val].min():
        raise ValueError("Temporal ordering violation.")

    print(
        "Training:",
        int(train.sum()),
        "| Years:", train_start, "-", train_end
    )

    print(
        "Validation:",
        int(val.sum()),
        "| Years:", val_start, "-", val_end
    )

    print(
        "Training countries:",
        len(np.unique(iso[train]))
    )

    print(
        "Validation countries:",
        len(np.unique(iso[val]))
    )

    # Estimate imputation parameters exclusively
    # from training sequences.

    train_flat = X[train].reshape(-1, 18)

    median = np.nanmedian(
        train_flat,
        axis=0
    )

    if not np.isfinite(median).all():

        invalid = feature_names[
            ~np.isfinite(median)
        ]

        raise ValueError(
            f"Fold {fold}: undefined medians {invalid}"
        )

    X_train_imputed = np.where(
        np.isnan(X[train]),
        median,
        X[train]
    )

    X_val_imputed = np.where(
        np.isnan(X[val]),
        median,
        X[val]
    )

    mean = X_train_imputed.reshape(
        -1, 18
    ).mean(axis=0)

    std = X_train_imputed.reshape(
        -1, 18
    ).std(axis=0, ddof=0)

    constant_features = std < 1e-12

    if constant_features.any():

        print(
            "Constant training features:",
            feature_names[constant_features].tolist()
        )

    std_safe = np.where(
        constant_features,
        1.0,
        std
    )

    X_train_scaled = (
        X_train_imputed - mean
    ) / std_safe

    X_val_scaled = (
        X_val_imputed - mean
    ) / std_safe

    X_train_neural = np.concatenate(
        [X_train_scaled, missing[train]],
        axis=2
    ).astype(np.float32)

    X_val_neural = np.concatenate(
        [X_val_scaled, missing[val]],
        axis=2
    ).astype(np.float32)

    X_train_tabular = X_train_neural.reshape(
        int(train.sum()), -1
    )

    X_val_tabular = X_val_neural.reshape(
        int(val.sum()), -1
    )

    if not np.isfinite(X_train_neural).all():
        raise ValueError("Invalid scaled training features.")

    if not np.isfinite(X_val_neural).all():
        raise ValueError("Invalid scaled validation features.")

    scaled_train_mean = X_train_scaled.reshape(
        -1, 18
    ).mean(axis=0)

    scaled_train_std = X_train_scaled.reshape(
        -1, 18
    ).std(axis=0, ddof=0)

    maximum_mean_error = float(
        np.max(np.abs(scaled_train_mean))
    )

    maximum_std_error = float(
        np.max(
            np.abs(
                scaled_train_std[~constant_features] - 1
            )
        )
    )

    if maximum_mean_error > 1e-7:
        raise ValueError("Training mean verification failed.")

    if maximum_std_error > 1e-7:
        raise ValueError("Training SD verification failed.")

    # Training-only target scaling parameters.

    primary_mean = Y_primary[train].mean(axis=0)
    primary_std = Y_primary[train].std(axis=0)

    auxiliary_mean = Y_auxiliary[train].mean(axis=0)
    auxiliary_std = Y_auxiliary[train].std(axis=0)

    delta_mean = Y_delta[train].mean(axis=0)
    delta_std = Y_delta[train].std(axis=0)

    for target_sd in [
        primary_std,
        auxiliary_std,
        delta_std
    ]:

        if (
            not np.isfinite(target_sd).all()
            or (target_sd <= 0).any()
        ):
            raise ValueError("Invalid target scaling.")

    print("Neural training:", X_train_neural.shape)
    print("Neural validation:", X_val_neural.shape)
    print("Tabular training:", X_train_tabular.shape)
    print("Tabular validation:", X_val_tabular.shape)

    print("Maximum training mean error:", maximum_mean_error)
    print("Maximum training SD error:", maximum_std_error)

    print("Training-only preprocessing: PASS")

    for j, feature in enumerate(feature_names):

        scaling_records.append({
            "Fold": fold,
            "Variable": feature,
            "Training_median": median[j],
            "Training_mean": mean[j],
            "Training_SD": std_safe[j],
            "Constant_training_feature":
                bool(constant_features[j])
        })

        missing_records.append({
            "Fold": fold,
            "Variable": feature,
            "Training_missing_pct":
                100 * missing[train, :, j].mean(),
            "Validation_missing_pct":
                100 * missing[val, :, j].mean()
        })

    # ------------------------------------------------------
    # 7. Persistence benchmark and target shift
    # ------------------------------------------------------

    persistence_rmses = []

    for j, target in enumerate(primary_names):

        train_delta = Y_delta[train, j]
        val_delta = Y_delta[val, j]

        persistence_rmse = np.sqrt(
            np.mean(val_delta ** 2)
        )

        persistence_mae = np.mean(
            np.abs(val_delta)
        )

        persistence_rmses.append(
            persistence_rmse
        )

        target_records.append({
            "Fold": fold,
            "Target": target,
            "Training_N": int(train.sum()),
            "Validation_N": int(val.sum()),
            "Training_mean_change":
                train_delta.mean(),
            "Validation_mean_change":
                val_delta.mean(),
            "Training_SD_change":
                train_delta.std(ddof=1),
            "Validation_SD_change":
                val_delta.std(ddof=1),
            "Training_unchanged_pct":
                100 * np.isclose(
                    train_delta, 0,
                    atol=1e-7,
                    rtol=0
                ).mean(),
            "Validation_unchanged_pct":
                100 * np.isclose(
                    val_delta, 0,
                    atol=1e-7,
                    rtol=0
                ).mean(),
            "Persistence_MAE":
                persistence_mae,
            "Persistence_RMSE":
                persistence_rmse
        })

    mean_persistence = float(
        np.mean(persistence_rmses)
    )

    print(
        "Mean validation persistence RMSE:",
        round(mean_persistence, 8)
    )

    # ------------------------------------------------------
    # 8. Fold 4 comparison against Step24
    # ------------------------------------------------------

    if fold == 4:

        print("\nFOLD 4 REPRODUCTION AUDIT")

        if not np.array_equal(
            train,
            original_train
        ):
            raise ValueError("Original training split mismatch.")

        if not np.array_equal(
            val,
            original_val
        ):
            raise ValueError("Original validation split mismatch.")

        comparisons = {
            "Training_median": (
                median,
                original_median
            ),
            "Training_mean": (
                mean,
                original_mean
            ),
            "Training_SD": (
                std_safe,
                original_std
            ),
            "Neural_training": (
                X_train_neural,
                original_neural[train]
            ),
            "Neural_validation": (
                X_val_neural,
                original_neural[val]
            )
        }

        for name, (new, previous) in comparisons.items():

            maximum_difference = float(
                np.max(
                    np.abs(new - previous)
                )
            )

            reproduced = np.allclose(
                new,
                previous,
                atol=1e-5,
                rtol=1e-6
            )

            comparison_records.append({
                "Comparison": name,
                "Maximum_difference":
                    maximum_difference,
                "Reproduced": bool(reproduced)
            })

            print(
                name,
                "| Maximum difference:",
                maximum_difference,
                "|",
                "PASS" if reproduced else "CHECK"
            )

        persistence_difference = abs(
            mean_persistence -
            0.3710221784815088
        )

        print(
            "Persistence RMSE difference:",
            persistence_difference
        )

        if persistence_difference > 1e-5:
            raise ValueError(
                "Persistence reproduction failed."
            )

        print("Original temporal split: PASS")
        print("Persistence reproduction: PASS")

    # ------------------------------------------------------
    # 9. Save fold-specific arrays
    # ------------------------------------------------------

    destination = (
        OUT / f"Step32B_Fold{fold}.npz"
    )

    np.savez_compressed(
        destination,

        X_train=X_train_neural,
        X_val=X_val_neural,

        X_tabular_train=X_train_tabular,
        X_tabular_val=X_val_tabular,

        Y_train=Y_primary[train],
        Y_val=Y_primary[val],

        Aux_train=Y_auxiliary[train],
        Aux_val=Y_auxiliary[val],

        Previous_train=Y_previous[train],
        Previous_val=Y_previous[val],

        Delta_train=Y_delta[train],
        Delta_val=Y_delta[val],

        History_train=history[train],
        History_val=history[val],

        ISO_train=iso[train],
        ISO_val=iso[val],

        Year_train=years[train],
        Year_val=years[val],

        Historical_years_train=historical_years[train],
        Historical_years_val=historical_years[val],

        Feature_names=feature_names,
        Primary_names=primary_names,
        Auxiliary_names=auxiliary_names,

        F1_indices=F1,
        F2_indices=F2,
        F3_indices=F3,

        Training_median=median,
        Training_mean=mean,
        Training_std=std_safe,

        Primary_mean=primary_mean,
        Primary_std=primary_std,

        Auxiliary_mean=auxiliary_mean,
        Auxiliary_std=auxiliary_std,

        Delta_mean=delta_mean,
        Delta_std=delta_std
    )

    with np.load(destination, allow_pickle=False) as check:

        if not np.array_equal(
            check["X_train"],
            X_train_neural
        ):
            raise ValueError("Saved training array mismatch.")

        if not np.array_equal(
            check["X_val"],
            X_val_neural
        ):
            raise ValueError("Saved validation array mismatch.")

        if check["Year_val"].max() > 2021:
            raise ValueError("Test year detected.")

    print("Saved array verification: PASS")

    validation_keys.append(
        pd.DataFrame({
            "Fold": fold,
            "iso3": iso[val],
            "target_year": years[val]
        })
    )

    fold_records.append({
        "Fold": fold,
        "Training_start": train_start,
        "Training_end": train_end,
        "Validation_start": val_start,
        "Validation_end": val_end,
        "Training_N": int(train.sum()),
        "Validation_N": int(val.sum()),
        "Training_countries":
            len(np.unique(iso[train])),
        "Validation_countries":
            len(np.unique(iso[val])),
        "Neural_channels": 36,
        "Tabular_features": 180,
        "Mean_persistence_RMSE":
            mean_persistence,
        "Maximum_mean_error":
            maximum_mean_error,
        "Maximum_SD_error":
            maximum_std_error,
        "Temporal_order_verified": True
    })

# ----------------------------------------------------------
# 10. Final verification and export
# ----------------------------------------------------------

summary = pd.DataFrame(fold_records)

scaling = pd.DataFrame(scaling_records)

missingness = pd.DataFrame(missing_records)

targets = pd.DataFrame(target_records)

comparison = pd.DataFrame(comparison_records)

validation = pd.concat(
    validation_keys,
    ignore_index=True
)

if len(validation) != 2140:
    raise ValueError("Validation record count mismatch.")

if validation.duplicated(
    ["iso3", "target_year"]
).any():
    raise ValueError("Overlapping validation records.")

if validation["target_year"].max() > 2021:
    raise ValueError("Test period contamination.")

tables = {
    "Step32B_Fold_Summary.csv": summary,
    "Step32B_Training_Scaling.csv": scaling,
    "Step32B_Missingness.csv": missingness,
    "Step32B_Target_Distribution.csv": targets,
    "Step32B_Fold4_Reproduction.csv": comparison,
    "Step32B_Validation_Keys.csv": validation
}

for filename, frame in tables.items():

    frame.to_csv(
        OUT / filename,
        index=False
    )

print("\n" + "=" * 100)
print("ROLLING-ORIGIN DATASET SUMMARY")
print("=" * 100)

print(
    summary[
        [
            "Fold",
            "Training_start",
            "Training_end",
            "Validation_start",
            "Validation_end",
            "Training_N",
            "Validation_N",
            "Mean_persistence_RMSE"
        ]
    ].round(7).to_string(index=False)
)

print("\n" + "=" * 100)
print("TARGET DISTRIBUTION AND PERSISTENCE")
print("=" * 100)

print(
    targets[
        [
            "Fold",
            "Target",
            "Training_unchanged_pct",
            "Validation_unchanged_pct",
            "Persistence_MAE",
            "Persistence_RMSE"
        ]
    ].round(6).to_string(index=False)
)

print("\n" + "=" * 100)
print("FOLD 4 PREPROCESSING REPRODUCTION")
print("=" * 100)

print(comparison.to_string(index=False))

print("\nFINAL SUMMARY")

print("Folds constructed:", len(summary))
print("Development sequences:", len(years))
print("Unique validation sequences:", len(validation))
print("Validation target records:", len(validation)*3)
print("Validation years:", validation["target_year"].min(),
      "-", validation["target_year"].max())

print("Temporal ordering: PASS")
print("Non-overlapping validation keys: PASS")
print("Training-only preprocessing: PASS")
print("Residual target reconstruction: PASS")

print(
    "Fold 4 comparisons reproduced:",
    int(comparison["Reproduced"].sum()),
    "/",
    len(comparison)
)

print("Models trained: 0")
print("Test observations evaluated: 0")
print("Results saved:", OUT)

if not comparison["Reproduced"].all():

    print(
        "CHECK: Step24 preprocessing differences require investigation."
    )

    raise SystemExit(1)

print("=" * 95)
print("STEP 32B COMPLETED")
print("=" * 95)
