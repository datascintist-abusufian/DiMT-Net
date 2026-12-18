from pathlib import Path
import numpy as np
import pandas as pd

REV = Path(
    r"E:\Haque-Dissertation\DiMT-Net_Journal_Revision"
)

ROOT = (
    REV / "06_ML_Benchmarks" /
    "Step32_Rolling_Origin"
)

DATA = ROOT / "Fold_Data"

OUT = ROOT / "Step32D_Neural_Validation"

OUT.mkdir(parents=True, exist_ok=True)

SOURCE = (
    REV / "13_Source_Code" /
    "Step26_Residual_GRU.py"
)

print("=" * 90)
print("STEP 32D.2: NESTED TEMPORAL VALIDATION AUDIT")
print("=" * 90)

records = []

for fold in [1, 2, 3, 4]:

    file = DATA / f"Step32B_Fold{fold}.npz"

    with np.load(file, allow_pickle=False) as data:

        train_year = data["Year_train"]
        val_year = data["Year_val"]

        train_iso = data["ISO_train"]
        val_iso = data["ISO_val"]

        history_year = data[
            "Historical_years_train"
        ]

        X = data["X_train"]

        Y = data["Y_train"]

        previous = data["Previous_train"]

        delta = data["Delta_train"]

        auxiliary = data["Aux_train"]

        feature_names = data["Feature_names"]

    stopping_year = int(train_year.max())

    internal_train = train_year < stopping_year

    internal_val = train_year == stopping_year

    if not internal_train.any():
        raise ValueError("Empty internal training sample.")

    if not internal_val.any():
        raise ValueError("Empty early stopping sample.")

    if (internal_train & internal_val).any():
        raise ValueError("Internal overlap detected.")

    if (
        train_year[internal_train].max()
        >= train_year[internal_val].min()
    ):
        raise ValueError("Internal temporal leakage.")

    if train_year.max() >= val_year.min():
        raise ValueError("Outer temporal leakage.")

    if val_year.max() > 2021:
        raise ValueError("Reserved test years detected.")

    if not (
        history_year < train_year[:, None]
    ).all():
        raise ValueError("Historical alignment failed.")

    if not np.allclose(
        previous + delta,
        Y,
        atol=1e-6,
        rtol=0
    ):
        raise ValueError("Target reconstruction failed.")

    print("\n" + "=" * 75)
    print("FOLD", fold)
    print("=" * 75)

    print(
        "Internal training:",
        train_year[internal_train].min(),
        "-",
        train_year[internal_train].max()
    )

    print(
        "Internal training N:",
        int(internal_train.sum())
    )

    print(
        "Early stopping year:",
        stopping_year
    )

    print(
        "Early stopping N:",
        int(internal_val.sum())
    )

    print(
        "Complete refit N:",
        len(train_year)
    )

    print(
        "Outer validation:",
        val_year.min(),
        "-",
        val_year.max()
    )

    print(
        "Outer validation N:",
        len(val_year)
    )

    print(
        "Internal training countries:",
        len(np.unique(train_iso[internal_train]))
    )

    print(
        "Early stopping countries:",
        len(np.unique(train_iso[internal_val]))
    )

    print(
        "Outer validation countries:",
        len(np.unique(val_iso))
    )

    print(
        "Internal residual target SD:",
        np.round(
            delta[internal_train].std(axis=0),
            7
        )
    )

    print(
        "Internal auxiliary target SD:",
        np.round(
            auxiliary[internal_train].std(axis=0),
            7
        )
    )

    print("Temporal order: PASS")

    np.savez_compressed(
        OUT / f"Step32D2_Fold{fold}_Masks.npz",
        internal_train=internal_train,
        internal_val=internal_val,
        train_year=train_year,
        train_iso=train_iso,
        outer_val_year=val_year,
        outer_val_iso=val_iso
    )

    records.append({
        "Fold": fold,
        "Internal_train_start":
            int(train_year[internal_train].min()),
        "Internal_train_end":
            int(train_year[internal_train].max()),
        "Internal_training_N":
            int(internal_train.sum()),
        "Stopping_year": stopping_year,
        "Stopping_N": int(internal_val.sum()),
        "Complete_refit_N": len(train_year),
        "Outer_validation_start":
            int(val_year.min()),
        "Outer_validation_end":
            int(val_year.max()),
        "Outer_validation_N": len(val_year),
        "Temporal_order": True
    })

summary = pd.DataFrame(records)

summary.to_csv(
    OUT / "Step32D2_Nested_Split_Summary.csv",
    index=False
)

print("\n" + "=" * 95)
print("NESTED TEMPORAL SPLIT SUMMARY")
print("=" * 95)

print(summary.to_string(index=False))

# ----------------------------------------------------------
# Extract original training implementation
# ----------------------------------------------------------

source = SOURCE.read_text(
    encoding="utf-8-sig"
)

lines = source.splitlines()

sections = [
    (61, 149),
    (220, 405)
]

audit = []

for start, end in sections:

    print("\n" + "=" * 85)
    print(f"ORIGINAL STEP26 SOURCE: LINES {start}-{end}")
    print("=" * 85)

    for number in range(start, end + 1):

        text = f"{number:04d} | {lines[number-1]}"

        print(text)

        audit.append(text)

audit_file = (
    OUT / "Step32D2_Training_Implementation.txt"
)

audit_file.write_text(
    "\n".join(audit),
    encoding="utf-8"
)

print("\n" + "=" * 90)
print("FINAL SUMMARY")
print("=" * 90)

print("Nested folds verified:", len(summary))

print(
    "Outer validation sequences:",
    summary["Outer_validation_N"].sum()
)

print("Temporal ordering: PASS")
print("Models trained: 0")
print("Test observations evaluated: 0")

print("Training source saved:", audit_file)
print("Results saved:", OUT)

print("=" * 90)
print("STEP 32D.2 COMPLETED")
print("=" * 90)
