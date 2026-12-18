from pathlib import Path
import numpy as np
import pandas as pd
import ast

REV = Path(
    r"E:\Haque-Dissertation\DiMT-Net_Journal_Revision"
)

BASE = REV.parent

ORIGINAL = (
    BASE / "analysis_outputs" /
    "ai_models" / "splits"
)

EXTENDED = (
    REV / "06_ML_Benchmarks" /
    "Extended_Data"
)

SOURCE = REV / "13_Source_Code"

OUT = (
    REV / "06_ML_Benchmarks" /
    "Step32_Rolling_Origin"
)

OUT.mkdir(parents=True, exist_ok=True)

report = []

def output(message=""):
    print(message)
    report.append(str(message))

output("=" * 90)
output("STEP 32A: ROLLING-ORIGIN FORECASTING DATA AUDIT")
output("=" * 90)

output("Training disabled.")
output("Test performance evaluation disabled.")

# ----------------------------------------------------------
# 1. Inspect available data files
# ----------------------------------------------------------

for directory in [ORIGINAL, EXTENDED]:

    output()
    output("=" * 85)
    output(f"DIRECTORY: {directory}")
    output("=" * 85)

    if not directory.exists():
        output("DIRECTORY NOT FOUND")
        continue

    for file in sorted(directory.rglob("*")):

        if not file.is_file():
            continue

        size = file.stat().st_size / (1024 ** 2)

        output(
            f"{file.name} | {size:.4f} MB"
        )

# ----------------------------------------------------------
# 2. Inspect NPZ arrays
# ----------------------------------------------------------

array_records = []

for directory in [ORIGINAL, EXTENDED]:

    if not directory.exists():
        continue

    for file in sorted(directory.rglob("*.npz")):

        output()
        output("=" * 85)
        output(f"ARRAY FILE: {file.name}")
        output("=" * 85)

        with np.load(file, allow_pickle=True) as arrays:

            for key in arrays.files:

                arr = arrays[key]

                output(
                    f"{key} | Shape: {arr.shape} | "
                    f"Type: {arr.dtype}"
                )

                array_records.append({
                    "File": str(file),
                    "Key": key,
                    "Shape": str(arr.shape),
                    "Dtype": str(arr.dtype)
                })

                lower = key.lower()

                if (
                    "feature_name" in lower
                    or "target_name" in lower
                    or "primary_target_indices" in lower
                    or "aux_target_indices" in lower
                    or "channel_name" in lower
                ):

                    output(
                        f"Values: {arr.tolist()}"
                    )

                if (
                    "year" in lower
                    and "test" not in lower
                    and np.issubdtype(
                        arr.dtype,
                        np.number
                    )
                ):

                    output(
                        f"Year range: "
                        f"{np.nanmin(arr)} - {np.nanmax(arr)}"
                    )

pd.DataFrame(array_records).to_csv(
    OUT / "Step32A_Array_Inventory.csv",
    index=False
)

# ----------------------------------------------------------
# 3. Inspect sequence metadata
# ----------------------------------------------------------

metadata_files = list(
    ORIGINAL.glob("*metadata*.csv")
)

metadata_files += list(
    EXTENDED.glob("*metadata*.csv")
)

for file in metadata_files:

    output()
    output("=" * 85)
    output(f"METADATA: {file.name}")
    output("=" * 85)

    meta = pd.read_csv(file)

    output(f"Dimensions: {meta.shape}")
    output(f"Columns: {meta.columns.tolist()}")

    output("\nFIRST THREE ROWS")

    output(
        meta.head(3).to_string(index=False)
    )

    possible_years = [
        "target_year",
        "Target_year",
        "Target_Year",
        "year",
        "Year"
    ]

    year_col = next(
        (
            c for c in possible_years
            if c in meta.columns
        ),
        None
    )

    if year_col:

        development = meta[
            meta[year_col] <= 2021
        ].copy()

        output("\nDEVELOPMENT SEQUENCES BY YEAR")

        counts = development.groupby(
            year_col
        ).size().reset_index(name="Sequences")

        output(counts.to_string(index=False))

        counts.to_csv(
            OUT / f"Step32A_{file.stem}_Year_Counts.csv",
            index=False
        )

        output("\nPROPOSED ROLLING-ORIGIN FOLDS")

        folds = [
            (1, 2005, 2009, 2010, 2012),
            (2, 2005, 2012, 2013, 2015),
            (3, 2005, 2015, 2016, 2018),
            (4, 2005, 2018, 2019, 2021)
        ]

        fold_records = []

        for fold, start, end, val_start, val_end in folds:

            train = development[
                development[year_col].between(start, end)
            ]

            val = development[
                development[year_col].between(
                    val_start,
                    val_end
                )
            ]

            record = {
                "Fold": fold,
                "Train_start": start,
                "Train_end": end,
                "Validation_start": val_start,
                "Validation_end": val_end,
                "Training_N": len(train),
                "Validation_N": len(val),
                "Temporal_order_valid": end < val_start
            }

            fold_records.append(record)

        fold_table = pd.DataFrame(fold_records)

        output(fold_table.to_string(index=False))

        fold_table.to_csv(
            OUT / f"Step32A_{file.stem}_Proposed_Folds.csv",
            index=False
        )

# ----------------------------------------------------------
# 4. Audit preprocessing and model source code
# ----------------------------------------------------------

patterns = [
    "Step23*.py",
    "Step24*.py",
    "Step25*.py",
    "Step26*.py"
]

keywords = [
    "np.load",
    "read_csv",
    "np.savez",
    "feature_names",
    "target_names",
    "train_mask",
    "val_mask",
    "train_idx",
    "val_idx",
    "nanmean",
    "nanmedian",
    "nanstd",
    "imputer",
    "scaler",
    "fit_transform",
    "standardscaler",
    "target_mean",
    "target_std",
    "residual_target",
    "history_",
    "hidden_dim",
    "hidden_size",
    "batch_size",
    "learning_rate",
    "weight_decay",
    "patience",
    "max_epochs",
    "aux_weight",
    "ridge(",
    "randomforestregressor(",
    "seeds ="
]

files = []

for pattern in patterns:
    files.extend(SOURCE.glob(pattern))

for file in sorted(set(files)):

    output()
    output("=" * 85)
    output(f"SOURCE SCRIPT: {file.name}")
    output("=" * 85)

    text = file.read_text(
        encoding="utf-8-sig"
    )

    lines = text.splitlines()

    tree = ast.parse(text)

    output(f"Total lines: {len(lines)}")

    output("\nFUNCTIONS AND CLASSES")

    for node in tree.body:

        if isinstance(
            node,
            (ast.FunctionDef, ast.ClassDef)
        ):

            output(
                f"Lines {node.lineno}-{node.end_lineno}: "
                f"{node.name}"
            )

    output("\nPREPROCESSING AND MODEL INSTRUCTIONS")

    for i, line in enumerate(lines, start=1):

        if any(
            word in line.lower()
            for word in keywords
        ):

            output(f"{i:04d} | {line}")

    if file.name.startswith(("Step24", "Step25", "Step26")):

        copy = OUT / f"Step32A_{file.stem}_Source.txt"

        copy.write_text(
            "\n".join(
                f"{i:04d} | {line}"
                for i, line in enumerate(lines, start=1)
            ),
            encoding="utf-8"
        )

# ----------------------------------------------------------
# 5. Confirm original analytical data availability
# ----------------------------------------------------------

panel = (
    BASE / "analysis_outputs" /
    "panel_analysis_sample_2000_2024.csv"
)

output()
output("=" * 85)
output("ANALYTICAL PANEL VERIFICATION")
output("=" * 85)

if panel.exists():

    frame = pd.read_csv(panel)

    development = frame[
        frame["year"] <= 2021
    ].copy()

    output(
        f"Development panel dimensions: {development.shape}"
    )

    output(
        f"Countries: {development['iso3'].nunique()}"
    )

    output(
        f"Years: {development['year'].min()} - "
        f"{development['year'].max()}"
    )

    output(
        f"Duplicate country-years: "
        f"{development.duplicated(['iso3','year']).sum()}"
    )

    variables = [
        "polar_political",
        "polar_society",
        "party_hate_speech",
        "online_media_use",
        "sm_campaign_use",
        "sm_mobilisation_public",
        "disinfo_government",
        "disinfo_parties",
        "disinfo_foreign",
        "internet_users_pct",
        "mobile_subs_per100",
        "gdp_pc_const",
        "gdp_growth",
        "population",
        "urban_pct",
        "inflation",
        "v2x_polyarchy",
        "v2x_corr"
    ]

    available = [
        x for x in variables
        if x in development.columns
    ]

    missing = [
        x for x in variables
        if x not in development.columns
    ]

    output(f"Available variables: {len(available)}")
    output(f"Missing variables: {missing}")

    output("\nDEVELOPMENT VARIABLE MISSINGNESS")

    output(
        development[available]
        .isna()
        .sum()
        .to_string()
    )

else:
    output("Analytical panel unavailable.")

output()
output("=" * 90)
output("STEP 32A COMPLETED")
output("Models trained: 0")
output("Test performance evaluated: NO")
output("=" * 90)

audit_file = OUT / "Step32A_Forecasting_Data_Audit.txt"

audit_file.write_text(
    "\n".join(report),
    encoding="utf-8"
)

print("\nAudit saved:", audit_file)
