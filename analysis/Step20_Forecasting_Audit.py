import pandas as pd
import numpy as np
from pathlib import Path

BASE = Path(r"E:\Haque-Dissertation")
ROOT = BASE / "analysis_outputs"
REV = BASE / "DiMT-Net_Journal_Revision"
OUT = REV / "06_ML_Benchmarks"

files = [
    "FINAL_Test_predictions_long.csv",
    "FINAL_Test_metrics_by_model_and_target.csv",
    "FINAL_Test_model_ranking.csv",
    "DiMTNet_temporal_split_metadata.csv",
    "DiMTNet_target_scaling_parameters.csv",
    "DiMTNet_temporal_split_summary.csv",
    "Final_model_refit_manifest.csv"
]

report = []

def log(message=""):
    message = str(message)
    print(message)
    report.append(message)

log("=" * 80)
log("STEP 20: ORIGINAL FORECASTING DATA AUDIT")
log("=" * 80)

for filename in files:

    matches = list(ROOT.rglob(filename))

    log("\n" + "=" * 80)
    log(filename)
    log("=" * 80)

    if len(matches) == 0:
        log("FILE NOT FOUND")
        continue

    if len(matches) > 1:
        log("MULTIPLE MATCHING FILES")

    for file in matches:

        log(f"Location: {file}")

        df = pd.read_csv(file, low_memory=False)

        log(f"Dimensions: {df.shape}")
        log(f"Columns: {list(df.columns)}")

        log("\nCOLUMN AUDIT")

        audit = pd.DataFrame({
            "Column": df.columns,
            "Type": df.dtypes.astype(str).values,
            "Missing": df.isna().sum().values,
            "Unique": df.nunique().values
        })

        log(audit.to_string(index=False))

        log("\nFIRST OBSERVATIONS")

        if len(df) <= 25:
            log(df.to_string(index=False))
        else:
            log(df.head(5).to_string(index=False))

        if filename == "FINAL_Test_predictions_long.csv":

            log("\nPREDICTION STRUCTURE")

            for col in df.columns:

                if df[col].nunique() <= 20:

                    log(f"\n{col}:")
                    log(df[col].value_counts(
                        dropna=False
                    ).to_string())

            log("\nNUMERICAL DISTRIBUTIONS")

            log(
                df.select_dtypes(
                    include=[np.number]
                ).describe().T.round(6).to_string()
            )

            log(
                f"\nExact duplicate rows: "
                f"{df.duplicated().sum()}"
            )

        if filename == "DiMTNet_temporal_split_metadata.csv":

            log("\nTEMPORAL METADATA SUMMARY")

            for col in df.columns:

                if any(
                    word in col.lower()
                    for word in ["year", "split", "set"]
                ):

                    if df[col].nunique() <= 30:
                        log(f"\n{col}:")
                        log(
                            df[col].value_counts()
                            .sort_index().to_string()
                        )

log("\n" + "=" * 80)
log("NUMPY ARRAY INVENTORY")
log("=" * 80)

for filename in [
    "DiMTNet_sequences_unscaled.npz",
    "DiMTNet_model_ready_arrays.npz"
]:

    matches = list(ROOT.rglob(filename))

    if not matches:
        log(f"Not found: {filename}")
        continue

    for file in matches:

        log(f"\nFile: {file}")

        with np.load(file, allow_pickle=False) as arrays:

            log(f"Array keys: {arrays.files}")

            for key in arrays.files:

                try:
                    arr = arrays[key]

                    log(
                        f"{key}: shape={arr.shape}, "
                        f"dtype={arr.dtype}"
                    )

                except ValueError:
                    log(
                        f"{key}: object array, "
                        "inspection skipped safely"
                    )

log("\n" + "=" * 80)
log("STEP 20 COMPLETED")
log("=" * 80)

output = OUT / "Step20_Forecasting_Data_Audit.txt"

output.write_text(
    "\n".join(report),
    encoding="utf-8"
)

print("\nAudit saved:", output)
