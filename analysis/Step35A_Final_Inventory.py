from pathlib import Path
import pandas as pd
import hashlib
import json
import platform
import importlib.metadata as metadata
from datetime import datetime, timezone

REV = Path(
    r"E:\Haque-Dissertation\DiMT-Net_Journal_Revision"
)

OUT = REV / "15_Final_Publication_Package"

AUDIT = OUT / "01_Final_Audit"

FIGURES = OUT / "02_Publication_Figures"

TABLES = OUT / "03_Publication_Tables"

SUPPLEMENT = OUT / "04_Supplementary_Material"

REPRO = OUT / "05_Reproducibility"

for folder in [
    OUT, AUDIT, FIGURES,
    TABLES, SUPPLEMENT, REPRO
]:
    folder.mkdir(parents=True, exist_ok=True)

report = []

def output(message=""):

    print(message, flush=True)

    report.append(str(message))

def file_hash(path):

    digest = hashlib.sha256()

    with path.open("rb") as stream:

        for block in iter(
            lambda: stream.read(1024 * 1024),
            b""
        ):
            digest.update(block)

    return digest.hexdigest()

output("=" * 95)
output("STEP 35A: FINAL PUBLICATION RESULTS INVENTORY")
output("=" * 95)

output("Model training: DISABLED")
output("Regression estimation: DISABLED")
output("Existing results modification: DISABLED")

# ----------------------------------------------------------
# 1. Directory inventory
# ----------------------------------------------------------

directory_records = []

for folder in sorted(REV.iterdir()):

    if not folder.is_dir():
        continue

    if folder == OUT:
        continue

    files = [
        f for f in folder.rglob("*")
        if f.is_file()
    ]

    directory_records.append({
        "Directory": folder.name,
        "Files": len(files),
        "CSV": sum(
            f.suffix.lower() == ".csv"
            for f in files
        ),
        "Excel": sum(
            f.suffix.lower() == ".xlsx"
            for f in files
        ),
        "Python": sum(
            f.suffix.lower() == ".py"
            for f in files
        ),
        "Checkpoints": sum(
            f.suffix.lower() == ".pt"
            for f in files
        ),
        "Joblib": sum(
            f.suffix.lower() == ".joblib"
            for f in files
        ),
        "Arrays": sum(
            f.suffix.lower() == ".npz"
            for f in files
        ),
        "Size_MB": round(
            sum(f.stat().st_size for f in files)
            / (1024 ** 2),
            3
        )
    })

directory_table = pd.DataFrame(
    directory_records
)

directory_table.to_csv(
    AUDIT / "Step35A_Directory_Inventory.csv",
    index=False
)

output("\nDIRECTORY INVENTORY")

output(directory_table.to_string(index=False))

# ----------------------------------------------------------
# 2. Results inventory and schema audit
# ----------------------------------------------------------

priority_steps = [
    "step09",
    "step14",
    "step15",
    "step16",
    "step17",
    "step18",
    "step19",
    "step20",
    "step21",
    "step22",
    "step23",
    "step24",
    "step25",
    "step26",
    "step27",
    "step29",
    "step30g",
    "step31b",
    "step31c",
    "step31d",
    "step31e",
    "step32b",
    "step32c",
    "step32d3",
    "step32d4",
    "step33a",
    "step33b",
    "step33c",
    "step34"
]

exclude_names = [
    "progress",
    "learning_curve",
    "learning_curves"
]

records = []
priority_records = []
errors = []

for file in sorted(REV.rglob("*.csv")):

    if OUT in file.parents:
        continue

    relative = str(file.relative_to(REV))

    lower_name = file.name.lower()

    try:

        preview = pd.read_csv(
            file,
            nrows=3,
            encoding="utf-8-sig"
        )

        rows = 0

        for chunk in pd.read_csv(
            file,
            chunksize=50000,
            encoding="utf-8-sig"
        ):
            rows += len(chunk)

        record = {
            "Relative_path": relative,
            "Filename": file.name,
            "Rows": rows,
            "Columns": len(preview.columns),
            "Column_names": " | ".join(
                preview.columns.astype(str)
            ),
            "Size_KB": round(
                file.stat().st_size / 1024,
                3
            ),
            "SHA256": file_hash(file),
            "Status": "Readable"
        }

        records.append(record)

        if (
            any(
                lower_name.startswith(step)
                for step in priority_steps
            )
            and not any(
                word in lower_name
                for word in exclude_names
            )
        ):
            priority_records.append(record)

    except Exception as exc:

        errors.append({
            "Relative_path": relative,
            "Error": str(exc)
        })

inventory = pd.DataFrame(records)

priority = pd.DataFrame(priority_records)

inventory.to_csv(
    AUDIT / "Step35A_All_CSV_Inventory.csv",
    index=False
)

priority.to_csv(
    AUDIT / "Step35A_Priority_Results_Inventory.csv",
    index=False
)

pd.DataFrame(
    errors,
    columns=["Relative_path", "Error"]
).to_csv(
    AUDIT / "Step35A_Read_Errors.csv",
    index=False
)

output("\n" + "=" * 95)
output("PRIORITY RESULT FILES AND COLUMN STRUCTURES")
output("=" * 95)

for record in priority_records:

    output()
    output(record["Relative_path"])

    output(
        f"Rows: {record['Rows']} | "
        f"Columns: {record['Columns']}"
    )

    output(
        "Variables: " + record["Column_names"]
    )

# ----------------------------------------------------------
# 3. Verify critical result files
# ----------------------------------------------------------

critical_files = {
    "Step30G_Final_30_Runs.csv": 30,
    "Step30G_Final_Architecture_Summary.csv": 10,
    "Step31C_All_Model_Results.csv": 63,
    "Step31C_Unique_Strict_Models.csv": 45,
    "Step31D_All_Residuals.csv": 11865,
    "Step31E_All_Country_Exclusions.csv": 510,
    "Step32B_Fold_Summary.csv": 4,
    "Step32C_All_Predictions.csv": 102720,
    "Step32D3_Individual_Runs.csv": 60,
    "Step32D3_All_Predictions.csv": 96300,
    "Step32D4_Final_21_Model_Ranking.csv": 21,
    "Step33B_All_Predictions.csv": 49848,
    "Step33B_Individual_Runs.csv": 31,
    "Step33B_Target_Metrics.csv": 93,
    "Step33B_Final_21_Model_Ranking.csv": 21,
    "Step33C_All_Model_Verification.csv": 31,
    "Step34_Model_Confidence_Intervals.csv": 63,
    "Step34_Target_Confidence_Intervals.csv": 189,
    "Step34_All_Pairwise_Comparisons.csv": 630,
    "Step34_Target_Pairwise_Comparisons.csv": 1890,
    "Step34_Simultaneous_RMSE_Intervals.csv": 210,
    "Step34_Substantive_Comparisons.csv": 42,
    "Step34_Bootstrap_Rank_Stability.csv": 63
}

checks = []

output("\n" + "=" * 95)
output("CRITICAL RESULT FILE VERIFICATION")
output("=" * 95)

for filename, expected_rows in critical_files.items():

    matches = inventory[
        inventory["Filename"] == filename
    ]

    observed_rows = (
        int(matches.iloc[0]["Rows"])
        if len(matches) == 1
        else None
    )

    passed = (
        len(matches) == 1
        and observed_rows == expected_rows
    )

    checks.append({
        "Filename": filename,
        "Expected_rows": expected_rows,
        "Observed_rows": observed_rows,
        "Matching_files": len(matches),
        "Verified": passed
    })

    output(
        f"{'PASS' if passed else 'CHECK'} | "
        f"{filename} | "
        f"Expected: {expected_rows} | "
        f"Observed: {observed_rows}"
    )

checks = pd.DataFrame(checks)

checks.to_csv(
    AUDIT / "Step35A_Critical_File_Verification.csv",
    index=False
)

# ----------------------------------------------------------
# 4. Verify final prediction fingerprints
# ----------------------------------------------------------

prediction_matches = inventory[
    inventory["Filename"] ==
    "Step33B_All_Predictions.csv"
]

if len(prediction_matches) != 1:
    raise ValueError("Final prediction file unavailable.")

prediction_sha = prediction_matches.iloc[0][
    "SHA256"
]

expected_sha = (
    "ded3b1bc6d895a3737c4a0936dadf027"
    "16ead9b393f849ab7e5a412ca0fc6c1b"
)

hash_verified = (
    prediction_sha == expected_sha
)

output("\nFINAL PREDICTION FINGERPRINT")

output("Observed SHA256: " + prediction_sha)

output(
    "Fingerprint verification: " +
    ("PASS" if hash_verified else "CHECK")
)

# ----------------------------------------------------------
# 5. Cross-check final point estimates
# ----------------------------------------------------------

def load_unique(filename):

    found = inventory[
        inventory["Filename"] == filename
    ]

    if len(found) != 1:
        raise ValueError(
            f"Expected one file: {filename}"
        )

    return pd.read_csv(
        REV / found.iloc[0]["Relative_path"]
    )

ranking = load_unique(
    "Step33B_Final_21_Model_Ranking.csv"
)

bootstrap = load_unique(
    "Step34_Model_Confidence_Intervals.csv"
)

verification = load_unique(
    "Step33C_All_Model_Verification.csv"
)

comparisons = []

for metric in ["RMSE", "MAE", "R2"]:

    selected = bootstrap[
        bootstrap["Metric"] == metric
    ][
        ["Model", "Observed"]
    ]

    merged = ranking.merge(
        selected,
        on="Model",
        validate="one_to_one"
    )

    if len(merged) != 21:
        raise ValueError("Incomplete metric matching.")

    merged["Difference"] = (
        merged[f"Mean_{metric}"] -
        merged["Observed"]
    ).abs()

    for _, row in merged.iterrows():

        comparisons.append({
            "Model": row["Model"],
            "Metric": metric,
            "Step33": row[f"Mean_{metric}"],
            "Step34": row["Observed"],
            "Absolute_difference": row["Difference"],
            "Verified": row["Difference"] < 1e-8
        })

comparisons = pd.DataFrame(comparisons)

comparisons.to_csv(
    AUDIT / "Step35A_Cross_File_Reproduction.csv",
    index=False
)

all_models_verified = (
    verification["Verified"]
    .astype(str)
    .str.lower()
    .eq("true")
    .all()
)

output("\nCROSS-FILE NUMERICAL VERIFICATION")

output(
    f"Point estimates verified: "
    f"{int(comparisons['Verified'].sum())}"
    f" / {len(comparisons)}"
)

output(
    "Maximum absolute difference: "
    f"{comparisons['Absolute_difference'].max()}"
)

output(
    "Final saved models verified: "
    f"{all_models_verified}"
)

# ----------------------------------------------------------
# 6. Source code archive inventory
# ----------------------------------------------------------

source_records = []

for file in sorted(
    (REV / "13_Source_Code").rglob("*.py")
):

    source_records.append({
        "Filename": file.name,
        "Relative_path": str(
            file.relative_to(REV)
        ),
        "Lines": len(
            file.read_text(
                encoding="utf-8-sig",
                errors="replace"
            ).splitlines()
        ),
        "SHA256": file_hash(file)
    })

pd.DataFrame(source_records).to_csv(
    REPRO / "Step35A_Source_Code_Manifest.csv",
    index=False
)

# ----------------------------------------------------------
# 7. Software environment
# ----------------------------------------------------------

packages = [
    "numpy",
    "pandas",
    "scipy",
    "statsmodels",
    "scikit-learn",
    "torch",
    "matplotlib",
    "seaborn",
    "openpyxl",
    "joblib",
    "pillow",
    "xlsxwriter"
]

versions = []

output("\nSOFTWARE ENVIRONMENT")

output("Python: " + platform.python_version())

output("Platform: " + platform.platform())

for package in packages:

    try:
        version = metadata.version(package)

    except metadata.PackageNotFoundError:
        version = "NOT INSTALLED"

    versions.append({
        "Package": package,
        "Version": version
    })

    output(f"{package}: {version}")

pd.DataFrame(versions).to_csv(
    REPRO / "Step35A_Software_Environment.csv",
    index=False
)

# ----------------------------------------------------------
# 8. Final audit manifest
# ----------------------------------------------------------

manifest = {
    "Audit_UTC": datetime.now(
        timezone.utc
    ).isoformat(),
    "CSV_files_read": len(inventory),
    "Priority_results": len(priority),
    "Unreadable_CSV_files": len(errors),
    "Source_scripts": len(source_records),
    "Critical_files": len(checks),
    "Critical_files_verified":
        int(checks["Verified"].sum()),
    "Prediction_hash_verified":
        bool(hash_verified),
    "Point_estimates_verified":
        int(comparisons["Verified"].sum()),
    "Final_models_verified":
        bool(all_models_verified),
    "Training_performed": False,
    "Regression_estimation_performed": False
}

(
    AUDIT / "Step35A_Final_Audit_Manifest.json"
).write_text(
    json.dumps(manifest, indent=2),
    encoding="utf-8"
)

output("\n" + "=" * 95)
output("FINAL STEP 35A SUMMARY")
output("=" * 95)

for key, value in manifest.items():
    output(f"{key}: {value}")

if errors:

    output("\nFILES REQUIRING INVESTIGATION")

    for error in errors:

        output(str(error))

output("\nFINAL PUBLICATION PACKAGE")

output(str(OUT))

output("Audit directory: " + str(AUDIT))

output("Figure directory: " + str(FIGURES))

output("Table directory: " + str(TABLES))

output("Supplement directory: " + str(SUPPLEMENT))

output("Reproducibility directory: " + str(REPRO))

passed = (
    checks["Verified"].all()
    and comparisons["Verified"].all()
    and hash_verified
    and all_models_verified
    and len(errors) == 0
)

output("\n" + "=" * 95)

if passed:
    output("STEP 35A COMPLETED: ALL SPECIFIED CHECKS PASSED")
else:
    output("STEP 35A COMPLETED: INVESTIGATION REQUIRED")

output("=" * 95)

audit_file = (
    AUDIT / "Step35A_Complete_Results_Audit.txt"
)

audit_file.write_text(
    "\n".join(report),
    encoding="utf-8"
)

print("\nComplete audit saved:", audit_file)

if not passed:
    raise SystemExit(1)
