from pathlib import Path
import pandas as pd
import numpy as np
import hashlib
import json
import platform
import sys
import subprocess
import shutil
import zipfile
from datetime import datetime

from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

REV = Path(__file__).resolve().parents[1]

PACKAGE = REV / "15_Final_Publication_Package"

AUDIT = PACKAGE / "01_Final_Audit"
FIG = PACKAGE / "02_Publication_Figures"
TABLES = PACKAGE / "03_Publication_Tables"
SUPP = PACKAGE / "04_Supplementary_Material"
REPRO = PACKAGE / "05_Reproducibility"

DATA = REPRO / "Verified_Result_Sources"
CODE = REPRO / "Source_Code"

for folder in [TABLES, SUPP, REPRO, DATA, CODE]:
    folder.mkdir(parents=True, exist_ok=True)

print("=" * 95)
print("STEP 35C: FINAL PUBLICATION AND REPRODUCIBILITY PACKAGE")
print("=" * 95)

print("Model training: DISABLED")
print("Regression estimation: DISABLED")
print("Hyperparameter tuning: DISABLED")
print("Source hash verification: ENABLED")

inventory = pd.read_csv(
    AUDIT / "Step35A_All_CSV_Inventory.csv"
)

verified = []
tables = {}
notes = {}

def sha256(path):

    h = hashlib.sha256()

    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1048576), b""):
            h.update(block)

    return h.hexdigest()

def read_source(filename):

    matches = inventory[
        inventory["Filename"].astype(str) == filename
    ]

    if len(matches) != 1:
        raise ValueError(
            f"Expected one source for {filename}, found {len(matches)}"
        )

    row = matches.iloc[0]
    source = REV / str(row["Relative_path"])

    if not source.exists():
        raise FileNotFoundError(source)

    digest = sha256(source)

    if digest.lower() != str(row["SHA256"]).strip().lower():
        raise ValueError(f"Hash mismatch: {filename}")

    df = pd.read_csv(source)

    destination = DATA / filename

    shutil.copy2(source, destination)

    if sha256(destination) != digest:
        raise ValueError("Copied source verification failed")

    verified.append({
        "Filename": filename,
        "Original_path": str(row["Relative_path"]),
        "Rows": len(df),
        "SHA256": digest,
        "Verified": True
    })

    print(f"PASS | {filename} | {len(df)} rows")

    return df

def register(name, df, note):

    if df.empty:
        raise ValueError(f"Empty table: {name}")

    tables[name] = df.copy()
    notes[name] = note

def check(condition, message):

    if not condition:
        raise ValueError(message)

    print("PASS |", message)

print("\nSOURCE DATA VERIFICATION")

controls = read_source(
    "Step31C_All_Model_Results.csv"
)

joint = read_source(
    "Step17_A2_Nine_Joint_Models.csv"
)

combined = read_source(
    "Step17_A2_All_Disinformation_Models.csv"
)

dynamic = read_source(
    "Step19_Dynamic_Persistence_Results.csv"
)

ranking = read_source(
    "Step33B_Final_21_Model_Ranking.csv"
)

bootstrap = read_source(
    "Step34_Substantive_Comparisons.csv"
)

architecture = read_source(
    "Step30G_Final_Architecture_Summary.csv"
)

rolling = read_source(
    "Step32D4_All_Fold_Metrics.csv"
)

temporal = read_source(
    "Step18_Bidirectional_Regression_Results.csv"
)

print("\nCROSS-FILE CONSISTENCY CHECKS")

check(len(joint) == 9, "Nine joint models")
check(len(combined) == 12, "Twelve simultaneous coefficients")
check(len(dynamic) == 12, "Twelve dynamic models")
check(len(temporal) == 12, "Twelve temporal models")
check(len(ranking) == 21, "Twenty-one forecasting models")
check(len(bootstrap) == 42, "Forty-two substantive comparisons")
check(len(architecture) == 10, "Ten architecture configurations")
check(len(rolling) == 84, "Eighty-four rolling-origin records")

check(
    (joint["N"] == 3955).all(),
    "Joint model sample size"
)

check(
    (joint["Countries"] == 170).all(),
    "Joint model country coverage"
)

check(
    (joint["Disinfo_Holm_p"] < 0.05).sum() == 9,
    "Nine Holm-significant disinformation associations"
)

check(
    np.allclose(
        joint["Attenuation_pct"],
        100 * (
            1 - joint["Adjusted_beta"] /
            joint["Baseline_beta"]
        ),
        atol=1e-6
    ),
    "Coefficient attenuation reproduced"
)

check(
    (dynamic["Dynamic_Holm_p"] < 0.05).sum() == 0,
    "Dynamic cross-variable Holm results reproduced"
)

check(
    (dynamic["Persistence_Holm_p"] < 0.05).sum() == 12,
    "Outcome persistence results reproduced"
)

check(
    ranking["Model"].nunique() == 21,
    "Unique final model identifiers"
)

winner = ranking.sort_values("Mean_RMSE").iloc[0]

check(
    winner["Model"] == "M1_History",
    "Final RMSE winner reproduced"
)

check(
    np.isclose(winner["Mean_RMSE"], 0.373772, atol=1e-6),
    "Final RMSE value reproduced"
)

reference = ranking.loc[
    ranking["Model"] == "Persistence",
    "Mean_RMSE"
].iloc[0]

check(
    np.isclose(reference, 0.378219, atol=1e-6),
    "Persistence benchmark reproduced"
)

check(
    rolling.groupby("Fold")["Model"].nunique().eq(21).all(),
    "Twenty-one models in every rolling-origin fold"
)

check(
    set(architecture["Hidden_size"]) ==
    {16, 32, 64, 128, 256},
    "Five hidden dimensions verified"
)

print("\nGENERATING PUBLICATION TABLES")

register(
    "Table1_Control_Sensitivity",
    controls[[
        "Model", "Specification", "Adjustment",
        "Outcome", "N", "Countries",
        "Coefficient", "TwoWay_SE",
        "CI95_lower", "CI95_upper",
        "p_value", "Strict_Holm_p",
        "R_squared"
    ]],
    "Platform activity coefficients across model specifications. "
    "Report the primary specification in the main text and "
    "retain the complete sensitivity results in the supplement."
)

register(
    "Table2_Joint_Models",
    joint[[
        "Outcome", "Mechanism", "N",
        "Baseline_beta", "Adjusted_beta",
        "Adjusted_SE", "Adjusted_p",
        "Adjusted_Holm_p",
        "Disinfo_beta", "Disinfo_SE",
        "Disinfo_CI_lower", "Disinfo_CI_upper",
        "Disinfo_p", "Disinfo_Holm_p",
        "Attenuation_pct", "R_squared"
    ]],
    "Each model includes platform activity and one "
    "disinformation measure. Attenuation is descriptive. "
    "The common estimation sample contains 3,955 country-years "
    "across 170 countries."
)

register(
    "Table3_Simultaneous",
    combined[[
        "Target", "Variable", "N",
        "Coefficient", "TwoWay_SE",
        "CI95_lower", "CI95_upper",
        "p_value", "Combined_Holm_p",
        "Combined_attenuation_pct",
        "R_squared"
    ]],
    "Models include platform activity and all three "
    "disinformation measures simultaneously. "
    "Holm-adjusted probabilities follow the test families "
    "defined in the original estimation script."
)

register(
    "Table4_Dynamic_Panel",
    dynamic[[
        "Outcome", "Direction", "Lag_years",
        "N", "Countries",
        "Step18_beta", "Dynamic_beta",
        "Dynamic_SE", "CI95_lower",
        "CI95_upper", "Dynamic_p",
        "Dynamic_Holm_p",
        "Persistence_beta", "Persistence_SE",
        "Persistence_Holm_p",
        "Dynamic_R_squared", "Delta_R_squared"
    ]],
    "Dynamic sensitivity models adjust for prior values "
    "of the dependent variable. These observational estimates "
    "cannot establish causal direction."
)

register(
    "Table5_Forecasting",
    ranking[[
        "RMSE_rank", "Model", "Family", "Runs",
        "Mean_MAE", "Mean_RMSE",
        "SD_RMSE", "Mean_R2", "Mean_Bias",
        "MAE_rank", "RMSE_gain_vs_persistence_pct"
    ]].sort_values("RMSE_rank"),
    "Evaluation period 2022–2024. "
    "There are 536 sequences and 1,608 target records. "
    "The evaluation period had previously been examined "
    "during the original analysis. Model rankings are "
    "therefore interpreted as retrospective comparisons."
)

register(
    "Table6_Bootstrap",
    bootstrap[[
        "Comparison", "Baseline", "Candidate",
        "Metric", "Observed_gain", "Bootstrap_SE",
        "CI95_lower", "CI95_upper",
        "Simultaneous_lower", "Simultaneous_upper",
        "Interpretation"
    ]],
    "Paired country-clustered bootstrap with 5,000 "
    "replications. Positive gains favour the candidate. "
    "Report simultaneous intervals when making claims "
    "across multiple model comparisons."
)

register(
    "TableS1_Hidden_Size",
    architecture[[
        "Hidden_size", "Auxiliary",
        "Aux_weight", "Runs", "Parameters",
        "Mean_MAE", "Mean_RMSE",
        "SD_RMSE", "Mean_R2",
        "Mean_training_RMSE", "Mean_gap",
        "Mean_best_epoch", "Mean_epochs_run"
    ]].sort_values(["Hidden_size", "Auxiliary"]),
    "Original DiMT-Net architecture sensitivity. "
    "Standard deviations describe variation across random "
    "seeds. They do not estimate country-sampling uncertainty."
)

register(
    "TableS2_Rolling_Origin",
    rolling[[
        "Fold", "Model", "Family",
        "Mean_MAE", "Mean_RMSE", "Mean_R2"
    ]].sort_values(["Fold", "Mean_RMSE"]),
    "Four expanding-window validation periods covering "
    "2010–2012, 2013–2015, 2016–2018 and 2019–2021. "
    "Preprocessing uses the respective training period."
)

register(
    "TableS3_Temporal",
    temporal[[
        "Political_outcome", "Direction",
        "Lag_years", "Predictor", "Target",
        "N", "Countries", "Coefficient",
        "TwoWay_SE", "CI95_lower", "CI95_upper",
        "Standardised_beta"
    ]],
    "Bidirectional lagged associations before adjustment "
    "for dependent-variable persistence. Full inference "
    "results are retained in the verified source CSV."
)

print("\nPUBLICATION TABLE SUMMARY")

for name, df in tables.items():

    folder = SUPP if name.startswith("TableS") else TABLES

    output = folder / f"{name}.csv"

    df.to_csv(
        output,
        index=False,
        encoding="utf-8-sig"
    )

    readback = pd.read_csv(output)

    check(
        readback.shape == df.shape,
        f"{name} | Rows: {len(df)} | Columns: {len(df.columns)}"
    )

# --------------------------------------------------------
# FORMATTED EXCEL WORKBOOK
# --------------------------------------------------------

print("\nGENERATING FORMATTED EXCEL WORKBOOK")

workbook_path = TABLES / "Final_Publication_Tables.xlsx"

guide = pd.DataFrame([
    {
        "Table": name,
        "Rows": len(df),
        "Columns": len(df.columns),
        "Interpretation": notes[name]
    }
    for name, df in tables.items()
])

with pd.ExcelWriter(
    workbook_path,
    engine="openpyxl"
) as writer:

    guide.to_excel(
        writer,
        sheet_name="Contents",
        index=False
    )

    for name, df in tables.items():

        df.to_excel(
            writer,
            sheet_name=name[:31],
            index=False
        )

wb = load_workbook(workbook_path)

navy = "17365D"
white = "FFFFFF"
pale = "EDF3F8"

thin = Side(style="thin", color="D9E2EA")

for ws in wb.worksheets:

    ws.freeze_panes = "B2"
    ws.auto_filter.ref = ws.dimensions
    ws.sheet_view.showGridLines = False
    ws.row_dimensions[1].height = 37

    for cell in ws[1]:

        cell.font = Font(
            name="Calibri",
            size=11,
            bold=True,
            color=white
        )

        cell.fill = PatternFill(
            "solid",
            fgColor=navy
        )

        cell.alignment = Alignment(
            horizontal="center",
            vertical="center",
            wrap_text=True
        )

    for row in ws.iter_rows(min_row=2):

        for cell in row:

            cell.font = Font(
                name="Calibri",
                size=10,
                color="000000"
            )

            cell.border = Border(bottom=thin)

            header = str(ws.cell(1, cell.column).value)

            if cell.row % 2 == 0:
                cell.fill = PatternFill(
                    "solid",
                    fgColor=pale
                )

            if isinstance(cell.value, float):

                if (
                    "p_value" in header.lower()
                    or header.lower().endswith("_p")
                ):
                    cell.number_format = (
                        '[<0.001]"<0.001";0.0000'
                    )
                else:
                    cell.number_format = "0.000000"

            cell.alignment = Alignment(
                vertical="center",
                wrap_text=True
            )

    for col in range(1, ws.max_column + 1):

        values = [
            len(str(ws.cell(r, col).value or ""))
            for r in range(1, ws.max_row + 1)
        ]

        width = min(max(max(values) + 3, 14), 46)

        if ws.title == "Contents" and col == 4:
            width = 95

        ws.column_dimensions[
            get_column_letter(col)
        ].width = width

    if ws.title == "Contents":

        for r in range(2, ws.max_row + 1):
            ws.row_dimensions[r].height = 60

    ws.print_title_rows = "1:1"
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.page_setup.orientation = "landscape"
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 0

wb.save(workbook_path)
wb.close()

wcheck = load_workbook(
    workbook_path,
    read_only=True,
    data_only=True
)

check(
    len(wcheck.sheetnames) == 10,
    "Excel workbook contains ten worksheets"
)

for name, df in tables.items():

    ws = wcheck[name[:31]]

    check(
        ws.max_row == len(df) + 1,
        f"Excel row verification: {name}"
    )

wcheck.close()

# --------------------------------------------------------
# EVIDENCE REGISTER
# --------------------------------------------------------

print("\nGENERATING MANUSCRIPT EVIDENCE REGISTER")

evidence = [
    {
        "Reviewer_concern": "Theoretical foundation",
        "Evidence": "Steps 17–19 and 32–34",
        "Manuscript_action":
            "Develop a theoretical account of political "
            "communication, disinformation and outcome persistence.",
        "Status": "Manuscript revision required"
    },
    {
        "Reviewer_concern": "Platform index direction",
        "Evidence": "Steps 12–16",
        "Manuscript_action":
            "Explain harmonisation, 2000–2024 standardisation, "
            "PCA and component exclusion analyses. Verify original "
            "item semantics against the relevant V-Dem codebook.",
        "Status": "Measurement documentation required"
    },
    {
        "Reviewer_concern": "Distinct platform components",
        "Evidence": "Step 15",
        "Manuscript_action":
            "Report simultaneous coefficients and formal contrasts. "
            "Avoid claiming statistically established component dominance.",
        "Status": "Analysis available"
    },
    {
        "Reviewer_concern": "Joint regression results",
        "Evidence": "Step 17; Tables 2 and 3",
        "Manuscript_action":
            "Report nine joint specifications and three simultaneous "
            "models. Interpret attenuation descriptively.",
        "Status": "Analysis available"
    },
    {
        "Reviewer_concern": "Reverse causality and persistence",
        "Evidence": "Steps 18–19; Table 4",
        "Manuscript_action":
            "Report forward and reverse estimates before and after "
            "persistence adjustment. Acknowledge remaining endogeneity.",
        "Status": "Sensitivity analysis available"
    },
    {
        "Reviewer_concern": "Economic and demographic controls",
        "Evidence": "Step 31; Table 1",
        "Manuscript_action":
            "Explain control selection, collinearity diagnostics "
            "and alternative specifications.",
        "Status": "Analysis available"
    },
    {
        "Reviewer_concern": "Hidden dimension and overfitting",
        "Evidence": "Step 30G; Table S1; Figure S1",
        "Manuscript_action":
            "Report all hidden sizes, parameter counts, training gaps "
            "and the accuracy-complexity trade-off.",
        "Status": "Analysis available"
    },
    {
        "Reviewer_concern": "Temporal generalisation",
        "Evidence": "Steps 32–34; Tables 5, 6 and S2",
        "Manuscript_action":
            "Compare persistence, autoregressive methods and matched "
            "feature sets. Disclose previous evaluation-period use.",
        "Status": "Analysis available"
    },
    {
        "Reviewer_concern": "Incremental value of multi-task learning",
        "Evidence": "Steps 26–30 and 32–34",
        "Manuscript_action":
            "Report both beneficial and adverse auxiliary-task results. "
            "Avoid unsupported claims of general superiority.",
        "Status": "Analysis available"
    },
    {
        "Reviewer_concern": "Sample periods and region exclusions",
        "Evidence": "Dataset audits and regional robustness outputs",
        "Manuscript_action":
            "Distinguish the analytical panel, regression sample, "
            "forecasting windows and regional sensitivity analyses.",
        "Status": "Manuscript revision required"
    }
]

pd.DataFrame(evidence).to_csv(
    SUPP / "Reviewer_Comment_Evidence_Register.csv",
    index=False,
    encoding="utf-8-sig"
)

with open(
    TABLES / "Publication_Table_Notes.txt",
    "w",
    encoding="utf-8"
) as file:

    for name, note in notes.items():

        file.write(name + "\n")
        file.write(note + "\n\n")

# --------------------------------------------------------
# FIGURE VERIFICATION
# --------------------------------------------------------

print("\nVERIFYING PUBLICATION FIGURES")

figures = pd.read_csv(
    FIG / "Step35B_Figure_Manifest.csv"
)

check(len(figures) == 15, "Fifteen figure exports")

for _, row in figures.iterrows():

    file = FIG / row["Filename"]

    check(
        file.exists() and
        sha256(file).lower() == str(row["SHA256"]).lower(),
        f"Figure integrity: {file.name}"
    )

# --------------------------------------------------------
# SOFTWARE AND SOURCE CODE ARCHIVE
# --------------------------------------------------------

print("\nARCHIVING SOURCE CODE AND ENVIRONMENT")

scripts = []

for path in (REV / "13_Source_Code").rglob("*"):

    if not path.is_file():
        continue

    if path.suffix.lower() not in {
        ".py", ".ps1", ".ipynb"
    }:
        continue

    relative = path.relative_to(REV / "13_Source_Code")
    destination = CODE / relative

    destination.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    shutil.copy2(path, destination)

    if sha256(path) != sha256(destination):
        raise ValueError(f"Script copy failed: {path.name}")

    scripts.append({
        "Script": str(relative),
        "SHA256": sha256(path),
        "Bytes": path.stat().st_size
    })

check(len(scripts) > 0, "Source scripts preserved")

pd.DataFrame(scripts).to_csv(
    REPRO / "Source_Code_Manifest.csv",
    index=False
)

pd.DataFrame(verified).to_csv(
    REPRO / "Verified_Data_Manifest.csv",
    index=False
)

environment = {
    "Python_version": sys.version,
    "Platform": platform.platform(),
    "Pandas": pd.__version__,
    "NumPy": np.__version__,
    "Generated": datetime.now().isoformat()
}

try:

    import torch

    environment["PyTorch"] = torch.__version__
    environment["CUDA_version"] = torch.version.cuda
    environment["CUDA_available"] = torch.cuda.is_available()

    if torch.cuda.is_available():
        environment["GPU"] = torch.cuda.get_device_name(0)

except ImportError:
    environment["PyTorch"] = "Unavailable"

with open(
    REPRO / "Software_Environment.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(environment, file, indent=4)

requirements = subprocess.run(
    [sys.executable, "-m", "pip", "freeze"],
    capture_output=True,
    text=True,
    check=True
)

(REPRO / "requirements.txt").write_text(
    requirements.stdout,
    encoding="utf-8"
)

readme = """
DiMT-Net journal revision research package

Analytical panel
2000–2024, 4,457 country-years, 179 countries.

Primary regression sample
3,955 country-years, 170 countries.

Forecasting development period
2005–2021, 3,025 sequences.

Forecasting evaluation period
2022–2024, 536 sequences and 1,608 target records.

Primary platform index
A2_Corrected, standardised using the analytical panel.

Interpretation
The econometric estimates describe conditional associations.
Coefficient attenuation does not establish causal mediation.
Forecasting comparisons assess incremental predictive information.
The evaluation period was previously examined in the original study.

Package contents
01_Final_Audit
02_Publication_Figures
03_Publication_Tables
04_Supplementary_Material
05_Reproducibility

Reproducibility scope
This package preserves analysis scripts, selected verified result
sources, publication tables, figure exports and environment records.

The original analytical datasets, model checkpoints and full
prediction archives may require separate access.

Scripts may depend on the original local directory structure.
Review paths and data redistribution permissions before public release.

This archive has not been independently rerun in a clean environment.
"""

(REPRO / "README.txt").write_text(
    readme.strip(),
    encoding="utf-8"
)

# --------------------------------------------------------
# PACKAGE CHECKSUMS AND ZIP
# --------------------------------------------------------

print("\nGENERATING FINAL PACKAGE CHECKSUMS")

checksum_path = REPRO / "Package_SHA256.csv"

files = []

for path in sorted(PACKAGE.rglob("*")):

    if not path.is_file():
        continue

    if path == checksum_path:
        continue

    if path.name.startswith("~$"):
        continue

    files.append({
        "Relative_path": str(path.relative_to(PACKAGE)),
        "Bytes": path.stat().st_size,
        "SHA256": sha256(path)
    })

pd.DataFrame(files).to_csv(
    checksum_path,
    index=False
)

print("Files hashed:", len(files))

archive = REV / "DiMTNet_Final_Publication_Package.zip"

with zipfile.ZipFile(
    archive,
    "w",
    compression=zipfile.ZIP_DEFLATED,
    compresslevel=6
) as z:

    for item in files:

        path = PACKAGE / item["Relative_path"]

        z.write(
            path,
            arcname=path.relative_to(REV).as_posix()
        )

    z.write(
        checksum_path,
        arcname=checksum_path.relative_to(REV).as_posix()
    )

print("\nVERIFYING COMPRESSED ARCHIVE")

with zipfile.ZipFile(archive, "r") as z:

    bad_file = z.testzip()

    if bad_file is not None:
        raise ValueError(f"Corrupted ZIP entry: {bad_file}")

    check(
        len(z.namelist()) == len(files) + 1,
        "ZIP entry count"
    )

    for item in files:

        path = PACKAGE / item["Relative_path"]
        key = path.relative_to(REV).as_posix()

        digest = hashlib.sha256(z.read(key)).hexdigest()

        if digest != item["SHA256"]:
            raise ValueError(f"ZIP hash mismatch: {key}")

print("PASS | All archived file hashes verified")

archive_hash = sha256(archive)

(REV / "DiMTNet_Final_Publication_Package_SHA256.txt").write_text(
    archive_hash + "  " + archive.name + "\n",
    encoding="utf-8"
)

print("\n" + "=" * 95)
print("FINAL PUBLICATION PACKAGE SUMMARY")
print("=" * 95)

print("Verified statistical sources:", len(verified))
print("Main publication tables:", 6)
print("Supplementary tables:", 3)
print("Excel worksheets:", 10)
print("Figure exports verified:", len(figures))
print("Reviewer evidence entries:", len(evidence))
print("Source scripts archived:", len(scripts))
print("Package files hashed:", len(files))
print("Forecasting models verified:", len(ranking))
print("Joint models verified:", len(joint))
print("Dynamic models verified:", len(dynamic))
print("Models retrained: 0")
print("Regressions re-estimated: 0")

print("\nFINAL FORECASTING RESULTS")

print(
    ranking.sort_values("RMSE_rank")[[
        "RMSE_rank", "Model",
        "Mean_MAE", "Mean_RMSE", "Mean_R2"
    ]].head(10).to_string(index=False)
)

print("\nFINAL FILES")
print("Workbook:", workbook_path)
print("Publication package:", PACKAGE)
print("ZIP archive:", archive)
print("ZIP size MB:", round(archive.stat().st_size / 1048576, 2))
print("ZIP SHA256:", archive_hash)

print("\nPASS: PUBLICATION PACKAGE INTEGRITY VERIFIED")
print("Clean-environment replication remains untested.")
print("=" * 95)
print("STEP 35C COMPLETED")
print("=" * 95)
