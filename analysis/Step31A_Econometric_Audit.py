from pathlib import Path
import ast

REV = Path(
    r"E:\Haque-Dissertation\DiMT-Net_Journal_Revision"
)

SOURCE = REV / "13_Source_Code"

OUT = REV / "00_Project_Audit"

OUT.mkdir(parents=True, exist_ok=True)

REPORT = OUT / "Step31A_Econometric_Implementation_Audit.txt"

report = []

def output(text=""):
    print(text)
    report.append(str(text))

output("=" * 85)
output("STEP 31A: ECONOMETRIC IMPLEMENTATION AUDIT")
output("=" * 85)

patterns = [
    "Step09*.py",
    "Step14*.py",
    "Step17*.py",
    "Step18*.py",
    "Step19*.py"
]

files = []

for pattern in patterns:
    files.extend(sorted(SOURCE.glob(pattern)))

output(f"Matching scripts: {len(files)}")

for file in files:
    output(file.name)

if not files:
    raise FileNotFoundError(
        "No econometric scripts found."
    )

keywords = [
    "read_csv",
    "read_excel",
    "controls",
    "control_vars",
    "outcomes",
    "components",
    "dropna",
    "a2_corrected",
    "ln_gdp",
    "ln_population",
    "asinh",
    "internet_users_pct",
    "mobile_subs",
    "v2x_polyarchy",
    "v2x_corr",
    "get_dummies",
    "cov_cluster_2groups",
    "matrix_rank",
    "year_c",
    "year_center",
    "country_trend",
    "sm.ols",
    "add_constant",
    "strict_sample",
    "3955"
]

for file in files:

    text = file.read_text(encoding="utf-8-sig")

    lines = text.splitlines()

    tree = ast.parse(text)

    output()
    output("=" * 85)
    output(f"SCRIPT: {file.name}")
    output(f"Total lines: {len(lines)}")
    output("=" * 85)

    output("\nFUNCTIONS")

    for node in tree.body:

        if isinstance(node, ast.FunctionDef):

            output(
                f"Lines {node.lineno}-{node.end_lineno}: "
                f"{node.name}"
            )

    output("\nIMPORTANT CONFIGURATION AND MODEL LINES")

    for i, line in enumerate(lines, start=1):

        if any(
            keyword in line.lower()
            for keyword in keywords
        ):
            output(f"{i:04d} | {line}")

    if file.name.startswith(("Step14", "Step17")):

        full_copy = OUT / (
            "Step31A_" + file.stem + ".txt"
        )

        full_copy.write_text(
            "\n".join(
                f"{i:04d} | {line}"
                for i, line in enumerate(
                    lines,
                    start=1
                )
            ),
            encoding="utf-8"
        )

        output(f"\nFull source copy saved: {full_copy}")

output()
output("=" * 85)
output("AVAILABLE ECONOMETRIC DATA FILES")
output("=" * 85)

for directory in [
    REV / "01_Data",
    REV / "02_Index_Validation",
    REV / "03_Econometric_Analysis",
    REV / "04_Endogeneity_Robustness",
    REV / "05_Joint_Regression_Models"
]:

    if directory.exists():

        output(f"\nDIRECTORY: {directory.name}")

        for file in sorted(directory.rglob("*.csv")):

            output(str(file.relative_to(REV)))

output()
output("=" * 85)
output("STEP 31A COMPLETED")
output("=" * 85)

REPORT.write_text(
    "\n".join(report),
    encoding="utf-8"
)

print("\nAudit saved:", REPORT)
