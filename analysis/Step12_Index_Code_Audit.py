from pathlib import Path

BASE = Path(r"E:\Haque-Dissertation")
REV = BASE / "DiMT-Net_Journal_Revision"

source = BASE / "build_panel.py"

text = source.read_text(
    encoding="utf-8-sig",
    errors="replace"
)

lines = text.splitlines()

keywords = [
    "platform_intensity",
    "online_media_use",
    "sm_campaign_use",
    "sm_mobilisation_public",
    "polar_political",
    "polar_society",
    "party_hate_speech",
    "disinfo_government",
    "disinfo_parties",
    "disinfo_foreign",
    "v2cacamps",
    "v2smpolsoc",
    "v2smpolhate",
    "v2smonex",
    "v2smcamp",
    "v2smorgavgact",
    "v2smgovdom",
    "v2smpardom",
    "v2smfordom",
    "zscore",
    "z_score",
    "standardize",
    "standardise",
    ".std(",
    "ddof",
    "reverse"
]

selected = set()

for i, line in enumerate(lines):

    if any(k.lower() in line.lower() for k in keywords):

        start = max(0, i - 3)
        end = min(len(lines), i + 5)

        selected.update(range(start, end))

report = []

report.append("=" * 75)
report.append("STEP 12: ORIGINAL VARIABLE AND INDEX CONSTRUCTION")
report.append("=" * 75)
report.append(f"Source: {source}")
report.append(f"Total source lines: {len(lines)}")
report.append(f"Selected lines: {len(selected)}")

previous = -2

for i in sorted(selected):

    if i > previous + 1:
        report.append("\n" + "-" * 75)

    report.append(f"{i+1:04d} | {lines[i]}")

    previous = i

output = (
    REV / "00_Project_Audit" /
    "Step12_Index_Construction_Audit.txt"
)

output.write_text(
    "\n".join(report),
    encoding="utf-8"
)

print("\n".join(report))
print("\nAudit saved:", output)
print("\nSTEP 12 COMPLETED")
