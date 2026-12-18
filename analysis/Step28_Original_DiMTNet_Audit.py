import json
import pandas as pd
from pathlib import Path

BASE = Path(r"E:\Haque-Dissertation")

REV = BASE / "DiMT-Net_Journal_Revision"

OUT = REV / "00_Project_Audit"

TABLES = BASE / "analysis_outputs" / "ai_models" / "tables"

keywords = [
    "class dimt",
    "nn.gru",
    "hidden_size",
    "hidden_dim",
    "aux_weight",
    "lambda_aux",
    "loss_aux",
    "auxiliary_loss",
    "loss_primary",
    "nn.mseloss",
    "smoothl1loss",
    "adamw",
    "torch.optim.adam",
    "weight_decay",
    "batch_size",
    "patience",
    "early_stopping",
    "max_epochs",
    "dropout",
    "no_gate",
    "nogate",
    "no_attention",
    "use_attention",
    "use_gate",
    "final06_dimtnet",
    "dimtnet_best",
    "ablation",
    "layernorm",
    "clip_grad_norm",
    "y_primary_scaled_train"
]

print("=" * 85)
print("STEP 28: ORIGINAL DiMT-Net IMPLEMENTATION AUDIT")
print("=" * 85)

extracted = []
inventory = []

for notebook in sorted(BASE.glob("*.ipynb")):

    print("\nNOTEBOOK:", notebook.name)

    with notebook.open(
        encoding="utf-8-sig"
    ) as f:

        nb = json.load(f)

    print("Total cells:", len(nb["cells"]))

    count = 0

    for i, cell in enumerate(nb["cells"]):

        if cell["cell_type"] != "code":
            continue

        source = "".join(cell["source"])
        lower = source.lower()

        matches = [
            keyword for keyword in keywords
            if keyword in lower
        ]

        if matches:

            count += 1

            inventory.append({
                "Notebook": notebook.name,
                "Cell": i,
                "Characters": len(source),
                "Keyword_count": len(matches),
                "Keywords": ", ".join(matches)
            })

            print(
                f"\nCell {i} | "
                f"{len(source)} characters | "
                f"{len(matches)} matches"
            )

            print(", ".join(matches))

            extracted.append(
                "\n" + "=" * 85 +
                f"\nNOTEBOOK: {notebook.name}" +
                f"\nCELL: {i}\n" +
                "=" * 85 +
                "\n" + source + "\n"
            )

    print("\nRelevant cells:", count)

code_output = OUT / "Step28_Original_DiMTNet_Code.txt"

code_output.write_text(
    "\n".join(extracted),
    encoding="utf-8"
)

pd.DataFrame(inventory).to_csv(
    OUT / "Step28_Original_DiMTNet_Cell_Inventory.csv",
    index=False
)

print("\n" + "=" * 85)
print("ORIGINAL TRAINING AND TUNING OUTPUTS")
print("=" * 85)

files = [
    "DiMTNet_validation_tuning.csv",
    "DiMTNet_ablation_validation_summary.csv",
    "DiMTNet_ablation_validation_runs.csv",
    "DiMTNet_final_attention_check_summary.csv",
    "DiMTNet_final_attention_check_runs.csv",
    "FINAL_DiMTNet_ablation_uncertainty.csv",
    "Benchmark05_GRU_validation_tuning.csv",
    "Final_model_refit_manifest.csv"
]

tables_report = []

for filename in files:

    file = TABLES / filename

    print("\n" + "-" * 75)
    print(filename)

    if not file.exists():

        print("FILE NOT FOUND")
        continue

    df = pd.read_csv(file)

    print("Dimensions:", df.shape)
    print("Columns:", list(df.columns))

    if len(df) <= 20:

        print(df.to_string(index=False))

    else:

        print(df.head(5).to_string(index=False))

    tables_report.append(
        "\n" + "=" * 85 +
        f"\n{filename}\n" +
        "=" * 85 +
        "\n" + df.to_string(index=False) + "\n"
    )

tables_output = OUT / "Step28_Original_Training_Results.txt"

tables_output.write_text(
    "\n".join(tables_report),
    encoding="utf-8"
)

combined_output = OUT / "Step28_Complete_Architecture_Audit.txt"

combined_output.write_text(
    "\n".join(extracted) +
    "\n\n" +
    "\n".join(tables_report),
    encoding="utf-8"
)

print("\n" + "=" * 85)
print("SUMMARY")
print("=" * 85)

print("Total relevant cells:", len(extracted))
print("Training tables located:", len(tables_report))
print("Extracted code:", code_output)
print("Training results:", tables_output)
print("Combined audit:", combined_output)

print("Models trained: 0")
print("Original files modified: 0")

print("=" * 85)
print("STEP 28 COMPLETED")
print("=" * 85)
