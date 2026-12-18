import sys
import subprocess
import pandas as pd
import numpy as np

from pathlib import Path

BASE = Path(r"E:\Haque-Dissertation")
REV = BASE / "DiMT-Net_Journal_Revision"

SOURCE = REV / "13_Source_Code"

ORIGINAL = SOURCE / "Step26_Residual_GRU.py"

OUT = REV / "07_Hyperparameter_Sensitivity" / "Step27_Hidden_Size"

MODEL_ROOT = REV / "12_Trained_Models" / "Step27_Hidden_Size"

LOG_ROOT = REV / "14_Execution_Logs" / "Step27_Hidden_Size"

SCRIPT_ROOT = SOURCE / "Step27_Hidden_Size"

for folder in [OUT, MODEL_ROOT, LOG_ROOT, SCRIPT_ROOT]:
    folder.mkdir(parents=True, exist_ok=True)

if not ORIGINAL.exists():
    raise FileNotFoundError(
        f"Original Step 26 script missing: {ORIGINAL}"
    )

source = ORIGINAL.read_text(encoding="utf-8-sig")

hidden_sizes = [16, 32, 64, 128, 256]

expected_models = {
    "M1_History",
    "M2_History_Controls",
    "M3_All_NoAux",
    "M4_All_Aux",
    "M5_History_Controls_Aux"
}

expected_seeds = {42, 123, 2024}

print("=" * 90)
print("STEP 27: HIDDEN-SIZE SENSITIVITY ANALYSIS")
print("=" * 90)

print("Hidden sizes:", hidden_sizes)
print("Architectures:", len(expected_models))
print("Seeds:", sorted(expected_seeds))
print("Total experimental runs: 75")
print("Existing runs reused: 30")
print("New training runs: 45")
print("Test evaluation: DISABLED")

def validate_runs(path):

    if not path.exists():
        return False

    try:

        runs = pd.read_csv(path)

        if len(runs) != 15:
            return False

        if set(runs["Model"]) != expected_models:
            return False

        if runs.duplicated(["Model", "Seed"]).any():
            return False

        for model in expected_models:

            seeds = set(
                runs.loc[
                    runs["Model"] == model,
                    "Seed"
                ]
            )

            if seeds != expected_seeds:
                return False

        if not np.isfinite(
            runs[
                ["Mean_RMSE", "Mean_MAE", "Mean_R2"]
            ].to_numpy()
        ).all():
            return False

        return True

    except Exception:
        return False

def output_folder(hidden):

    if hidden == 64:

        return (
            REV / "08_Ablation_Analysis" /
            "Step26_Residual_GRU"
        )

    return OUT / f"H{hidden}"

existing = output_folder(64) / "Step26_Individual_Runs.csv"

if not validate_runs(existing):
    raise ValueError(
        "Existing 64-unit experiment verification failed."
    )

print("\nExisting 64-unit results verified: PASS")

# Each replacement must occur exactly once.

def replace_once(text, old, new):

    if text.count(old) != 1:
        raise ValueError(
            f"Expected source code pattern missing: {old}"
        )

    return text.replace(old, new, 1)

for hidden in hidden_sizes:

    print("\n" + "=" * 90)
    print("HIDDEN SIZE:", hidden)
    print("=" * 90, flush=True)

    folder = output_folder(hidden)

    if hidden in [16, 64]:

        existing_file = folder / "Step26_Individual_Runs.csv"

        if not validate_runs(existing_file):
            raise RuntimeError(
                f"Existing H{hidden} verification failed."
            )

        print(
            f"Reusing verified H{hidden} results. No retraining.",
            flush=True
        )

        continue

    folder.mkdir(parents=True, exist_ok=True)

    model_folder = MODEL_ROOT / f"H{hidden}"
    model_folder.mkdir(parents=True, exist_ok=True)

    result_file = folder / "Step26_Individual_Runs.csv"

    if (
        validate_runs(result_file)
        and (folder / "Step26_Learning_Curves.csv").exists()
        and (folder / "Step26_Model_Summary.csv").exists()
        and (folder / "Step26_Validation_Predictions.csv").exists()
        and (folder / "Step26_Target_Metrics.csv").exists()
        and len(list(model_folder.glob("*.pt"))) == 15
    ):

        print("Completed experiment detected. Reusing results.")
        continue

    modified = source

    modified = replace_once(
        modified,
        "HIDDEN = 64",
        f"HIDDEN = {hidden}"
    )

    modified = replace_once(
        modified,
        'OUT = REV / "08_Ablation_Analysis" / "Step26_Residual_GRU"',
        f'OUT = Path(r"{folder}")'
    )

    modified = replace_once(
        modified,
        'MODELS = REV / "12_Trained_Models" / "Step26_Residual_GRU"',
        f'MODELS = Path(r"{model_folder}")'
    )

    modified = modified.replace(
        "STEP 26:",
        f"STEP 27 HIDDEN {hidden}:"
    )

    modified = modified.replace(
        "STEP 26 COMPLETED",
        f"STEP 27 HIDDEN {hidden} COMPLETED"
    )

    generated = SCRIPT_ROOT / f"Step27_Train_H{hidden}.py"

    generated.write_text(
        modified,
        encoding="utf-8"
    )

    logfile = LOG_ROOT / f"Step27_H{hidden}.txt"

    print("Generated training script:", generated)
    print("Output folder:", folder)
    print("Starting training...", flush=True)

    with logfile.open(
        "w",
        encoding="utf-8"
    ) as log:

        process = subprocess.Popen(
            [sys.executable, "-u", str(generated)],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace"
        )

        for line in process.stdout:

            print(line, end="", flush=True)
            log.write(line)
            log.flush()

        return_code = process.wait()

    print(
        f"Hidden size {hidden} subprocess exit code: {return_code}",
        flush=True
    )

    if return_code != 0:

        log_text = logfile.read_text(
            encoding="utf-8",
            errors="replace"
        )

        prediction_file = (
            folder / "Step26_Validation_Predictions.csv"
        )

        expected_files = [
            "Step26_Individual_Runs.csv",
            "Step26_Learning_Curves.csv",
            "Step26_Matched_Comparisons.csv",
            "Step26_Model_Summary.csv",
            "Step26_Target_Metrics.csv",
            "Step26_Validation_Predictions.csv"
        ]

        files_ok = all(
            (folder / f).exists() and
            (folder / f).stat().st_size > 0
            for f in expected_files
        )

        checkpoints_ok = (
            len(list(model_folder.glob("*.pt"))) == 15
        )

        completion_ok = (
            f"STEP 27 HIDDEN {hidden} COMPLETED"
            in log_text
        )

        predictions_ok = False

        if prediction_file.exists():

            p = pd.read_csv(prediction_file)

            predictions_ok = (
                len(p) == 24165
                and set(p["target_year"]) == {2019, 2020, 2021}
                and not p.duplicated([
                    "Model", "Seed", "Target",
                    "iso3", "target_year"
                ]).any()
                and np.isfinite(
                    p[["Actual", "Predicted"]].to_numpy()
                ).all()
            )

        if (
            validate_runs(result_file)
            and files_ok
            and checkpoints_ok
            and completion_ok
            and predictions_ok
            and "Traceback (most recent call last)" not in log_text
        ):

            print(
                "WARNING: Non-zero subprocess exit after completion. "
                "Saved numerical outputs passed verification. "
                "Continuing with remaining experiments.",
                flush=True
            )

        else:

            raise RuntimeError(
                f"Experiment H{hidden} incomplete. "
                f"Exit code {return_code}. See {logfile}"
            )

    if not validate_runs(result_file):

        raise ValueError(
            f"Invalid training results for hidden size {hidden}."
        )

    print(
        f"\nHidden size {hidden}: 15/15 runs completed.",
        flush=True
    )

# Consolidate all five hidden-size experiments.

all_runs = []
all_curves = []
all_targets = []
all_predictions = []

for hidden in hidden_sizes:

    folder = output_folder(hidden)

    runs = pd.read_csv(
        folder / "Step26_Individual_Runs.csv"
    )

    curves = pd.read_csv(
        folder / "Step26_Learning_Curves.csv"
    )

    targets = pd.read_csv(
        folder / "Step26_Target_Metrics.csv"
    )

    predictions = pd.read_csv(
        folder / "Step26_Validation_Predictions.csv"
    )

    if set(predictions["target_year"]) != {2019, 2020, 2021}:
        raise ValueError("Unexpected validation years.")

    if len(predictions) != 15 * 537 * 3:
        raise ValueError(
            f"Prediction count mismatch: H{hidden}"
        )

    for table in [runs, curves, targets, predictions]:
        table["Hidden_size"] = hidden

    all_runs.append(runs)
    all_curves.append(curves)
    all_targets.append(targets)
    all_predictions.append(predictions)

runs = pd.concat(all_runs, ignore_index=True)
curves = pd.concat(all_curves, ignore_index=True)
targets = pd.concat(all_targets, ignore_index=True)
predictions = pd.concat(all_predictions, ignore_index=True)

if len(runs) != 75:
    raise ValueError("Expected 75 training runs.")

if runs.duplicated(
    ["Hidden_size", "Model", "Seed"]
).any():
    raise ValueError("Duplicate experimental configurations.")

runs.to_csv(
    OUT / "Step27_All_75_Runs.csv",
    index=False
)

curves.to_csv(
    OUT / "Step27_All_Learning_Curves.csv",
    index=False
)

targets.to_csv(
    OUT / "Step27_All_Target_Metrics.csv",
    index=False
)

predictions.to_csv(
    OUT / "Step27_All_Validation_Predictions.csv",
    index=False
)

summary = (
    runs.groupby(
        ["Model", "Hidden_size"],
        as_index=False
    )
    .agg(
        Seeds=("Seed", "count"),
        Parameters=("Parameters", "first"),
        Mean_best_epoch=("Best_epoch", "mean"),
        Median_best_epoch=("Best_epoch", "median"),
        Mean_training_RMSE=("Training_RMSE", "mean"),
        Mean_MAE=("Mean_MAE", "mean"),
        SD_MAE=("Mean_MAE", "std"),
        Mean_RMSE=("Mean_RMSE", "mean"),
        SD_RMSE=("Mean_RMSE", "std"),
        Mean_R2=("Mean_R2", "mean"),
        SD_R2=("Mean_R2", "std"),
        Mean_gap=("Generalisation_gap", "mean")
    )
    .sort_values("Mean_RMSE")
    .reset_index(drop=True)
)

summary.insert(
    0,
    "Rank",
    np.arange(1, len(summary) + 1)
)

references = pd.read_csv(
    REV / "06_ML_Benchmarks" /
    "Step25_Matched_AR" /
    "Step25_Validation_Ranking.csv"
).set_index("Model")

for label, model in [
    ("Persistence", "Persistence"),
    ("AR3", "AR(3)"),
    ("Ridge", "Ridge_Residual_F2_History_Controls")
]:

    value = references.loc[model, "Mean_RMSE"]

    summary[f"Gain_vs_{label}_pct"] = (
        100 * (
            value - summary["Mean_RMSE"]
        ) / value
    )

summary.to_csv(
    OUT / "Step27_Hidden_Size_Summary.csv",
    index=False
)

best = (
    summary.sort_values("Mean_RMSE")
    .groupby("Model", as_index=False)
    .head(1)
    .sort_values("Mean_RMSE")
)

best.to_csv(
    OUT / "Step27_Best_Per_Architecture.csv",
    index=False
)

comparison = summary.pivot(
    index="Hidden_size",
    columns="Model",
    values="Mean_RMSE"
)

comparison.to_csv(
    OUT / "Step27_RMSE_Comparison_Matrix.csv"
)

# Matched comparisons across each hidden size.

effects = []

for hidden in hidden_sizes:

    subset = runs[
        runs["Hidden_size"] == hidden
    ]

    for base, extended, description in [

        (
            "M3_All_NoAux",
            "M4_All_Aux",
            "Auxiliary_with_all_inputs"
        ),

        (
            "M2_History_Controls",
            "M5_History_Controls_Aux",
            "Auxiliary_without_digital_inputs"
        ),

        (
            "M2_History_Controls",
            "M3_All_NoAux",
            "Digital_feature_addition"
        ),

        (
            "M1_History",
            "M4_All_Aux",
            "Full_model_vs_history"
        )
    ]:

        first = (
            subset[subset["Model"] == base]
            .set_index("Seed")
            .sort_index()
        )

        second = (
            subset[subset["Model"] == extended]
            .set_index("Seed")
            .sort_index()
        )

        difference = (
            first["Mean_RMSE"] -
            second["Mean_RMSE"]
        )

        effects.append({
            "Hidden_size": hidden,
            "Comparison": description,
            "Baseline": base,
            "Extended": extended,
            "RMSE_difference": difference.mean(),
            "SD_difference": difference.std(ddof=1),
            "Gain_pct":
                100 * difference.mean() /
                first["Mean_RMSE"].mean(),
            "Seeds_improved":
                int((difference > 0).sum())
        })

effects = pd.DataFrame(effects)

effects.to_csv(
    OUT / "Step27_Matched_Ablation_Effects.csv",
    index=False
)

print("\n" + "=" * 100)
print("FINAL STEP 27 RESULTS")
print("=" * 100)

print("\nHIDDEN-SIZE RMSE COMPARISON\n")

print(comparison.round(7).to_string())

print("\nBEST CONFIGURATION PER ARCHITECTURE\n")

print(best[[
    "Model",
    "Hidden_size",
    "Parameters",
    "Mean_MAE",
    "Mean_RMSE",
    "SD_RMSE",
    "Mean_R2",
    "Median_best_epoch",
    "Mean_gap"
]].round(7).to_string(index=False))

print("\nTOP TEN VALIDATION CONFIGURATIONS\n")

print(summary.head(10)[[
    "Rank",
    "Model",
    "Hidden_size",
    "Mean_RMSE",
    "SD_RMSE",
    "Gain_vs_Persistence_pct",
    "Gain_vs_Ridge_pct"
]].round(7).to_string(index=False))

print("\nAUXILIARY SUPERVISION EFFECTS\n")

print(
    effects[
        effects["Comparison"].isin([
            "Auxiliary_with_all_inputs",
            "Auxiliary_without_digital_inputs"
        ])
    ][[
        "Hidden_size",
        "Comparison",
        "RMSE_difference",
        "Gain_pct",
        "Seeds_improved"
    ]].round(7).to_string(index=False)
)

print("\nFULL MODEL VERSUS HISTORY-ONLY MODEL\n")

print(
    effects[
        effects["Comparison"] == "Full_model_vs_history"
    ][[
        "Hidden_size",
        "RMSE_difference",
        "Gain_pct",
        "Seeds_improved"
    ]].round(7).to_string(index=False)
)

print("\nSUMMARY")

print("Total completed training runs:", len(runs))
print("Total configurations:", len(summary))
print("Best architecture:", summary.iloc[0]["Model"])
print("Best hidden size:", summary.iloc[0]["Hidden_size"])
print("Best validation RMSE:", summary.iloc[0]["Mean_RMSE"])
print("Test observations evaluated: 0")

print("\nResults saved:", OUT)

print("=" * 100)
print("STEP 27 COMPLETED")
print("=" * 100)
