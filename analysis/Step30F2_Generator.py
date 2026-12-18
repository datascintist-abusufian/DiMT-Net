from pathlib import Path

REV = Path(
    r"E:\Haque-Dissertation\DiMT-Net_Journal_Revision"
)

SOURCE = (
    REV / "13_Source_Code" /
    "Step30C_Hidden_Size_Sensitivity.py"
)

DESTINATION = (
    REV / "13_Source_Code" /
    "Step30F2_Extended_Training.py"
)

source = SOURCE.read_text(encoding="utf-8-sig")

def replace_once(text, old, new):
    if text.count(old) != 1:
        raise RuntimeError(
            f"Expected exactly one occurrence of: {old}"
        )
    return text.replace(old, new, 1)

# Preserve Step30C and redirect all new outputs.

source = source.replace(
    "Step30C_Original_Hidden_Size",
    "Step30F_Extended_Budget"
)

source = source.replace(
    "Step30C_Extracted_Training.txt",
    "Step30F2_Extracted_Training.txt"
)

source = source.replace(
    "Step30C_Individual_Runs.csv",
    "Step30F2_Individual_Runs.csv"
)

source = source.replace(
    "STEP 30C: ORIGINAL DiMT-Net HIDDEN-SIZE SENSITIVITY",
    "STEP 30F.2: EXTENDED TRAINING-BUDGET SENSITIVITY"
)

# Retain the original training implementation.
# Replace only the maximum epoch budget.

marker = "WIDTHS = [16, 32, 64, 256]"

replacement = '''
environment["MAX_EPOCHS"] = 600

assert environment["PATIENCE"] == 30
assert environment["MAX_EPOCHS"] == 600

ORIGINAL_RESULTS = (
    REVISION / "07_Hyperparameter_Sensitivity" /
    "Step30C_Original_Hidden_Size"
)

AUDIT_FILE = (
    RESULTS / "Step30F1_Convergence_Audit.csv"
)

audit = pd.read_csv(AUDIT_FILE)

if len(audit) != 10:
    raise ValueError("Expected ten affected runs.")

if audit["Run_ID"].duplicated().any():
    raise ValueError("Duplicate affected runs.")

affected_ids = set(audit["Run_ID"])

print("\\nEXTENDED TRAINING CONFIGURATION")
print("Maximum epochs:", environment["MAX_EPOCHS"])
print("Patience:", environment["PATIENCE"])
print("Affected runs:", len(affected_ids))
print("Original training results preserved: YES")
print("Test evaluation: DISABLED")

print("\\nSELECTED RUNS")

for identifier in sorted(affected_ids):
    print(identifier)

WIDTHS = [16, 32, 64]
'''

source = replace_once(source, marker, replacement)

source = replace_once(
    source,
    "total_runs = len(WIDTHS) * len(WEIGHTS) * len(SEEDS)",
    "total_runs = len(affected_ids)"
)

# Restrict training to the ten affected configurations.

old = '''            counter += 1

            run_id = f"H{width}_{label}_Seed{seed}"'''

new = '''            run_id = f"H{width}_{label}_Seed{seed}"

            if run_id not in affected_ids:
                continue

            counter += 1'''

source = replace_once(source, old, new)

# Verify reproduction of the original first 300 epochs.

marker = '''            targets = pd.DataFrame(
                run["target_records"]
            )'''

replacement = '''
            original_curve = pd.read_csv(
                ORIGINAL_RESULTS / run_id /
                "Learning_Curves.csv"
            ).sort_values("Epoch")

            extended_curve = curves.sort_values("Epoch")

            first300 = extended_curve[
                extended_curve["Epoch"] <= 300
            ].copy()

            if len(first300) != 300:
                raise RuntimeError(
                    f"{run_id}: first 300 epochs unavailable."
                )

            if not np.array_equal(
                first300["Epoch"].to_numpy(),
                original_curve["Epoch"].to_numpy()
            ):
                raise RuntimeError(
                    f"{run_id}: epoch alignment mismatch."
                )

            curve_difference = np.abs(
                first300["Validation_RMSE"].to_numpy() -
                original_curve["Validation_RMSE"].to_numpy()
            )

            maximum_curve_difference = float(
                curve_difference.max()
            )

            mean_curve_difference = float(
                curve_difference.mean()
            )

            original_record = audit.loc[
                audit["Run_ID"] == run_id
            ].iloc[0]

            original_rmse = float(
                original_record["Original_RMSE"]
            )

            original_best_epoch = int(
                original_record["Best_epoch"]
            )

            reproduced_original_rmse = float(
                first300.loc[
                    first300["Epoch"] == original_best_epoch,
                    "Validation_RMSE"
                ].iloc[0]
            )

            reproduction_difference = abs(
                reproduced_original_rmse - original_rmse
            )

            print("\\nFIRST 300 EPOCH REPRODUCTION")
            print("Original RMSE:", original_rmse)
            print("Reproduced RMSE:", reproduced_original_rmse)
            print("Maximum curve difference:", maximum_curve_difference)
            print("Selected epoch difference:", reproduction_difference)

            if (
                maximum_curve_difference > 1e-5
                or reproduction_difference > 1e-5
            ):
                extended_curve.to_csv(
                    folder / "Reproduction_Investigation.csv",
                    index=False
                )
                raise RuntimeError(
                    f"{run_id}: original learning curve mismatch."
                )

            print("First 300 epochs reproduction: PASS")

            targets = pd.DataFrame(
                run["target_records"]
            )'''

source = replace_once(source, marker, replacement)

# Include extended-budget comparison metrics.

marker = '''                "Source_SHA256": source_hash'''

replacement = '''                "Original_RMSE": original_rmse,
                "Original_best_epoch": original_best_epoch,
                "Extended_RMSE": rmse,
                "RMSE_gain": original_rmse - rmse,
                "RMSE_gain_pct":
                    100 * (original_rmse - rmse) / original_rmse,
                "Maximum_curve_difference":
                    maximum_curve_difference,
                "Mean_curve_difference":
                    mean_curve_difference,
                "Reproduction_difference":
                    reproduction_difference,
                "First300_verified": True,
                "Best_after_300":
                    int(run["best_epoch"]) > 300,
                "Reached_600":
                    int(run["epoch"]) >= 600,
                "Maximum_epochs": 600,
                "Source_SHA256": source_hash'''

source = replace_once(source, marker, replacement)

# Ensure resumable runs belong to this experiment.

marker = '''                    and int(previous.iloc[0]["Seed"]) == seed'''

replacement = '''                    and int(previous.iloc[0]["Maximum_epochs"]) == 600
                    and str(previous.iloc[0]["First300_verified"]).lower() == "true"
                    and int(previous.iloc[0]["Seed"]) == seed'''

source = replace_once(source, marker, replacement)

# Replace the original 24-run aggregation.

marker = "results = pd.DataFrame(all_results)"

if source.count(marker) != 1:
    raise RuntimeError("Aggregation marker mismatch.")

source = source.split(marker, 1)[0]

source += '''

results = pd.DataFrame(all_results)

if len(results) != 10:
    raise RuntimeError("Expected ten extended training runs.")

if set(results["Run_ID"]) != affected_ids:
    raise RuntimeError("Extended run identification mismatch.")

if results["Run_ID"].duplicated().any():
    raise RuntimeError("Duplicate extended run.")

if not results["First300_verified"].astype(
    str
).str.lower().eq("true").all():
    raise RuntimeError("Original epoch verification failed.")

if (results["Mean_RMSE"] >
    results["Original_RMSE"] + 1e-5).any():
    raise RuntimeError(
        "Extended training returned a worse best checkpoint."
    )

save_csv(
    results,
    RESULTS / "Step30F2_Individual_Runs.csv"
)

summary = results.groupby(
    ["Hidden_size", "Auxiliary"],
    as_index=False
).agg(
    Runs=("Seed", "size"),
    Original_RMSE=("Original_RMSE", "mean"),
    Extended_RMSE=("Extended_RMSE", "mean"),
    Mean_gain_pct=("RMSE_gain_pct", "mean"),
    Mean_best_epoch=("Best_epoch", "mean"),
    Mean_epochs_run=("Epochs_run", "mean"),
    Mean_training_RMSE=("Training_RMSE", "mean"),
    Mean_gap=("Generalisation_gap", "mean"),
    Improved_after_300=("Best_after_300", "sum"),
    Reached_600=("Reached_600", "sum")
)

save_csv(
    summary,
    RESULTS / "Step30F2_Extended_Summary.csv"
)

print("\\n" + "=" * 100)
print("EXTENDED TRAINING RESULTS")
print("=" * 100)

print(
    results[
        [
            "Run_ID",
            "Original_best_epoch",
            "Best_epoch",
            "Epochs_run",
            "Original_RMSE",
            "Extended_RMSE",
            "RMSE_gain_pct",
            "Generalisation_gap"
        ]
    ].round(7).to_string(index=False)
)

print("\\n" + "=" * 100)
print("FIRST 300 EPOCH REPRODUCTION")
print("=" * 100)

print(
    results[
        [
            "Run_ID",
            "Maximum_curve_difference",
            "Reproduction_difference",
            "First300_verified"
        ]
    ].to_string(index=False)
)

print("\\n" + "=" * 100)
print("HIDDEN-SIZE SUMMARY FOR AFFECTED RUNS")
print("=" * 100)

print(summary.round(7).to_string(index=False))

print("\\nFINAL SUMMARY")

print("Extended runs completed:", len(results))

print(
    "First 300 epochs verified:",
    int(results["First300_verified"].astype(
        str
    ).str.lower().eq("true").sum())
)

print(
    "Best epoch after 300:",
    int(results["Best_after_300"].sum())
)

print(
    "Reached 600 epoch limit:",
    int(results["Reached_600"].sum())
)

print(
    "Mean RMSE improvement (%):",
    results["RMSE_gain_pct"].mean()
)

print(
    "Maximum RMSE improvement (%):",
    results["RMSE_gain_pct"].max()
)

print(
    "Maximum curve reproduction difference:",
    results["Maximum_curve_difference"].max()
)

print("Original results preserved: YES")
print("Test observations evaluated: 0")

print("Results saved:", RESULTS)
print("Checkpoints saved:", CHECKPOINTS)

print("=" * 100)
print("STEP 30F.2 COMPLETED")
print("=" * 100)
'''

compile(source, str(DESTINATION), "exec")

DESTINATION.write_text(
    source,
    encoding="utf-8"
)

print("=" * 80)
print("STEP 30F.2 TRAINING SCRIPT GENERATED")
print("=" * 80)
print("Original Step30C script preserved.")
print("Selected configurations: 10")
print("Original epoch limit: 300")
print("Extended epoch limit: 600")
print("Early stopping patience: 30")
print("First 300 epoch verification enabled.")
print("Separate checkpoint directory enabled.")
print("Test evaluation disabled.")
print("Script:", DESTINATION)
print("=" * 80)
