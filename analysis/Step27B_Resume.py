from pathlib import Path

REV = Path(
    r"E:\Haque-Dissertation\DiMT-Net_Journal_Revision"
)

SOURCE = REV / "13_Source_Code"

original = SOURCE / "Step27_Hidden_Size_Sensitivity.py"

text = original.read_text(encoding="utf-8-sig")

old = '''    if return_code != 0:

        raise RuntimeError(
            f"Training failed for hidden size {hidden}. "
            f"See {logfile}"
        )'''

new = '''    print(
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
            )'''

if text.count(old) != 1:
    raise RuntimeError(
        "Expected error-handling block was not located."
    )

text = text.replace(old, new, 1)

# Explicitly protect previously completed results.

old_skip = '''    if hidden == 64:

        print("Reusing verified Step 26 results.")
        continue'''

new_skip = '''    if hidden in [16, 64]:

        existing_file = folder / "Step26_Individual_Runs.csv"

        if not validate_runs(existing_file):
            raise RuntimeError(
                f"Existing H{hidden} verification failed."
            )

        print(
            f"Reusing verified H{hidden} results. No retraining.",
            flush=True
        )

        continue'''

if text.count(old_skip) != 1:
    raise RuntimeError(
        "Expected experiment reuse block was not located."
    )

text = text.replace(old_skip, new_skip, 1)

text = text.replace(
    "Existing runs reused: 15",
    "Existing runs reused: 30"
)

text = text.replace(
    "New training runs: 60",
    "New training runs: 45"
)

recovered = SOURCE / "Step27B_Hidden_Size_Recovery.py"

recovered.write_text(text, encoding="utf-8")

print("=" * 75)
print("STEP 27B: RECOVERY SCRIPT CREATED")
print("=" * 75)
print("H16: Protected")
print("H64: Protected")
print("Remaining hidden sizes: 32, 128, 256")
print("Remaining training runs: 45")
print("Original script preserved.")
print("Recovery script:", recovered)
