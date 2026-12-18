from pathlib import Path
import ast
import gc
import hashlib
import os
import time
import numpy as np
import pandas as pd

REVISION = Path(r"E:\Haque-Dissertation\DiMT-Net_Journal_Revision")

SOURCE = (
    REVISION / "13_Source_Code" /
    "Step29_Original_Reproduction.py"
)

RESULTS = (
    REVISION / "07_Hyperparameter_Sensitivity" /
    "Step30C_Original_Hidden_Size"
)

CHECKPOINTS = (
    REVISION / "12_Trained_Models" /
    "Step30C_Original_Hidden_Size"
)

RESULTS.mkdir(parents=True, exist_ok=True)
CHECKPOINTS.mkdir(parents=True, exist_ok=True)

print("=" * 85)
print("STEP 30C: ORIGINAL DiMT-Net HIDDEN-SIZE SENSITIVITY")
print("=" * 85)

source = SOURCE.read_text(encoding="utf-8-sig")

source_hash = hashlib.sha256(
    source.encode("utf-8")
).hexdigest()

tree = ast.parse(source)

seed_loops = [
    node for node in tree.body
    if isinstance(node, ast.For)
    and isinstance(node.target, ast.Name)
    and node.target.id == "seed"
    and isinstance(node.iter, ast.Name)
    and node.iter.id == "SEEDS"
]

if len(seed_loops) != 1:
    raise RuntimeError("Cannot identify original seed loop.")

seed_loop = seed_loops[0]

lines = source.splitlines(keepends=True)

setup = "".join(lines[:seed_loop.lineno - 1])

marker = "    original = reference.loc[seed]"

if source.count(marker) != 1:
    raise RuntimeError("Training extraction marker mismatch.")

training = "".join(
    lines[seed_loop.lineno:]
).split(marker, 1)[0]

import textwrap

training = textwrap.dedent(training)

required = [
    "set_seed(seed)",
    "hidden_dim=HIDDEN_DIM",
    "AUX_WEIGHT * auxiliary_loss",
    "model.load_state_dict(best_state)",
    "observed_rmse",
    "training_rmses",
    "predictions.append",
    "target_records.append"
]

for item in required:
    if item not in training:
        raise RuntimeError(
            f"Missing original training instruction: {item}"
        )

for item in [
    "torch.save(",
    ".to_csv(",
    "X_neural_test",
    "Y_all_raw_test"
]:
    if item in training:
        raise RuntimeError(
            f"Unexpected instruction in training body: {item}"
        )

compiled_training = compile(
    training,
    "Step29_extracted_training",
    "exec"
)

print("Original training extraction: PASS")
print("Original source SHA256:", source_hash)
print("Training procedure preserved.")
print("H128 excluded from retraining.")
print("Test evaluation: DISABLED")

(RESULTS / "Step30C_Extracted_Training.txt").write_text(
    training,
    encoding="utf-8"
)

# Load the original setup without executing its training loop.
# Redirect output directory assignments before executing setup.

setup_tree = ast.parse(setup)

redirected = set()

for node in setup_tree.body:
    if isinstance(node, ast.Assign):
        for target in node.targets:
            if isinstance(target, ast.Name):
                if target.id in {"OUT", "MODELS"}:
                    destination = (
                        RESULTS if target.id == "OUT"
                        else CHECKPOINTS
                    )
                    node.value = ast.parse(
                        f"Path({str(destination)!r})",
                        mode="eval"
                    ).body
                    redirected.add(target.id)

if redirected != {"OUT", "MODELS"}:
    raise RuntimeError("Output redirection failed.")

ast.fix_missing_locations(setup_tree)

environment = {
    "__name__": "__main__",
    "__file__": str(SOURCE)
}

exec(
    compile(setup_tree, str(SOURCE), "exec"),
    environment
)

torch = environment["torch"]

assert environment["HIDDEN_DIM"] == 128
assert environment["AUX_WEIGHT"] == 0.25
assert environment["SEEDS"] == [42, 123, 2026]
assert environment["BATCH_SIZE"] == 64
assert environment["MAX_EPOCHS"] == 300
assert environment["PATIENCE"] == 30
assert environment["DROPOUT"] == 0.20
assert environment["LEARNING_RATE"] == 5e-4
assert environment["WEIGHT_DECAY"] == 1e-4

if not torch.cuda.is_available():
    raise RuntimeError("CUDA is unavailable.")

print("\nORIGINAL CONFIGURATION VERIFICATION: PASS")
print("GPU:", torch.cuda.get_device_name(0))

WIDTHS = [16, 32, 64, 256]
WEIGHTS = [0.00, 0.25]
SEEDS = [42, 123, 2026]

total_runs = len(WIDTHS) * len(WEIGHTS) * len(SEEDS)

print("Additional runs:", total_runs)

all_results = []
counter = 0

def save_csv(frame, path):
    temporary = path.with_suffix(".tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)

for width in WIDTHS:

    for weight in WEIGHTS:

        label = "Aux" if weight > 0 else "NoAux"

        for seed in SEEDS:

            counter += 1

            run_id = f"H{width}_{label}_Seed{seed}"

            print("\n" + "=" * 80)
            print(f"RUN {counter}/{total_runs} | {run_id}")
            print("=" * 80)

            folder = RESULTS / run_id
            folder.mkdir(parents=True, exist_ok=True)

            result_file = folder / "Run_Metrics.csv"

            checkpoint_file = CHECKPOINTS / f"{run_id}.pt"

            required_files = [
                result_file,
                checkpoint_file,
                folder / "Learning_Curves.csv",
                folder / "Target_Metrics.csv",
                folder / "Validation_Predictions.csv"
            ]

            if all(
                p.exists() and p.stat().st_size > 0
                for p in required_files
            ):
                previous = pd.read_csv(result_file)

                if (
                    len(previous) == 1
                    and previous.iloc[0]["Source_SHA256"] == source_hash
                    and int(previous.iloc[0]["Seed"]) == seed
                    and int(previous.iloc[0]["Hidden_size"]) == width
                    and np.isclose(
                        previous.iloc[0]["Aux_weight"], weight
                    )
                ):
                    print("Previously completed run found. Skipping.")
                    all_results.append(
                        previous.iloc[0].to_dict()
                    )
                    continue

            start = time.perf_counter()

            run = environment.copy()

            run.update({
                "HIDDEN_DIM": width,
                "AUX_WEIGHT": weight,
                "seed": seed,
                "runs": [],
                "curves": [],
                "target_records": [],
                "predictions": []
            })

            exec(compiled_training, run)

            model = run["model"]
            best_state = run["best_state"]

            if best_state is None:
                raise RuntimeError("No best checkpoint obtained.")

            if not any(
                isinstance(module, torch.nn.GRU)
                and module.hidden_size == width
                for module in model.modules()
            ):
                raise RuntimeError("Hidden-size verification failed.")

            rmse = float(np.mean(run["rmses"]))
            mae = float(np.mean(run["maes"]))
            r2 = float(np.mean(run["r2s"]))
            train_rmse = float(
                np.mean(run["training_rmses"])
            )

            if not np.isfinite(
                [rmse, mae, r2, train_rmse]
            ).all():
                raise RuntimeError("Non-finite metrics detected.")

            curves = pd.DataFrame(run["curves"])

            targets = pd.DataFrame(
                run["target_records"]
            )

            predictions = pd.concat(
                run["predictions"],
                ignore_index=True
            )

            if len(predictions) != 537 * 3:
                raise RuntimeError(
                    f"Unexpected prediction count: {len(predictions)}"
                )

            if len(targets) != 3:
                raise RuntimeError("Target count mismatch.")

            for frame in [curves, targets, predictions]:
                frame["Hidden_size"] = width
                frame["Aux_weight"] = weight
                frame["Run_ID"] = run_id

            record = {
                "Run_ID": run_id,
                "Hidden_size": width,
                "Auxiliary": label,
                "Aux_weight": weight,
                "Seed": seed,
                "Best_epoch": int(run["best_epoch"]),
                "Epochs_run": int(run["epoch"]),
                "Mean_MAE": mae,
                "Mean_RMSE": rmse,
                "Mean_R2": r2,
                "Training_RMSE": train_rmse,
                "Generalisation_gap": rmse - train_rmse,
                "Total_parameters": int(
                    run["total_parameters"]
                ),
                "Runtime_seconds": (
                    time.perf_counter() - start
                ),
                "Source_SHA256": source_hash
            }

            temporary_checkpoint = (
                checkpoint_file.with_suffix(".tmp")
            )

            torch.save(
                {
                    "model_state": {
                        k: v.detach().cpu()
                        for k, v in best_state.items()
                    },
                    "seed": seed,
                    "hidden_dim": width,
                    "best_epoch": int(run["best_epoch"]),
                    "aux_weight": weight,
                    "use_attention": False
                },
                temporary_checkpoint
            )

            os.replace(
                temporary_checkpoint,
                checkpoint_file
            )

            save_csv(
                curves,
                folder / "Learning_Curves.csv"
            )

            save_csv(
                targets,
                folder / "Target_Metrics.csv"
            )

            save_csv(
                predictions,
                folder / "Validation_Predictions.csv"
            )

            save_csv(
                pd.DataFrame([record]),
                result_file
            )

            all_results.append(record)

            save_csv(
                pd.DataFrame(all_results),
                RESULTS / "Step30C_Individual_Runs.csv"
            )

            print("\nRUN COMPLETED")
            print("Hidden size:", width)
            print("Auxiliary weight:", weight)
            print("Seed:", seed)
            print("Best epoch:", record["Best_epoch"])
            print("Training RMSE:", round(train_rmse, 7))
            print("Validation RMSE:", round(rmse, 7))
            print("Validation MAE:", round(mae, 7))
            print("Validation R2:", round(r2, 7))
            print("Gap:", round(rmse - train_rmse, 7))
            print("Parameters:", record["Total_parameters"])

            del model, best_state, run
            gc.collect()
            torch.cuda.empty_cache()

results = pd.DataFrame(all_results)

if len(results) != 24:
    raise RuntimeError("Expected 24 completed runs.")

if results.duplicated(
    ["Hidden_size", "Aux_weight", "Seed"]
).any():
    raise RuntimeError("Duplicate training runs detected.")

save_csv(
    results,
    RESULTS / "Step30C_Individual_Runs.csv"
)

summary = results.groupby(
    ["Hidden_size", "Auxiliary", "Aux_weight"],
    as_index=False
).agg(
    Runs=("Seed", "count"),
    Mean_MAE=("Mean_MAE", "mean"),
    Mean_RMSE=("Mean_RMSE", "mean"),
    SD_RMSE=("Mean_RMSE", "std"),
    Mean_R2=("Mean_R2", "mean"),
    Mean_training_RMSE=("Training_RMSE", "mean"),
    Mean_gap=("Generalisation_gap", "mean"),
    Mean_best_epoch=("Best_epoch", "mean"),
    Parameters=("Total_parameters", "first")
)

summary = summary.sort_values("Mean_RMSE")

save_csv(
    summary,
    RESULTS / "Step30C_Model_Summary.csv"
)

paired = results.pivot(
    index=["Hidden_size", "Seed"],
    columns="Auxiliary",
    values="Mean_RMSE"
).reset_index()

paired["Aux_RMSE_gain"] = (
    paired["NoAux"] - paired["Aux"]
)

paired["Aux_gain_pct"] = (
    100 * paired["Aux_RMSE_gain"] /
    paired["NoAux"]
)

save_csv(
    paired,
    RESULTS / "Step30C_Paired_Comparisons.csv"
)

print("\n" + "=" * 85)
print("FINAL VALIDATION RESULTS")
print("=" * 85)

print(summary.round(7).to_string(index=False))

print("\nPAIRED AUXILIARY COMPARISONS")
print(paired.round(7).to_string(index=False))

print("\nSUMMARY")
print("New training runs:", len(results))
print("Hidden sizes evaluated:", WIDTHS)
print("Original H128 results preserved: YES")
print("Checkpoints saved:", len(results))
print("Test observations evaluated: 0")
print("Results saved:", RESULTS)
print("Checkpoints saved:", CHECKPOINTS)

print("=" * 85)
print("STEP 30C COMPLETED")
print("=" * 85)
