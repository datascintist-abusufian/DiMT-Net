from pathlib import Path
import ast
import gc
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

REV = Path(r"E:\Haque-Dissertation\DiMT-Net_Journal_Revision")

SOURCE = REV / "13_Source_Code" / "Step29_Original_Reproduction.py"

OUT = (
    REV / "07_Hyperparameter_Sensitivity" /
    "Step30C_Original_Hidden_Size"
)

MODELS = (
    REV / "12_Trained_Models" /
    "Step30C_Original_Hidden_Size"
)

ARRAYS = (
    REV.parent / "analysis_outputs" /
    "ai_models" / "splits" /
    "DiMTNet_model_ready_arrays.npz"
)

print("=" * 85)
print("STEP 30D: INDEPENDENT GPU CHECKPOINT VERIFICATION")
print("=" * 85)

if not torch.cuda.is_available():
    raise RuntimeError("CUDA unavailable.")

device = torch.device("cuda")

print("GPU:", torch.cuda.get_device_name(0))
print("PyTorch:", torch.__version__)
print("Expected checkpoints: 24")
print("Retraining: DISABLED")
print("Test evaluation: DISABLED")

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# Extract only the original model class.

source = SOURCE.read_text(encoding="utf-8-sig")
tree = ast.parse(source)

classes = [
    node for node in tree.body
    if isinstance(node, ast.ClassDef)
    and node.name == "FinalDiMTNet"
]

if len(classes) != 1:
    raise RuntimeError("Architecture extraction failed.")

module = ast.Module(
    body=classes,
    type_ignores=[]
)

namespace = {
    "torch": torch,
    "nn": nn,
    "np": np
}

exec(
    compile(module, str(SOURCE), "exec"),
    namespace
)

FinalDiMTNet = namespace["FinalDiMTNet"]

print("Original architecture extraction: PASS")

# Load validation data only.

with np.load(ARRAYS, allow_pickle=True) as data:

    X = np.asarray(
        data["X_neural_val"],
        dtype=np.float32
    )

    indices = np.asarray(
        data["primary_target_indices"],
        dtype=int
    )

    Y = np.asarray(
        data["Y_all_raw_val"]
    )[:, indices]

    means = np.asarray(
        data["target_mean"]
    ).reshape(-1)[indices]

    stds = np.asarray(
        data["target_std"]
    ).reshape(-1)[indices]

    names = [
        str(x)
        for x in np.asarray(
            data["target_names"]
        )[indices]
    ]

if X.shape != (537, 5, 30):
    raise ValueError(f"Unexpected validation shape: {X.shape}")

if Y.shape != (537, 3):
    raise ValueError(f"Unexpected target shape: {Y.shape}")

print("Validation shape:", X.shape)
print("Target shape:", Y.shape)
print("Targets:", names)

X_tensor = torch.tensor(
    X,
    dtype=torch.float32,
    device=device
)

runs = pd.read_csv(
    OUT / "Step30C_Individual_Runs.csv"
)

expected = {
    (h, w, s)
    for h in [16, 32, 64, 256]
    for w in [0.0, 0.25]
    for s in [42, 123, 2026]
}

observed = set(
    zip(
        runs["Hidden_size"],
        runs["Aux_weight"],
        runs["Seed"]
    )
)

if len(runs) != 24 or observed != expected:
    raise ValueError("Experimental configuration mismatch.")

print("Training configuration verification: PASS")

METRIC_TOL = 1e-5
PREDICTION_TOL = 1e-4

records = []

for i, row in runs.iterrows():

    run_id = row["Run_ID"]
    hidden = int(row["Hidden_size"])
    seed = int(row["Seed"])
    weight = float(row["Aux_weight"])

    record = {
        "Run_ID": run_id,
        "Hidden_size": hidden,
        "Seed": seed,
        "Aux_weight": weight,
        "Verified": False,
        "Error": ""
    }

    try:

        checkpoint_path = MODELS / f"{run_id}.pt"

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True
        )

        if int(checkpoint["hidden_dim"]) != hidden:
            raise ValueError("Hidden dimension mismatch.")

        if int(checkpoint["seed"]) != seed:
            raise ValueError("Seed mismatch.")

        if not np.isclose(
            float(checkpoint["aux_weight"]),
            weight
        ):
            raise ValueError("Auxiliary weight mismatch.")

        if int(checkpoint["best_epoch"]) != int(
            row["Best_epoch"]
        ):
            raise ValueError("Best epoch mismatch.")

        if bool(checkpoint["use_attention"]):
            raise ValueError("Unexpected attention configuration.")

        model = FinalDiMTNet(
            input_dim=30,
            hidden_dim=hidden,
            num_layers=2,
            dropout=0.20,
            attention_dim=64,
            use_attention=False
        )

        model.load_state_dict(
            checkpoint["model_state"],
            strict=True
        )

        parameter_count = sum(
            p.numel() for p in model.parameters()
        )

        if parameter_count != int(row["Total_parameters"]):
            raise ValueError("Parameter count mismatch.")

        model = model.to(device)
        model.eval()

        with torch.inference_mode():

            primary, auxiliary = model(X_tensor)

            scaled_predictions = (
                primary.detach().cpu().numpy()
            )

        predictions = (
            scaled_predictions * stds + means
        )

        if not np.isfinite(predictions).all():
            raise ValueError("Non-finite predictions.")

        saved = pd.read_csv(
            OUT / run_id /
            "Validation_Predictions.csv"
        )

        if len(saved) != 1611:
            raise ValueError("Prediction count mismatch.")

        if set(saved["Target"]) != set(names):
            raise ValueError("Target name mismatch.")

        rmses = []
        maes = []
        r2s = []
        max_differences = []
        actual_differences = []

        for j, target in enumerate(names):

            subset = saved[
                saved["Target"] == target
            ].sort_values("Validation_position")

            if len(subset) != 537:
                raise ValueError("Target row count mismatch.")

            if subset["Validation_position"].nunique() != 537:
                raise ValueError("Duplicate validation positions.")

            actual = Y[:, j]
            predicted = predictions[:, j]

            stored = subset["Predicted"].to_numpy()

            actual_differences.append(
                np.max(
                    np.abs(
                        actual -
                        subset["Actual"].to_numpy()
                    )
                )
            )

            max_differences.append(
                np.max(np.abs(predicted - stored))
            )

            rmses.append(
                np.sqrt(
                    mean_squared_error(actual, predicted)
                )
            )

            maes.append(
                mean_absolute_error(actual, predicted)
            )

            r2s.append(
                r2_score(actual, predicted)
            )

        rmse = float(np.mean(rmses))
        mae = float(np.mean(maes))
        r2 = float(np.mean(r2s))

        rmse_diff = abs(rmse - row["Mean_RMSE"])
        mae_diff = abs(mae - row["Mean_MAE"])
        r2_diff = abs(r2 - row["Mean_R2"])

        max_prediction_diff = max(max_differences)
        max_actual_diff = max(actual_differences)

        verified = bool(
            rmse_diff <= METRIC_TOL
            and mae_diff <= METRIC_TOL
            and r2_diff <= METRIC_TOL
            and max_prediction_diff <= PREDICTION_TOL
            and max_actual_diff <= 1e-5
        )

        record.update({
            "Original_RMSE": row["Mean_RMSE"],
            "GPU_RMSE": rmse,
            "RMSE_difference": rmse_diff,
            "MAE_difference": mae_diff,
            "R2_difference": r2_diff,
            "Maximum_prediction_difference": max_prediction_diff,
            "Maximum_actual_difference": max_actual_diff,
            "Verified": verified,
            "Error": "" if verified else "Tolerance exceeded"
        })

        del model, checkpoint, primary, auxiliary

    except Exception as exc:

        record["Error"] = str(exc)

    records.append(record)

    print(
        f"{i+1:02d}/24 | {run_id} | "
        f"{'PASS' if record['Verified'] else 'CHECK'}"
    )

    if record["Error"]:
        print("  Reason:", record["Error"])

    gc.collect()
    torch.cuda.empty_cache()

results = pd.DataFrame(records)

results.to_csv(
    OUT / "Step30D_GPU_Checkpoint_Verification.csv",
    index=False
)

summary = results.groupby(
    ["Hidden_size", "Aux_weight"],
    as_index=False
).agg(
    Checkpoints=("Verified", "size"),
    Verified=("Verified", "sum")
)

summary["Failed"] = (
    summary["Checkpoints"] - summary["Verified"]
)

summary.to_csv(
    OUT / "Step30D_Verification_Summary.csv",
    index=False
)

print("\n" + "=" * 85)
print("FINAL GPU VERIFICATION SUMMARY")
print("=" * 85)

print(summary.to_string(index=False))

print("\nTotal checkpoints:", len(results))
print("Verified:", int(results["Verified"].sum()))
print("Failed:", int((~results["Verified"]).sum()))

for column in [
    "RMSE_difference",
    "MAE_difference",
    "R2_difference",
    "Maximum_prediction_difference",
    "Maximum_actual_difference"
]:

    if column in results.columns:
        print(f"Maximum {column}:", results[column].max())

print("\nTest observations evaluated: 0")
print("Results saved:", OUT)

if not results["Verified"].all():

    print("\nCHECKPOINTS REQUIRING INVESTIGATION")

    print(
        results.loc[
            ~results["Verified"],
            ["Run_ID", "Error"]
        ].to_string(index=False)
    )

    raise SystemExit(1)

print("\nPASS: ALL 24 CHECKPOINTS VERIFIED")
print("=" * 85)
print("STEP 30D COMPLETED")
print("=" * 85)
