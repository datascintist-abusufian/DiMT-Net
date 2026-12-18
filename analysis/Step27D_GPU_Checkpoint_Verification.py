import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import torch
import torch.nn as nn
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.metrics import r2_score

torch.set_num_threads(min(4, os.cpu_count() or 1))

BASE = Path(r"E:\Haque-Dissertation")
REV = BASE / "DiMT-Net_Journal_Revision"

OUT = (
    REV / "07_Hyperparameter_Sensitivity" /
    "Step27_Hidden_Size"
)

MODEL_ROOT = REV / "12_Trained_Models"

SOURCE = (
    REV / "06_ML_Benchmarks" /
    "Extended_Data" /
    "Step24_Extended_DiMTNet_Arrays.npz"
)

runs = pd.read_csv(
    OUT / "Step27_All_75_Runs.csv"
)

saved_predictions = pd.read_csv(
    OUT / "Step27_All_Validation_Predictions.csv"
)

with np.load(SOURCE, allow_pickle=False) as a:

    val = a["val_mask"].astype(bool)

    X = a["X_neural"][val].astype(np.float32)

    Y = a["Y_primary"][val].astype(float)

    previous = a["Y_previous"][val].astype(float)

    countries = a["iso3"][val]
    years = a["target_year"][val]

    targets = a["primary_names"].astype(str).tolist()

if X.shape != (537, 5, 36):
    raise ValueError("Validation shape mismatch.")

if set(years) != {2019, 2020, 2021}:
    raise ValueError("Unexpected evaluation years.")

if len(runs) != 75:
    raise ValueError("Expected 75 training records.")

if runs.duplicated(
    ["Model", "Hidden_size", "Seed"]
).any():
    raise ValueError("Duplicate training configurations.")

print("=" * 85)
print("STEP 27D: ORIGINAL GPU CHECKPOINT VERIFICATION")
print("=" * 85)

print("PyTorch:", torch.__version__)
if not torch.cuda.is_available():
    raise RuntimeError("CUDA is unavailable.")

DEVICE = torch.device("cuda")

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.use_deterministic_algorithms(True)

print("Device:", DEVICE)
print("GPU:", torch.cuda.get_device_name(0))
print("CUDA version:", torch.version.cuda)
print("Expected checkpoints:", len(runs))
print("Validation sequences:", len(Y))
print("Test observations evaluated: 0")

class ResidualGRU(nn.Module):

    def __init__(self, input_size, hidden, layers, dropout):

        super().__init__()

        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden,
            num_layers=layers,
            dropout=dropout,
            batch_first=True
        )

        self.shared = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        self.primary = nn.Linear(hidden, 3)
        self.auxiliary = nn.Linear(hidden, 3)

    def forward(self, x):

        encoded, _ = self.gru(x)

        representation = self.shared(
            encoded[:, -1, :]
        )

        return (
            self.primary(representation),
            self.auxiliary(representation)
        )

records = []

for number, row in runs.reset_index(drop=True).iterrows():

    name = row["Model"]
    hidden = int(row["Hidden_size"])
    seed = int(row["Seed"])

    if hidden == 64:

        folder = MODEL_ROOT / "Step26_Residual_GRU"

    else:

        folder = (
            MODEL_ROOT /
            "Step27_Hidden_Size" /
            f"H{hidden}"
        )

    path = folder / f"{name}_seed{seed}.pt"

    result = {
        "Model": name,
        "Hidden_size": hidden,
        "Seed": seed,
        "Checkpoint": str(path),
        "Verified": False
    }

    try:

        if not path.exists():
            raise FileNotFoundError(path)

        checkpoint = torch.load(
            path,
            map_location="cpu",
            weights_only=True
        )

        if checkpoint["model_name"] != name:
            raise ValueError("Model name mismatch.")

        if int(checkpoint["hidden_size"]) != hidden:
            raise ValueError("Hidden size mismatch.")

        if int(checkpoint["seed"]) != seed:
            raise ValueError("Seed mismatch.")

        if int(checkpoint["best_epoch"]) != int(row["Best_epoch"]):
            raise ValueError("Best epoch mismatch.")

        selected = checkpoint["input_indices"]

        expected_features = {
            "M1_History": [15, 16, 17],
            "M2_History_Controls": list(range(6, 18)),
            "M3_All_NoAux": list(range(18)),
            "M4_All_Aux": list(range(18)),
            "M5_History_Controls_Aux": list(range(6, 18))
        }

        expected = expected_features[name]
        expected = expected + [i + 18 for i in expected]

        if selected != expected:
            raise ValueError("Input feature mismatch.")

        expected_aux = name in [
            "M4_All_Aux",
            "M5_History_Controls_Aux"
        ]

        if bool(checkpoint["auxiliary"]) != expected_aux:
            raise ValueError("Auxiliary setting mismatch.")

        model = ResidualGRU(
            input_size=len(selected),
            hidden=hidden,
            layers=int(checkpoint["layers"]),
            dropout=float(checkpoint["dropout"])
        )

        model.load_state_dict(
            checkpoint["model_state"],
            strict=True
        )

        model = model.to(DEVICE)
        model.eval()

        for parameter in model.parameters():

            if not torch.isfinite(parameter).all():
                raise ValueError("Non-finite model weights.")

        parameters = sum(
            p.numel() for p in model.parameters()
        )

        if parameters != int(row["Parameters"]):
            raise ValueError("Parameter count mismatch.")

        inputs = np.ascontiguousarray(
            X[:, :, selected]
        )

        with torch.no_grad():

            delta, _ = model(
                torch.from_numpy(inputs).to(DEVICE)
            )

        delta_mean = np.array(
            checkpoint["delta_mean"],
            dtype=np.float32
        )

        delta_std = np.array(
            checkpoint["delta_std"],
            dtype=np.float32
        )

        prediction = (
            previous +
            delta.cpu().numpy() * delta_std +
            delta_mean
        )

        if not np.isfinite(prediction).all():
            raise ValueError("Non-finite predictions.")

        mae = np.mean(
            np.abs(Y - prediction),
            axis=0
        ).mean()

        rmse = np.sqrt(
            np.mean(
                (Y - prediction) ** 2,
                axis=0
            )
        ).mean()

        r2 = r2_score(
            Y, prediction,
            multioutput="uniform_average"
        )

        ref = saved_predictions[
            (saved_predictions["Model"] == name) &
            (saved_predictions["Hidden_size"] == hidden) &
            (saved_predictions["Seed"] == seed)
        ].copy()

        if len(ref) != 1611:
            raise ValueError("Unexpected prediction count.")

        maximum_prediction_difference = 0.0

        for j, target in enumerate(targets):

            temp = pd.DataFrame({
                "iso3": countries,
                "target_year": years,
                "GPU_prediction": prediction[:, j]
            })

            expected_pred = ref[
                ref["Target"] == target
            ][[
                "iso3",
                "target_year",
                "Predicted"
            ]]

            comparison = temp.merge(
                expected_pred,
                on=["iso3", "target_year"],
                how="inner",
                validate="one_to_one"
            )

            if len(comparison) != 537:
                raise ValueError("Prediction alignment failed.")

            if not np.isfinite(
                comparison["Predicted"].to_numpy()
            ).all():
                raise ValueError("Invalid saved predictions.")

            difference = (
                comparison["GPU_prediction"] -
                comparison["Predicted"]
            ).abs().max()

            maximum_prediction_difference = max(
                maximum_prediction_difference,
                difference
            )

        rmse_difference = abs(
            rmse - row["Mean_RMSE"]
        )

        mae_difference = abs(
            mae - row["Mean_MAE"]
        )

        r2_difference = abs(
            r2 - row["Mean_R2"]
        )

        verified = (
            rmse_difference < 1e-5
            and mae_difference < 1e-5
            and r2_difference < 1e-5
            and maximum_prediction_difference < 1e-4
        )

        result.update({
            "Parameters": parameters,
            "Saved_RMSE": row["Mean_RMSE"],
            "GPU_RMSE": rmse,
            "RMSE_difference": rmse_difference,
            "MAE_difference": mae_difference,
            "R2_difference": r2_difference,
            "Maximum_prediction_difference":
                maximum_prediction_difference,
            "Verified": verified,
            "Error": "" if verified else "Tolerance exceeded"
        })

        print(
            f"{number+1:02d}/75 | H{hidden} | "
            f"{name} | Seed {seed} | "
            f"{'PASS' if verified else 'CHECK'}",
            flush=True
        )

    except Exception as error:

        result["Error"] = str(error)

        print(
            f"{number+1:02d}/75 | H{hidden} | "
            f"{name} | FAILED | {error}",
            flush=True
        )

    records.append(result)

results = pd.DataFrame(records)

results.to_csv(
    OUT / "Step27D_GPU_Checkpoint_Verification.csv",
    index=False
)

summary = (
    results.groupby("Hidden_size", as_index=False)
    .agg(
        Checkpoints=("Verified", "size"),
        Verified=("Verified", "sum")
    )
)

summary["Failed"] = (
    summary["Checkpoints"] -
    summary["Verified"]
)

summary.to_csv(
    OUT / "Step27D_GPU_Verification_Summary.csv",
    index=False
)

print("\n" + "=" * 85)
print("FINAL CHECKPOINT VERIFICATION SUMMARY")
print("=" * 85)

print(summary.to_string(index=False))

print("\nTotal checkpoints:", len(results))
print("Verified:", int(results["Verified"].sum()))
print("Failed:", int((~results["Verified"]).sum()))

for column in [
    "RMSE_difference",
    "MAE_difference",
    "R2_difference",
    "Maximum_prediction_difference"
]:

    if column in results.columns:

        print(
            f"Maximum {column}:",
            results[column].max()
        )

if results["Verified"].all():

    print("\nPASS: ALL 75 CHECKPOINTS REPRODUCED ON GPU")

else:

    print("\nCHECKPOINTS REQUIRING INVESTIGATION")

    print(
        results[
            ~results["Verified"]
        ][[
            "Model",
            "Hidden_size",
            "Seed",
            "Error"
        ]].to_string(index=False)
    )

print("\nTest observations evaluated: 0")
print("Results saved:", OUT)

print("=" * 85)
print("STEP 27D COMPLETED")
print("=" * 85)
