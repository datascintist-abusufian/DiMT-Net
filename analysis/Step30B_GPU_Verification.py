import ast
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from pathlib import Path
from sklearn.metrics import r2_score

BASE = Path(r"E:\Haque-Dissertation")
REV = BASE / "DiMT-Net_Journal_Revision"

OUT = (
    REV / "08_Ablation_Analysis" /
    "Step30A_Original_NoAux"
)

MODELS = (
    REV / "12_Trained_Models" /
    "Step30A_Original_NoAux"
)

SOURCE = (
    REV / "13_Source_Code" /
    "Step30A_Matched_NoAux.py"
)

if not torch.cuda.is_available():
    raise RuntimeError("CUDA is unavailable.")

DEVICE = torch.device("cuda")

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

print("=" * 80)
print("STEP 30B: MATCHED NO-AUXILIARY GPU VERIFICATION")
print("=" * 80)

print("GPU:", torch.cuda.get_device_name(0))
print("PyTorch:", torch.__version__)

# Extract only the original model class.
# No original training code is executed.

source_text = SOURCE.read_text(encoding="utf-8-sig")
tree = ast.parse(source_text)

classes = [
    node for node in tree.body
    if isinstance(node, ast.ClassDef)
    and node.name == "FinalDiMTNet"
]

if len(classes) != 1:
    raise ValueError("Original model class not identified.")

module = ast.Module(
    body=classes,
    type_ignores=[]
)

namespace = {
    "torch": torch,
    "nn": nn
}

exec(
    compile(module, str(SOURCE), "exec"),
    namespace
)

FinalDiMTNet = namespace["FinalDiMTNet"]

print("Original architecture extraction: PASS")

with np.load(
    BASE / "analysis_outputs" /
    "ai_models" / "splits" /
    "DiMTNet_model_ready_arrays.npz",
    allow_pickle=False
) as data:

    X = data["X_neural_val"].astype(np.float32)

    indices = data[
        "primary_target_indices"
    ].astype(int)

    Y = data[
        "Y_all_raw_val"
    ].astype(np.float32)[:, indices]

    mean = data[
        "target_mean"
    ].astype(np.float32)[indices]

    std = data[
        "target_std"
    ].astype(np.float32)[indices]

    names = data[
        "target_names"
    ].astype(str)[indices]

if X.shape != (537, 5, 30):
    raise ValueError("Validation dimensions mismatch.")

X_tensor = torch.tensor(
    X,
    dtype=torch.float32,
    device=DEVICE
)

reference = pd.read_csv(
    OUT / "Step30A_Matched_Runs.csv"
).set_index("Seed")

saved = pd.read_csv(
    OUT / "Step30A_Validation_Predictions.csv"
)

records = []

for seed in [42, 123, 2026]:

    print("\nVerifying seed:", seed)

    path = MODELS / f"NoAux_H128_Seed{seed}.pt"

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True
    )

    if checkpoint["seed"] != seed:
        raise ValueError("Seed mismatch.")

    if checkpoint["hidden_dim"] != 128:
        raise ValueError("Hidden dimension mismatch.")

    if checkpoint["use_attention"]:
        raise ValueError("Unexpected attention configuration.")

    if float(checkpoint["aux_weight"]) != 0.0:
        raise ValueError("Auxiliary loss must be disabled.")

    model = FinalDiMTNet(
        input_dim=30,
        hidden_dim=128,
        num_layers=2,
        dropout=0.20,
        attention_dim=64,
        use_attention=False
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

    with torch.inference_mode():

        scaled, _ = model(X_tensor)

    prediction = (
        scaled.cpu().numpy() * std[None, :]
        + mean[None, :]
    )

    if not np.isfinite(prediction).all():
        raise ValueError("Non-finite predictions.")

    mae = np.mean(
        np.abs(Y.astype(float) - prediction),
        axis=0
    ).mean()

    rmse = np.sqrt(
        np.mean(
            (Y.astype(float) - prediction) ** 2,
            axis=0
        )
    ).mean()

    r2 = r2_score(
        Y.astype(float),
        prediction.astype(float),
        multioutput="uniform_average"
    )

    ref = reference.loc[seed]

    differences = []

    for j, target in enumerate(names):

        previous = saved[
            (saved["Seed"] == seed) &
            (saved["Target"] == target)
        ].sort_values("Validation_position")

        if len(previous) != 537:
            raise ValueError("Prediction count mismatch.")

        if not np.array_equal(
            previous["Validation_position"].to_numpy(),
            np.arange(537)
        ):
            raise ValueError("Prediction order mismatch.")

        if not np.allclose(
            previous["Actual"].to_numpy(),
            Y[:, j],
            atol=1e-6,
            rtol=0
        ):
            raise ValueError("Actual target mismatch.")

        difference = np.max(
            np.abs(
                previous["Predicted"].to_numpy()
                - prediction[:, j]
            )
        )

        differences.append(difference)

    max_diff = max(differences)

    rmse_diff = abs(rmse - ref["NoAux_RMSE"])
    mae_diff = abs(mae - ref["NoAux_MAE"])
    r2_diff = abs(r2 - ref["NoAux_R2"])

    verified = (
        rmse_diff < 1e-5
        and mae_diff < 1e-5
        and r2_diff < 1e-5
        and max_diff < 1e-4
        and int(checkpoint["best_epoch"])
        == int(ref["Best_epoch"])
    )

    records.append({
        "Seed": seed,
        "Best_epoch": checkpoint["best_epoch"],
        "Original_RMSE": ref["NoAux_RMSE"],
        "GPU_RMSE": rmse,
        "RMSE_difference": rmse_diff,
        "MAE_difference": mae_diff,
        "R2_difference": r2_diff,
        "Maximum_prediction_difference": max_diff,
        "Verified": verified
    })

    print("RMSE:", rmse)
    print("Maximum prediction difference:", max_diff)
    print("Verified:", verified)

    del model, scaled, checkpoint

    torch.cuda.synchronize()
    torch.cuda.empty_cache()

results = pd.DataFrame(records)

results.to_csv(
    OUT / "Step30B_NoAux_GPU_Verification.csv",
    index=False
)

print("\n" + "=" * 80)
print("FINAL VERIFICATION SUMMARY")
print("=" * 80)

print(results.to_string(index=False))

print("\nCheckpoints verified:",
      results["Verified"].sum(), "/ 3")

print("Mean GPU RMSE:",
      results["GPU_RMSE"].mean())

print("Maximum RMSE difference:",
      results["RMSE_difference"].max())

print("Maximum prediction difference:",
      results["Maximum_prediction_difference"].max())

print("Test observations evaluated: 0")

if results["Verified"].all():
    print("PASS: ALL NO-AUXILIARY CHECKPOINTS VERIFIED")
else:
    print("WARNING: CHECKPOINT INVESTIGATION REQUIRED")

print("\nResults saved:", OUT)

torch.cuda.synchronize()

print("=" * 80)
print("STEP 30B COMPLETED")
print("=" * 80)
