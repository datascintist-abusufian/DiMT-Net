import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from pathlib import Path
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from torch.utils.data import TensorDataset, DataLoader

BASE = Path(r"E:\Haque-Dissertation")
REV = BASE / "DiMT-Net_Journal_Revision"

OUT = Path(r"E:\Haque-Dissertation\DiMT-Net_Journal_Revision\07_Hyperparameter_Sensitivity\Step27_Hidden_Size\H256")
MODELS = Path(r"E:\Haque-Dissertation\DiMT-Net_Journal_Revision\12_Trained_Models\Step27_Hidden_Size\H256")

SOURCE = (
    REV / "06_ML_Benchmarks" / "Extended_Data" /
    "Step24_Extended_DiMTNet_Arrays.npz"
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

torch.set_num_threads(min(4, os.cpu_count() or 1))

SEEDS = [42, 123, 2024]

HIDDEN = 256
LAYERS = 2
DROPOUT = 0.20
LR = 0.001
BATCH = 64
MAX_EPOCHS = 100
PATIENCE = 15
AUX_WEIGHT = 0.25

print("=" * 85)
print("STEP 27 HIDDEN 256: MATCHED RESIDUAL GRU AND MULTI-TASK LEARNING")
print("=" * 85)

print("PyTorch:", torch.__version__)
print("Device:", DEVICE)

if DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

print("Seeds:", SEEDS)
print("Hidden units:", HIDDEN)
print("Test evaluation: DISABLED")

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)

with np.load(SOURCE, allow_pickle=False) as a:

    train = a["train_mask"].astype(bool)
    val = a["val_mask"].astype(bool)

    Xtr = a["X_neural"][train].astype(np.float32)
    Xva = a["X_neural"][val].astype(np.float32)

    Dtr = a["Y_delta"][train].astype(np.float32)

    Atr = a["Y_auxiliary"][train].astype(np.float32)

    Ytr = a["Y_primary"][train].astype(float)
    Yva = a["Y_primary"][val].astype(float)

    Ptr = a["Y_previous"][train].astype(float)
    Pva = a["Y_previous"][val].astype(float)

    countries = a["iso3"][val]
    years = a["target_year"][val]

    targets = a["primary_names"].astype(str).tolist()
    features = a["feature_names"].astype(str).tolist()

if Xtr.shape != (2488, 5, 36):
    raise ValueError("Training dimensions mismatch.")

if Xva.shape != (537, 5, 36):
    raise ValueError("Validation dimensions mismatch.")

if set(years) != {2019, 2020, 2021}:
    raise ValueError("Validation years mismatch.")

if not np.allclose(
    Ptr + Dtr, Ytr,
    atol=1e-5,
    rtol=0
):
    raise ValueError("Residual reconstruction mismatch.")

print("Training:", Xtr.shape)
print("Validation:", Xva.shape)

# Training-only target scaling.

d_mean = Dtr.mean(axis=0)
d_std = Dtr.std(axis=0)

a_mean = Atr.mean(axis=0)
a_std = Atr.std(axis=0)

if (d_std <= 0).any() or (a_std <= 0).any():
    raise ValueError("Invalid target scaling.")

Dtr_scaled = (Dtr - d_mean) / d_std
Atr_scaled = (Atr - a_mean) / a_std

experiments = {
    "M1_History": (
        [15, 16, 17], False
    ),

    "M2_History_Controls": (
        list(range(6, 18)), False
    ),

    "M3_All_NoAux": (
        list(range(18)), False
    ),

    "M4_All_Aux": (
        list(range(18)), True
    ),

    "M5_History_Controls_Aux": (
        list(range(6, 18)), True
    )
}

class ResidualGRU(nn.Module):

    def __init__(self, input_size):

        super().__init__()

        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=HIDDEN,
            num_layers=LAYERS,
            dropout=DROPOUT,
            batch_first=True
        )

        self.shared = nn.Sequential(
            nn.LayerNorm(HIDDEN),
            nn.Linear(HIDDEN, HIDDEN),
            nn.ReLU(),
            nn.Dropout(DROPOUT)
        )

        self.primary = nn.Linear(HIDDEN, 3)
        self.auxiliary = nn.Linear(HIDDEN, 3)

    def forward(self, x):

        encoded, _ = self.gru(x)

        representation = self.shared(
            encoded[:, -1, :]
        )

        return (
            self.primary(representation),
            self.auxiliary(representation)
        )

def evaluate(y, prediction):

    mae = np.mean(
        np.abs(y - prediction),
        axis=0
    )

    rmse = np.sqrt(
        np.mean((y - prediction) ** 2, axis=0)
    )

    r2 = r2_score(
        y, prediction,
        multioutput="raw_values"
    )

    return mae, rmse, r2

def predict(model, inputs, previous):

    model.eval()

    with torch.no_grad():

        delta, _ = model(inputs)

        delta = delta.cpu().numpy()

    return previous + delta * d_std + d_mean

runs = []
curves = []
all_predictions = []
target_results = []

total = len(experiments) * len(SEEDS)
counter = 0

for name, (indices, auxiliary) in experiments.items():

    selected = indices + [
        i + 18 for i in indices
    ]

    xtr = np.ascontiguousarray(
        Xtr[:, :, selected]
    )

    xva = np.ascontiguousarray(
        Xva[:, :, selected]
    )

    print("\n" + "=" * 75)
    print("MODEL:", name)
    print("Input channels:", len(selected))
    print("Auxiliary supervision:", auxiliary)

    for seed in SEEDS:

        counter += 1
        set_seed(seed)

        print(
            f"\nRun {counter}/{total} | Seed {seed}",
            flush=True
        )

        dataset = TensorDataset(
            torch.from_numpy(xtr),
            torch.from_numpy(Dtr_scaled),
            torch.from_numpy(Atr_scaled)
        )

        generator = torch.Generator()
        generator.manual_seed(seed)

        loader = DataLoader(
            dataset,
            batch_size=BATCH,
            shuffle=True,
            num_workers=0,
            generator=generator
        )

        train_tensor = torch.from_numpy(xtr).to(DEVICE)
        val_tensor = torch.from_numpy(xva).to(DEVICE)

        model = ResidualGRU(
            len(selected)
        ).to(DEVICE)

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=LR,
            weight_decay=1e-4
        )

        criterion = nn.MSELoss()

        parameters = sum(
            p.numel() for p in model.parameters()
            if p.requires_grad
        )

        best_rmse = np.inf
        best_epoch = 0
        best_state = None
        waiting = 0

        for epoch in range(1, MAX_EPOCHS + 1):

            model.train()

            running_loss = 0.0

            for xb, db, ab in loader:

                xb = xb.to(DEVICE)
                db = db.to(DEVICE)
                ab = ab.to(DEVICE)

                optimizer.zero_grad(set_to_none=True)

                delta_pred, aux_pred = model(xb)

                loss_primary = criterion(delta_pred, db)

                loss = loss_primary

                if auxiliary:

                    loss_aux = criterion(aux_pred, ab)

                    loss = (
                        loss_primary +
                        AUX_WEIGHT * loss_aux
                    )

                if not torch.isfinite(loss):
                    raise ValueError("Non-finite training loss.")

                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0
                )

                optimizer.step()

                running_loss += (
                    loss.item() * len(xb)
                )

            train_prediction = predict(
                model, train_tensor, Ptr
            )

            val_prediction = predict(
                model, val_tensor, Pva
            )

            train_mae, train_rmse, _ = evaluate(
                Ytr, train_prediction
            )

            val_mae, val_rmse, val_r2 = evaluate(
                Yva, val_prediction
            )

            score = float(val_rmse.mean())

            if not np.isfinite(score):
                raise ValueError("Non-finite validation score.")

            curves.append({
                "Model": name,
                "Seed": seed,
                "Epoch": epoch,
                "Training_loss":
                    running_loss / len(dataset),
                "Training_RMSE": train_rmse.mean(),
                "Validation_RMSE": score,
                "Training_MAE": train_mae.mean(),
                "Validation_MAE": val_mae.mean(),
                "Validation_R2": val_r2.mean(),
                "Generalisation_gap":
                    score - train_rmse.mean()
            })

            if score < best_rmse - 1e-6:

                best_rmse = score
                best_epoch = epoch

                best_state = {
                    k: v.detach().cpu().clone()
                    for k, v in model.state_dict().items()
                }

                waiting = 0

            else:
                waiting += 1

            if epoch == 1 or epoch % 10 == 0:

                print(
                    f"Epoch {epoch:03d} | "
                    f"Train RMSE {train_rmse.mean():.6f} | "
                    f"Val RMSE {score:.6f} | "
                    f"Best {best_rmse:.6f}",
                    flush=True
                )

            if waiting >= PATIENCE:
                break

        if best_state is None:
            raise ValueError("No valid model checkpoint.")

        model.load_state_dict(best_state)

        prediction = predict(
            model, val_tensor, Pva
        )

        train_prediction = predict(
            model, train_tensor, Ptr
        )

        mae, rmse, r2 = evaluate(
            Yva, prediction
        )

        _, train_rmse, _ = evaluate(
            Ytr, train_prediction
        )

        checkpoint = {
            "model_state": best_state,
            "model_name": name,
            "seed": seed,
            "hidden_size": HIDDEN,
            "layers": LAYERS,
            "dropout": DROPOUT,
            "input_indices": selected,
            "auxiliary": auxiliary,
            "auxiliary_weight":
                AUX_WEIGHT if auxiliary else 0.0,
            "best_epoch": best_epoch,
            "delta_mean": d_mean.tolist(),
            "delta_std": d_std.tolist(),
            "aux_mean": a_mean.tolist(),
            "aux_std": a_std.tolist()
        }

        torch.save(
            checkpoint,
            MODELS / f"{name}_seed{seed}.pt"
        )

        runs.append({
            "Model": name,
            "Seed": seed,
            "Auxiliary": auxiliary,
            "Input_channels": len(selected),
            "Parameters": parameters,
            "Best_epoch": best_epoch,
            "Epochs_run": epoch,
            "Training_RMSE": train_rmse.mean(),
            "Mean_MAE": mae.mean(),
            "Mean_RMSE": rmse.mean(),
            "Mean_R2": r2.mean(),
            "Generalisation_gap":
                rmse.mean() - train_rmse.mean()
        })

        for j, target in enumerate(targets):

            target_results.append({
                "Model": name,
                "Seed": seed,
                "Target": target,
                "N": len(Yva),
                "MAE": mae[j],
                "RMSE": rmse[j],
                "R2": r2[j]
            })

            temp = pd.DataFrame({
                "Model": name,
                "Seed": seed,
                "Target": target,
                "iso3": countries,
                "target_year": years,
                "Actual": Yva[:, j],
                "Predicted": prediction[:, j],
                "Previous": Pva[:, j],
                "Actual_change":
                    Yva[:, j] - Pva[:, j],
                "Predicted_change":
                    prediction[:, j] - Pva[:, j]
            })

            all_predictions.append(temp)

        # Save intermediate results after every run.

        pd.DataFrame(runs).to_csv(
            OUT / "Step26_Individual_Runs.csv",
            index=False
        )

        pd.DataFrame(curves).to_csv(
            OUT / "Step26_Learning_Curves.csv",
            index=False
        )

        pd.DataFrame(target_results).to_csv(
            OUT / "Step26_Target_Metrics.csv",
            index=False
        )

        pd.concat(
            all_predictions,
            ignore_index=True
        ).to_csv(
            OUT / "Step26_Validation_Predictions.csv",
            index=False
        )

        print(
            f"COMPLETED | Best epoch {best_epoch} | "
            f"MAE {mae.mean():.6f} | "
            f"RMSE {rmse.mean():.6f} | "
            f"R2 {r2.mean():.6f}",
            flush=True
        )

        del model, optimizer

        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

runs = pd.DataFrame(runs)

summary = (
    runs.groupby("Model", as_index=False)
    .agg(
        Seeds=("Seed", "count"),
        Parameters=("Parameters", "first"),
        Mean_best_epoch=("Best_epoch", "mean"),
        Mean_MAE=("Mean_MAE", "mean"),
        SD_MAE=("Mean_MAE", "std"),
        Mean_RMSE=("Mean_RMSE", "mean"),
        SD_RMSE=("Mean_RMSE", "std"),
        Mean_R2=("Mean_R2", "mean"),
        SD_R2=("Mean_R2", "std"),
        Mean_training_RMSE=("Training_RMSE", "mean"),
        Mean_gap=("Generalisation_gap", "mean")
    )
    .sort_values("Mean_RMSE")
    .reset_index(drop=True)
)

reference = pd.read_csv(
    REV / "06_ML_Benchmarks" /
    "Step25_Matched_AR" /
    "Step25_Validation_Ranking.csv"
)

persistence = reference.loc[
    reference["Model"] == "Persistence",
    "Mean_RMSE"
].iloc[0]

ridge = reference.loc[
    reference["Model"] == "Ridge_Residual_F2_History_Controls",
    "Mean_RMSE"
].iloc[0]

ar3 = reference.loc[
    reference["Model"] == "AR(3)",
    "Mean_RMSE"
].iloc[0]

for label, value in [
    ("Persistence", persistence),
    ("Ridge", ridge),
    ("AR3", ar3)
]:

    summary[f"Gain_vs_{label}_pct"] = (
        100 * (value - summary["Mean_RMSE"]) / value
    )

summary.to_csv(
    OUT / "Step26_Model_Summary.csv",
    index=False
)

print("\n" + "=" * 90)
print("FINAL VALIDATION RESULTS: THREE RANDOM SEEDS")
print("=" * 90)

print(summary[[
    "Model",
    "Mean_MAE",
    "Mean_RMSE",
    "SD_RMSE",
    "Mean_R2",
    "Mean_best_epoch"
]].round(7).to_string(index=False))

print("\nREFERENCE MODEL COMPARISON")

print(summary[[
    "Model",
    "Gain_vs_Persistence_pct",
    "Gain_vs_Ridge_pct",
    "Gain_vs_AR3_pct"
]].round(6).to_string(index=False))

print("\nTRAINING AND VALIDATION GAP")

print(summary[[
    "Model",
    "Parameters",
    "Mean_training_RMSE",
    "Mean_RMSE",
    "Mean_gap"
]].round(6).to_string(index=False))

comparisons = []

for baseline, extended in [
    ("M3_All_NoAux", "M4_All_Aux"),
    ("M2_History_Controls", "M5_History_Controls_Aux"),
    ("M2_History_Controls", "M3_All_NoAux"),
    ("M1_History", "M2_History_Controls")
]:

    first = runs[
        runs["Model"] == baseline
    ].set_index("Seed")

    second = runs[
        runs["Model"] == extended
    ].set_index("Seed")

    difference = (
        first["Mean_RMSE"] - second["Mean_RMSE"]
    )

    comparisons.append({
        "Baseline": baseline,
        "Extended": extended,
        "Mean_RMSE_difference": difference.mean(),
        "SD_difference": difference.std(ddof=1),
        "Mean_gain_pct":
            100 * difference.mean() /
            first["Mean_RMSE"].mean(),
        "Seeds_improved": int((difference > 0).sum())
    })

comparisons = pd.DataFrame(comparisons)

comparisons.to_csv(
    OUT / "Step26_Matched_Comparisons.csv",
    index=False
)

print("\nMATCHED ARCHITECTURE COMPARISONS")

print(
    comparisons.round(7).to_string(index=False)
)

print("\nSUMMARY")

print("Training runs completed:", len(runs))
print("Architectures evaluated:", len(summary))
print("Best neural configuration:", summary.iloc[0]["Model"])
print("Best neural RMSE:", summary.iloc[0]["Mean_RMSE"])
print("Persistence RMSE:", persistence)
print("Best Ridge RMSE:", ridge)
print("AR(3) RMSE:", ar3)
print("Test observations evaluated: 0")

print("\nResults saved:", OUT)
print("Checkpoints saved:", MODELS)

print("=" * 90)
print("STEP 27 HIDDEN 256 COMPLETED")
print("=" * 90)
