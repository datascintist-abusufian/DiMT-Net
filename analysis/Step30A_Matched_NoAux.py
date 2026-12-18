import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import random
import copy
import time

from pathlib import Path

from torch.utils.data import TensorDataset, DataLoader

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

BASE = Path(r"E:\Haque-Dissertation")
REV = BASE / "DiMT-Net_Journal_Revision"

AI = BASE / "analysis_outputs" / "ai_models"

OUT = Path(r"E:\Haque-Dissertation\DiMT-Net_Journal_Revision\08_Ablation_Analysis\Step30A_Original_NoAux")

MODELS = Path(r"E:\Haque-Dissertation\DiMT-Net_Journal_Revision\12_Trained_Models\Step30A_Original_NoAux")

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

HIDDEN_DIM = 128
NUM_LAYERS = 2
DROPOUT = 0.20
ATTENTION_DIM = 64
LEARNING_RATE = 5e-4
WEIGHT_DECAY = 1e-4
AUX_WEIGHT = 0.0
BATCH_SIZE = 64
MAX_EPOCHS = 300
PATIENCE = 30
SEEDS = [42, 123, 2026]

print("=" * 85)
print("STEP 30A: MATCHED DiMT-Net WITHOUT AUXILIARY LOSS")
print("=" * 85)

print("PyTorch:", torch.__version__)
print("Device:", DEVICE)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

print("Hidden dimension:", HIDDEN_DIM)
print("Seeds:", SEEDS)
print("Test evaluation: DISABLED")

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

with np.load(
    AI / "splits" / "DiMTNet_model_ready_arrays.npz",
    allow_pickle=False
) as data:

    X_train_np = data[
        "X_neural_train"
    ].astype(np.float32)

    X_val_np = data[
        "X_neural_val"
    ].astype(np.float32)

    Y_train_all = data[
        "Y_all_scaled_train"
    ].astype(np.float32)

    Y_train_raw = data[
        "Y_all_raw_train"
    ].astype(np.float32)

    Y_val_all_raw = data[
        "Y_all_raw_val"
    ].astype(np.float32)

    target_mean = data[
        "target_mean"
    ].astype(np.float32)

    target_std = data[
        "target_std"
    ].astype(np.float32)

    target_names = data[
        "target_names"
    ].astype(str)

    primary_idx = data[
        "primary_target_indices"
    ].astype(int)

    aux_idx = data[
        "aux_target_indices"
    ].astype(int)

primary_names = target_names[primary_idx]

primary_mean = target_mean[primary_idx]
primary_std = target_std[primary_idx]

Y_val_primary_raw = Y_val_all_raw[:, primary_idx]
Y_train_primary_raw = Y_train_raw[:, primary_idx]

if X_train_np.shape != (2488, 5, 30):
    raise ValueError("Unexpected training dimensions.")

if X_val_np.shape != (537, 5, 30):
    raise ValueError("Unexpected validation dimensions.")

print("Training shape:", X_train_np.shape)
print("Validation shape:", X_val_np.shape)
print("Primary targets:", primary_names)

X_train_tensor = torch.tensor(
    X_train_np,
    dtype=torch.float32
)

Y_train_tensor = torch.tensor(
    Y_train_all,
    dtype=torch.float32
)

X_val_tensor = torch.tensor(
    X_val_np,
    dtype=torch.float32,
    device=DEVICE
)

def inverse_primary(y):

    return (
        y * primary_std[None, :]
        + primary_mean[None, :]
    )

class FinalDiMTNet(nn.Module):

    def __init__(
        self,
        input_dim=30,
        hidden_dim=128,
        num_layers=2,
        dropout=0.20,
        attention_dim=64,
        use_attention=False
    ):

        super().__init__()

        self.use_attention = use_attention

        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout
        )

        # Preserve original Cell 11 initialisation order.

        self.attention_projection = nn.Linear(
            hidden_dim,
            attention_dim
        )

        self.attention_score = nn.Linear(
            attention_dim,
            1,
            bias=False
        )

        self.shared = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        self.primary_head = nn.Linear(
            hidden_dim, 3
        )

        self.auxiliary_head = nn.Linear(
            hidden_dim, 3
        )

    def forward(self, x):

        sequence_output, hidden = self.gru(x)

        if self.use_attention:

            attention_hidden = torch.tanh(
                self.attention_projection(sequence_output)
            )

            logits = self.attention_score(
                attention_hidden
            ).squeeze(-1)

            weights = torch.softmax(logits, dim=1)

            context = torch.sum(
                sequence_output * weights.unsqueeze(-1),
                dim=1
            )

        else:

            context = hidden[-1]

            weights = torch.zeros(
                x.shape[0],
                x.shape[1],
                device=x.device
            )

        representation = self.shared(context)

        primary = self.primary_head(representation)
        auxiliary = self.auxiliary_head(representation)

        return primary, auxiliary

reference = pd.read_csv(
    AI / "tables" /
    "DiMTNet_final_attention_check_runs.csv"
)

reference = reference[
    reference["Variant"].str.strip()
    == "No attention + auxiliary"
].set_index("Seed")

if set(reference.index) != set(SEEDS):
    raise ValueError("Original reference seeds mismatch.")

criterion = nn.MSELoss()

runs = []
curves = []
target_records = []
predictions = []

for seed in SEEDS:

    print("\n" + "=" * 75)
    print("TRAINING SEED:", seed)
    print("=" * 75, flush=True)

    set_seed(seed)

    start = time.time()

    generator = torch.Generator()
    generator.manual_seed(seed)

    loader = DataLoader(
        TensorDataset(
            X_train_tensor,
            Y_train_tensor
        ),
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator
    )

    model = FinalDiMTNet(
        input_dim=X_train_np.shape[2],
        hidden_dim=HIDDEN_DIM,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT,
        attention_dim=ATTENTION_DIM,
        use_attention=False
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    total_parameters = sum(
        p.numel() for p in model.parameters()
    )

    active_parameters = sum(
        p.numel()
        for name, p in model.named_parameters()
        if not name.startswith("attention_")
    )

    best_rmse = np.inf
    best_epoch = 0
    best_state = None
    patience_counter = 0

    for epoch in range(1, MAX_EPOCHS + 1):

        model.train()

        total_loss = 0.0

        for xb, yb_all in loader:

            xb = xb.to(DEVICE)
            yb_all = yb_all.to(DEVICE)

            y_primary = yb_all[:, primary_idx]
            y_aux = yb_all[:, aux_idx]

            optimizer.zero_grad()

            pred_primary, pred_aux = model(xb)

            primary_loss = criterion(
                pred_primary,
                y_primary
            )

            auxiliary_loss = criterion(
                pred_aux,
                y_aux
            )

            loss = (
                primary_loss +
                AUX_WEIGHT * auxiliary_loss
            )

            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss.")

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            optimizer.step()

            total_loss += loss.item() * len(xb)

        model.eval()

        with torch.no_grad():

            pred_scaled, _ = model(X_val_tensor)

            pred_raw = inverse_primary(
                pred_scaled.cpu().numpy()
            )

        rmses = []

        for j in range(3):

            rmse = np.sqrt(
                mean_squared_error(
                    Y_val_primary_raw[:, j],
                    pred_raw[:, j]
                )
            )

            rmses.append(rmse)

        mean_rmse = float(np.mean(rmses))

        curves.append({
            "Seed": seed,
            "Epoch": epoch,
            "Training_loss": total_loss / len(loader.dataset),
            "Validation_RMSE": mean_rmse
        })

        if mean_rmse < best_rmse - 1e-5:

            best_rmse = mean_rmse
            best_epoch = epoch

            best_state = copy.deepcopy(
                model.state_dict()
            )

            patience_counter = 0

        else:
            patience_counter += 1

        if epoch == 1 or epoch % 25 == 0:

            print(
                f"Epoch {epoch:03d} | "
                f"Validation RMSE {mean_rmse:.7f} | "
                f"Best {best_rmse:.7f}",
                flush=True
            )

        if patience_counter >= PATIENCE:
            break

    if best_state is None:
        raise ValueError("Training produced no checkpoint.")

    model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():

        pred_scaled, _ = model(X_val_tensor)

        pred_raw = inverse_primary(
            pred_scaled.cpu().numpy()
        )

        train_scaled, _ = model(
            X_train_tensor.to(DEVICE)
        )

        train_raw = inverse_primary(
            train_scaled.cpu().numpy()
        )

    maes = []
    rmses = []
    r2s = []
    training_rmses = []

    for j, target in enumerate(primary_names):

        mae = mean_absolute_error(
            Y_val_primary_raw[:, j],
            pred_raw[:, j]
        )

        rmse = np.sqrt(
            mean_squared_error(
                Y_val_primary_raw[:, j],
                pred_raw[:, j]
            )
        )

        r2 = r2_score(
            Y_val_primary_raw[:, j],
            pred_raw[:, j]
        )

        training_rmse = np.sqrt(
            mean_squared_error(
                Y_train_primary_raw[:, j],
                train_raw[:, j]
            )
        )

        maes.append(mae)
        rmses.append(rmse)
        r2s.append(r2)
        training_rmses.append(training_rmse)

        target_records.append({
            "Seed": seed,
            "Target": target,
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2,
            "Training_RMSE": training_rmse
        })

        predictions.append(
            pd.DataFrame({
                "Seed": seed,
                "Target": target,
                "Validation_position":
                    np.arange(len(pred_raw)),
                "Actual": Y_val_primary_raw[:, j],
                "Predicted": pred_raw[:, j]
            })
        )

    observed_rmse = float(np.mean(rmses))
    observed_mae = float(np.mean(maes))
    observed_r2 = float(np.mean(r2s))


    original = reference.loc[seed]

    difference = (
        observed_rmse - original["Mean_RMSE"]
    )

    relative_gain = (
        100 * difference / observed_rmse
    )

    runs.append({
        "Seed": seed,
        "Hidden_size": HIDDEN_DIM,
        "Aux_weight": AUX_WEIGHT,
        "Best_epoch": best_epoch,
        "Epochs_run": epoch,
        "NoAux_MAE": observed_mae,
        "NoAux_RMSE": observed_rmse,
        "NoAux_R2": observed_r2,
        "Aux_MAE": original["Mean_MAE"],
        "Aux_RMSE": original["Mean_RMSE"],
        "Aux_R2": original["Mean_R2"],
        "RMSE_gain_from_aux": difference,
        "RMSE_gain_pct": relative_gain,
        "MAE_gain_from_aux":
            observed_mae - original["Mean_MAE"],
        "R2_gain_from_aux":
            original["Mean_R2"] - observed_r2,
        "Training_RMSE": np.mean(training_rmses),
        "Generalisation_gap":
            observed_rmse - np.mean(training_rmses),
        "Total_parameters": total_parameters,
        "Active_parameters_excluding_unused_heads":
            sum(
                p.numel()
                for name, p in model.named_parameters()
                if not name.startswith("attention_")
                and not name.startswith("auxiliary_head")
            ),
        "Runtime_seconds": time.time() - start
    })

    torch.save(
        {
            "model_state": {
                k: v.detach().cpu()
                for k, v in best_state.items()
            },
            "seed": seed,
            "hidden_dim": HIDDEN_DIM,
            "best_epoch": best_epoch,
            "aux_weight": AUX_WEIGHT,
            "use_attention": False
        },
        MODELS / f"NoAux_H128_Seed{seed}.pt"
    )

    pd.DataFrame(runs).to_csv(
        OUT / "Step30A_Matched_Runs.csv",
        index=False
    )

    pd.DataFrame(curves).to_csv(
        OUT / "Step30A_Learning_Curves.csv",
        index=False
    )

    pd.DataFrame(target_records).to_csv(
        OUT / "Step30A_Target_Metrics.csv",
        index=False
    )

    pd.concat(
        predictions,
        ignore_index=True
    ).to_csv(
        OUT / "Step30A_Validation_Predictions.csv",
        index=False
    )

    print("\nSEED RESULT")

    print("Seed:", seed)
    print("Best epoch:", best_epoch)
    print("Without auxiliary RMSE:", observed_rmse)
    print("With auxiliary RMSE:", original["Mean_RMSE"])
    print("Auxiliary RMSE gain:", difference)
    print("Auxiliary gain (%):", relative_gain)

    del model, optimizer, best_state

    if DEVICE.type == "cuda":

        torch.cuda.synchronize()
        torch.cuda.empty_cache()

runs = pd.DataFrame(runs)

summary = pd.DataFrame([
    {
        "Model": "Original_DiMTNet_Aux",
        "Mean_MAE": runs["Aux_MAE"].mean(),
        "Mean_RMSE": runs["Aux_RMSE"].mean(),
        "SD_RMSE": runs["Aux_RMSE"].std(ddof=1),
        "Mean_R2": runs["Aux_R2"].mean()
    },
    {
        "Model": "Matched_DiMTNet_NoAux",
        "Mean_MAE": runs["NoAux_MAE"].mean(),
        "Mean_RMSE": runs["NoAux_RMSE"].mean(),
        "SD_RMSE": runs["NoAux_RMSE"].std(ddof=1),
        "Mean_R2": runs["NoAux_R2"].mean()
    }
])

summary.to_csv(
    OUT / "Step30A_Matched_Summary.csv",
    index=False
)

gain = (
    100 *
    (
        runs["NoAux_RMSE"].mean()
        - runs["Aux_RMSE"].mean()
    )
    / runs["NoAux_RMSE"].mean()
)

print("\n" + "=" * 85)
print("STEP 30A: FINAL MATCHED AUXILIARY ABLATION")
print("=" * 85)

print("\nSEED-LEVEL COMPARISON")

print(runs[[
    "Seed",
    "Best_epoch",
    "NoAux_RMSE",
    "Aux_RMSE",
    "RMSE_gain_from_aux",
    "RMSE_gain_pct"
]].round(7).to_string(index=False))

print("\nMODEL SUMMARY")

print(summary.round(7).to_string(index=False))

print("\nTRAINING AND VALIDATION GAP")

print(runs[[
    "Seed",
    "Training_RMSE",
    "NoAux_RMSE",
    "Generalisation_gap"
]].round(7).to_string(index=False))

print("\nSUMMARY")

print("Training runs:", len(runs))

print(
    "Mean RMSE without auxiliary:",
    runs["NoAux_RMSE"].mean()
)

print(
    "Mean RMSE with auxiliary:",
    runs["Aux_RMSE"].mean()
)

print(
    "Mean paired RMSE gain:",
    runs["RMSE_gain_from_aux"].mean()
)

print(
    "Paired RMSE gain SD:",
    runs["RMSE_gain_from_aux"].std(ddof=1)
)

print("Overall auxiliary gain (%):", gain)

print(
    "Seeds improved by auxiliary supervision:",
    (runs["RMSE_gain_from_aux"] > 0).sum(),
    "/ 3"
)

print("Test observations evaluated: 0")

print("\nResults saved:", OUT)
print("Checkpoints saved:", MODELS)

print("=" * 85)
print("STEP 30A COMPLETED")
print("=" * 85)
