import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

from pathlib import Path
import ast
import gc
import random
import time
import json
import hashlib

import numpy as np
import pandas as pd

import torch
import torch.nn as nn

from torch.utils.data import (
    TensorDataset,
    DataLoader
)

from sklearn.metrics import r2_score

REV = Path(
    r"E:\Haque-Dissertation\DiMT-Net_Journal_Revision"
)

ROOT = (
    REV / "06_ML_Benchmarks" /
    "Step32_Rolling_Origin"
)

DATA = ROOT / "Fold_Data"

MASKS = ROOT / "Step32D_Neural_Validation"

OUT = MASKS / "Step32D3_Results"

MODELS = (
    REV / "12_Trained_Models" /
    "Step32D3_Rolling_Neural"
)

SOURCE = (
    REV / "13_Source_Code" /
    "Step26_Residual_GRU.py"
)

OUT.mkdir(parents=True, exist_ok=True)
MODELS.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

torch.set_num_threads(
    min(4, os.cpu_count() or 1)
)

SEEDS = [42, 123, 2024]

HIDDEN = 64
LAYERS = 2
DROPOUT = 0.20
LR = 0.001
BATCH = 64
MAX_EPOCHS = 100
PATIENCE = 15
AUX_WEIGHT = 0.25
MIN_DELTA = 1e-6

print("=" * 95)
print("STEP 32D.3: NESTED ROLLING-ORIGIN NEURAL FORECASTING")
print("=" * 95)

print("PyTorch:", torch.__version__)
print("Device:", DEVICE)

if DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

print("Hidden units:", HIDDEN)
print("Seeds:", SEEDS)
print("Outer folds: 4")
print("Neural configurations: 5")
print("Expected evaluations: 60")
print("Test evaluation: DISABLED")

# ----------------------------------------------------------
# 1. Extract verified original architecture
# ----------------------------------------------------------

source = SOURCE.read_text(encoding="utf-8-sig")

tree = ast.parse(source)

nodes = [
    node for node in tree.body
    if (
        isinstance(node, ast.ClassDef)
        and node.name == "ResidualGRU"
    )
    or (
        isinstance(node, ast.FunctionDef)
        and node.name == "set_seed"
    )
]

if len(nodes) != 2:
    raise RuntimeError("Architecture extraction failed.")

module = ast.Module(
    body=nodes,
    type_ignores=[]
)

exec(
    compile(module, str(SOURCE), "exec"),
    globals()
)

print("Original GRU architecture extraction: PASS")

source_hash = hashlib.sha256(
    source.encode("utf-8")
).hexdigest()

script_hash = hashlib.sha256(
    Path(__file__).read_bytes()
).hexdigest()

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

# ----------------------------------------------------------
# 2. Atomic output saving
# ----------------------------------------------------------

def save_csv(frame, destination):

    temporary = destination.with_suffix(".tmp")

    frame.to_csv(
        temporary,
        index=False
    )

    os.replace(
        temporary,
        destination
    )


def save_checkpoint(content, destination):

    temporary = destination.with_suffix(".tmp")

    torch.save(content, temporary)

    os.replace(
        temporary,
        destination
    )


def fingerprint(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

# ----------------------------------------------------------
# 3. Internal training-only preprocessing
# ----------------------------------------------------------

def internal_preprocessing(
    neural,
    outer_mean,
    outer_std,
    fit_mask
):

    mask = neural[:, :, 18:].astype(bool)

    raw = (
        neural[:, :, :18].astype(np.float64)
        * outer_std
        + outer_mean
    )

    raw[mask] = np.nan

    medians = np.nanmedian(
        raw[fit_mask].reshape(-1, 18),
        axis=0
    )

    if not np.isfinite(medians).all():
        raise ValueError("Invalid internal medians.")

    imputed = np.where(
        np.isnan(raw),
        medians,
        raw
    )

    training = imputed[
        fit_mask
    ].reshape(-1, 18)

    means = training.mean(axis=0)

    stds = training.std(
        axis=0,
        ddof=0
    )

    stds = np.where(
        stds < 1e-12,
        1.0,
        stds
    )

    scaled = (
        imputed - means
    ) / stds

    output = np.concatenate(
        [
            scaled,
            mask.astype(float)
        ],
        axis=2
    ).astype(np.float32)

    if not np.isfinite(output).all():
        raise ValueError("Invalid internal features.")

    return output, medians, means, stds

# ----------------------------------------------------------
# 4. Metrics and feature selection
# ----------------------------------------------------------

def select_features(X, indices):

    selected = indices + [
        i + 18 for i in indices
    ]

    return np.ascontiguousarray(
        X[:, :, selected],
        dtype=np.float32
    )


def evaluate(actual, predicted):

    mae = np.mean(
        np.abs(actual - predicted),
        axis=0
    )

    rmse = np.sqrt(
        np.mean(
            (actual - predicted) ** 2,
            axis=0
        )
    )

    r2 = r2_score(
        actual,
        predicted,
        multioutput="raw_values"
    )

    return mae, rmse, r2

# ----------------------------------------------------------
# 5. Training function
# ----------------------------------------------------------

def train_network(
    X,
    delta,
    auxiliary_targets,
    seed,
    use_auxiliary,
    epochs,
    validation=None
):

    set_seed(seed)

    D = np.asarray(
        delta,
        dtype=np.float32
    )

    A = np.asarray(
        auxiliary_targets,
        dtype=np.float32
    )

    d_mean = D.mean(axis=0)
    d_std = D.std(axis=0)

    a_mean = A.mean(axis=0)
    a_std = A.std(axis=0)

    if (
        (d_std <= 0).any()
        or (a_std <= 0).any()
    ):
        raise ValueError("Invalid training target SD.")

    D_scaled = (D - d_mean) / d_std

    A_scaled = (A - a_mean) / a_std

    dataset = TensorDataset(
        torch.from_numpy(X),
        torch.from_numpy(D_scaled),
        torch.from_numpy(A_scaled)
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

    model = ResidualGRU(
        X.shape[2]
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=1e-4
    )

    criterion = nn.MSELoss()

    if validation is not None:

        X_stop, y_stop, previous_stop = validation

        stop_tensor = torch.from_numpy(
            X_stop
        ).to(DEVICE)

    best_score = np.inf
    best_epoch = 0
    waiting = 0

    curves = []

    for epoch in range(1, epochs + 1):

        model.train()

        total_loss = 0.0

        for xb, db, ab in loader:

            xb = xb.to(DEVICE)
            db = db.to(DEVICE)
            ab = ab.to(DEVICE)

            optimizer.zero_grad(set_to_none=True)

            primary, aux = model(xb)

            loss_primary = criterion(
                primary,
                db
            )

            if use_auxiliary:

                loss_aux = criterion(
                    aux,
                    ab
                )

                loss = (
                    loss_primary +
                    AUX_WEIGHT * loss_aux
                )

            else:

                loss = loss_primary

            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss.")

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                1.0
            )

            optimizer.step()

            total_loss += loss.item() * len(xb)

        record = {
            "Epoch": epoch,
            "Training_loss":
                total_loss / len(dataset)
        }

        if validation is not None:

            model.eval()

            with torch.no_grad():

                predicted_delta, _ = model(
                    stop_tensor
                )

                predicted_delta = (
                    predicted_delta.cpu().numpy()
                )

            prediction = (
                previous_stop +
                predicted_delta * d_std +
                d_mean
            )

            _, rmse, _ = evaluate(
                y_stop,
                prediction
            )

            score = float(rmse.mean())

            if not np.isfinite(score):
                raise ValueError(
                    "Invalid internal validation score."
                )

            record["Internal_RMSE"] = score

            if score < best_score - MIN_DELTA:

                best_score = score
                best_epoch = epoch
                waiting = 0

            else:

                waiting += 1

        curves.append(record)

        if (
            validation is not None
            and waiting >= PATIENCE
        ):
            break

    if validation is None:

        best_epoch = epochs
        best_score = np.nan

    if best_epoch < 1:
        raise ValueError("No valid training epoch.")

    scaling = {
        "d_mean": d_mean,
        "d_std": d_std,
        "a_mean": a_mean,
        "a_std": a_std
    }

    return (
        model,
        best_epoch,
        best_score,
        scaling,
        pd.DataFrame(curves)
    )

# ----------------------------------------------------------
# 6. Prediction function
# ----------------------------------------------------------

def predict_network(
    model,
    X,
    previous,
    scaling
):

    model.eval()

    with torch.inference_mode():

        inputs = torch.from_numpy(
            X
        ).to(DEVICE)

        delta, _ = model(inputs)

        delta = delta.cpu().numpy()

    prediction = (
        previous +
        delta * scaling["d_std"] +
        scaling["d_mean"]
    )

    if not np.isfinite(prediction).all():
        raise ValueError("Invalid neural predictions.")

    return prediction

# ----------------------------------------------------------
# 7. Rolling-origin experiments
# ----------------------------------------------------------

records = []
target_records = []
prediction_frames = []

counter = 0

for fold in [1, 2, 3, 4]:

    print("\n" + "=" * 95)
    print("OUTER FOLD:", fold)
    print("=" * 95)

    data_file = DATA / f"Step32B_Fold{fold}.npz"

    mask_file = MASKS / f"Step32D2_Fold{fold}_Masks.npz"

    data_hash = fingerprint(data_file)
    mask_hash = fingerprint(mask_file)

    with np.load(
        data_file,
        allow_pickle=False
    ) as a:

        X_train = a["X_train"]
        X_val = a["X_val"]

        Y_train = a["Y_train"]
        Y_val = a["Y_val"]

        D_train = a["Delta_train"]

        A_train = a["Aux_train"]

        P_train = a["Previous_train"]
        P_val = a["Previous_val"]

        train_year = a["Year_train"]
        val_year = a["Year_val"]

        train_iso = a["ISO_train"]
        val_iso = a["ISO_val"]

        outer_mean = a["Training_mean"]
        outer_std = a["Training_std"]
        outer_median = a["Training_median"]

        targets = a["Primary_names"].tolist()

    with np.load(
        mask_file,
        allow_pickle=False
    ) as m:

        internal_train = m["internal_train"].astype(bool)

        internal_val = m["internal_val"].astype(bool)

        if not np.array_equal(
            m["train_iso"],
            train_iso
        ):
            raise ValueError("Internal ISO mismatch.")

        if not np.array_equal(
            m["train_year"],
            train_year
        ):
            raise ValueError("Internal year mismatch.")

        if not np.array_equal(
            m["outer_val_iso"],
            val_iso
        ):
            raise ValueError("Outer ISO mismatch.")

        if not np.array_equal(
            m["outer_val_year"],
            val_year
        ):
            raise ValueError("Outer year mismatch.")

    if not np.all(
        internal_train ^ internal_val
    ):
        raise ValueError("Invalid internal split.")

    if (
        train_year[internal_train].max()
        >= train_year[internal_val].min()
    ):
        raise ValueError("Internal temporal leakage.")

    if train_year.max() >= val_year.min():
        raise ValueError("Outer temporal leakage.")

    if val_year.max() > 2021:
        raise ValueError("Reserved test observations detected.")

    # Restore original observed inputs directly from Step24
    # to avoid rounding introduced by reversing float32 scaling.

    extended_files = list(
        (
            REV / "06_ML_Benchmarks" /
            "Extended_Data"
        ).rglob("Step24_Extended_DiMTNet_Arrays.npz")
    )

    if len(extended_files) != 1:
        raise ValueError("Step24 array file mismatch.")

    with np.load(
        extended_files[0],
        allow_pickle=False
    ) as raw:

        raw_years = raw["target_year"]

        raw_select = (
            (raw_years >= 2005) &
            (raw_years <= train_year.max())
        )

        raw_X = raw["X_raw"][
            raw_select
        ].astype(np.float64)

        raw_mask = raw["X_missing"][
            raw_select
        ].astype(bool)

        if not np.array_equal(
            raw["iso3"][raw_select],
            train_iso
        ):
            raise ValueError("Raw feature ISO mismatch.")

        if not np.array_equal(
            raw_years[raw_select],
            train_year
        ):
            raise ValueError("Raw feature year mismatch.")

    raw_X[raw_mask] = np.nan

    internal_median = np.nanmedian(
        raw_X[internal_train].reshape(-1, 18),
        axis=0
    )

    raw_imputed = np.where(
        np.isnan(raw_X),
        internal_median,
        raw_X
    )

    internal_flat = raw_imputed[
        internal_train
    ].reshape(-1, 18)

    internal_mean = internal_flat.mean(axis=0)
    internal_std = internal_flat.std(axis=0)

    internal_std = np.where(
        internal_std < 1e-12,
        1.0,
        internal_std
    )

    internal_X = np.concatenate(
        [
            (raw_imputed - internal_mean) / internal_std,
            raw_mask.astype(float)
        ],
        axis=2
    ).astype(np.float32)

    if not np.isfinite(internal_X).all():
        raise ValueError("Invalid internal preprocessing.")

    np.savez_compressed(
        OUT / f"Fold{fold}_Internal_Preprocessing.npz",
        median=internal_median,
        mean=internal_mean,
        std=internal_std
    )

    print("Internal training:", internal_train.sum())
    print("Early stopping:", internal_val.sum())
    print("Complete refit:", len(X_train))
    print("Outer validation:", len(X_val))

    print(
        "Outer validation years:",
        val_year.min(), "-", val_year.max()
    )

    print("Internal preprocessing: PASS")

    for name, (indices, auxiliary) in experiments.items():

        inner_features = select_features(
            internal_X,
            indices
        )

        refit_features = select_features(
            X_train,
            indices
        )

        outer_features = select_features(
            X_val,
            indices
        )

        for seed in SEEDS:

            counter += 1

            run_id = f"Fold{fold}_{name}_Seed{seed}"

            folder = OUT / run_id

            folder.mkdir(
                parents=True,
                exist_ok=True
            )

            model_file = MODELS / f"{run_id}.pt"

            metric_file = folder / "Metrics.csv"

            prediction_file = folder / "Predictions.csv"

            target_file = folder / "Target_Metrics.csv"

            print("\n" + "-" * 85)
            print(
                f"RUN {counter}/60 | {run_id}",
                flush=True
            )

            required_files = [
                model_file,
                metric_file,
                prediction_file,
                target_file,
                folder / "Internal_Curve.csv",
                folder / "Refit_Curve.csv"
            ]

            if all(
                f.exists() and f.stat().st_size > 0
                for f in required_files
            ):

                previous = pd.read_csv(metric_file)

                if (
                    len(previous) == 1
                    and previous.iloc[0]["Source_hash"]
                        == source_hash
                    and previous.iloc[0]["Script_hash"]
                        == script_hash
                    and previous.iloc[0]["Data_hash"]
                        == data_hash
                    and previous.iloc[0]["Mask_hash"]
                        == mask_hash
                    and previous.iloc[0]["Run_ID"]
                        == run_id
                ):

                    saved_predictions = pd.read_csv(
                        prediction_file
                    )

                    saved_targets = pd.read_csv(
                        target_file
                    )

                    if (
                        len(saved_predictions)
                        == len(Y_val) * 3
                        and len(saved_targets) == 3
                    ):

                        records.append(
                            previous.iloc[0].to_dict()
                        )

                        target_records.extend(
                            saved_targets.to_dict("records")
                        )

                        prediction_frames.append(
                            saved_predictions
                        )

                        print("Completed run restored.")

                        continue

            start = time.perf_counter()

            # ----------------------------------------------
            # Stage A: internal early stopping
            # ----------------------------------------------

            (
                selection_model,
                selected_epoch,
                internal_score,
                _,
                internal_curve
            ) = train_network(
                inner_features[internal_train],
                D_train[internal_train],
                A_train[internal_train],
                seed,
                auxiliary,
                MAX_EPOCHS,
                validation=(
                    inner_features[internal_val],
                    Y_train[internal_val],
                    P_train[internal_val]
                )
            )

            print(
                "Selected epoch:", selected_epoch,
                "| Internal RMSE:",
                round(internal_score, 7),
                flush=True
            )

            save_csv(
                internal_curve,
                folder / "Internal_Curve.csv"
            )

            del selection_model
            gc.collect()

            if DEVICE.type == "cuda":
                torch.cuda.empty_cache()

            # ----------------------------------------------
            # Stage B: fresh complete training refit
            # ----------------------------------------------

            (
                model,
                refit_epoch,
                _,
                scaling,
                refit_curve
            ) = train_network(
                refit_features,
                D_train,
                A_train,
                seed,
                auxiliary,
                selected_epoch,
                validation=None
            )

            if refit_epoch != selected_epoch:
                raise ValueError("Refit epoch mismatch.")

            save_csv(
                refit_curve,
                folder / "Refit_Curve.csv"
            )

            # ----------------------------------------------
            # Stage C: outer validation evaluation
            # ----------------------------------------------

            prediction = predict_network(
                model,
                outer_features,
                P_val,
                scaling
            )

            training_prediction = predict_network(
                model,
                refit_features,
                P_train,
                scaling
            )

            mae, rmse, r2 = evaluate(
                Y_val,
                prediction
            )

            _, train_rmse, _ = evaluate(
                Y_train,
                training_prediction
            )

            if not np.isfinite(
                np.concatenate([mae, rmse, r2])
            ).all():
                raise ValueError("Invalid evaluation metrics.")

            parameters = sum(
                p.numel()
                for p in model.parameters()
            )

            local_targets = []
            local_predictions = []

            for j, target in enumerate(targets):

                local_targets.append({
                    "Run_ID": run_id,
                    "Fold": fold,
                    "Model": name,
                    "Seed": seed,
                    "Target": target,
                    "N": len(Y_val),
                    "MAE": mae[j],
                    "RMSE": rmse[j],
                    "R2": r2[j],
                    "Bias": np.mean(
                        prediction[:, j] - Y_val[:, j]
                    )
                })

                local_predictions.append(
                    pd.DataFrame({
                        "Run_ID": run_id,
                        "Fold": fold,
                        "Model": name,
                        "Seed": seed,
                        "Target": target,
                        "iso3": val_iso,
                        "Year": val_year,
                        "Actual": Y_val[:, j],
                        "Predicted": prediction[:, j],
                        "Error":
                            prediction[:, j] - Y_val[:, j],
                        "Squared_error":
                            (prediction[:, j] - Y_val[:, j]) ** 2
                    })
                )

            local_predictions = pd.concat(
                local_predictions,
                ignore_index=True
            )

            record = {
                "Run_ID": run_id,
                "Fold": fold,
                "Model": name,
                "Seed": seed,
                "Hidden_size": HIDDEN,
                "Input_channels": refit_features.shape[2],
                "Auxiliary": auxiliary,
                "Aux_weight":
                    AUX_WEIGHT if auxiliary else 0.0,
                "Parameters": parameters,
                "Internal_training_N":
                    int(internal_train.sum()),
                "Internal_validation_N":
                    int(internal_val.sum()),
                "Refit_N": len(X_train),
                "Outer_validation_N": len(X_val),
                "Selected_epoch": selected_epoch,
                "Selection_epochs_run": len(internal_curve),
                "Internal_RMSE": internal_score,
                "Training_RMSE": train_rmse.mean(),
                "Mean_MAE": mae.mean(),
                "Mean_RMSE": rmse.mean(),
                "Mean_R2": r2.mean(),
                "Generalisation_gap":
                    rmse.mean() - train_rmse.mean(),
                "Runtime_seconds":
                    time.perf_counter() - start,
                "Source_hash": source_hash,
                "Script_hash": script_hash,
                "Data_hash": data_hash,
                "Mask_hash": mask_hash
            }

            # Save checkpoint before completion record.

            checkpoint = {
                "model_state": {
                    key: value.detach().cpu()
                    for key, value in model.state_dict().items()
                },
                "model_name": name,
                "fold": fold,
                "seed": seed,
                "hidden_size": HIDDEN,
                "layers": LAYERS,
                "dropout": DROPOUT,
                "input_channels": refit_features.shape[2],
                "indices": indices,
                "auxiliary": auxiliary,
                "aux_weight":
                    AUX_WEIGHT if auxiliary else 0.0,
                "selected_epoch": selected_epoch,
                "delta_mean":
                    torch.tensor(scaling["d_mean"]),
                "delta_std":
                    torch.tensor(scaling["d_std"]),
                "aux_mean":
                    torch.tensor(scaling["a_mean"]),
                "aux_std":
                    torch.tensor(scaling["a_std"]),
                "feature_mean":
                    torch.tensor(outer_mean),
                "feature_std":
                    torch.tensor(outer_std),
                "feature_median":
                    torch.tensor(outer_median),
                "source_hash": source_hash
            }

            save_checkpoint(
                checkpoint,
                model_file
            )

            save_csv(
                pd.DataFrame(local_targets),
                target_file
            )

            save_csv(
                local_predictions,
                prediction_file
            )

            save_csv(
                pd.DataFrame([record]),
                metric_file
            )

            records.append(record)

            target_records.extend(local_targets)

            prediction_frames.append(
                local_predictions
            )

            save_csv(
                pd.DataFrame(records),
                OUT / "Step32D3_Progress.csv"
            )

            print(
                "COMPLETED",
                "| Epoch:", selected_epoch,
                "| MAE:", round(mae.mean(), 7),
                "| RMSE:", round(rmse.mean(), 7),
                "| R2:", round(r2.mean(), 7),
                "| Seconds:",
                round(record["Runtime_seconds"], 1),
                flush=True
            )

            del model, checkpoint

            gc.collect()

            if DEVICE.type == "cuda":
                torch.cuda.empty_cache()

# ----------------------------------------------------------
# 8. Final integrity checks
# ----------------------------------------------------------

runs = pd.DataFrame(records)

targets_table = pd.DataFrame(target_records)

predictions = pd.concat(
    prediction_frames,
    ignore_index=True
)

if len(runs) != 60:
    raise ValueError("Expected 60 completed neural evaluations.")

if len(targets_table) != 180:
    raise ValueError("Expected 180 target-level results.")

if len(predictions) != 96300:
    raise ValueError("Unexpected prediction record count.")

if runs["Run_ID"].duplicated().any():
    raise ValueError("Duplicate neural run identifiers.")

if predictions.duplicated(
    ["Fold", "Model", "Seed", "Target", "iso3", "Year"]
).any():
    raise ValueError("Duplicate neural predictions.")

if predictions["Year"].max() > 2021:
    raise ValueError("Test period detected.")

if not (
    runs.groupby(
        ["Fold", "Model"]
    ).size() == 3
).all():
    raise ValueError("Incomplete matched seeds.")

save_csv(
    runs,
    OUT / "Step32D3_Individual_Runs.csv"
)

save_csv(
    targets_table,
    OUT / "Step32D3_Target_Metrics.csv"
)

save_csv(
    predictions,
    OUT / "Step32D3_All_Predictions.csv"
)

# ----------------------------------------------------------
# 9. Fold-level neural performance
# ----------------------------------------------------------

fold_summary = runs.groupby(
    ["Fold", "Model"],
    as_index=False
).agg(
    Seeds=("Seed", "size"),
    Mean_MAE=("Mean_MAE", "mean"),
    Mean_RMSE=("Mean_RMSE", "mean"),
    SD_RMSE=("Mean_RMSE", "std"),
    Mean_R2=("Mean_R2", "mean"),
    Mean_epoch=("Selected_epoch", "mean"),
    Mean_gap=("Generalisation_gap", "mean")
)

save_csv(
    fold_summary,
    OUT / "Step32D3_Fold_Summary.csv"
)

ranking = fold_summary.groupby(
    "Model",
    as_index=False
).agg(
    Folds=("Fold", "nunique"),
    Mean_MAE=("Mean_MAE", "mean"),
    Mean_RMSE=("Mean_RMSE", "mean"),
    SD_RMSE_across_folds=("Mean_RMSE", "std"),
    Mean_R2=("Mean_R2", "mean"),
    Mean_epoch=("Mean_epoch", "mean"),
    Mean_gap=("Mean_gap", "mean")
)

ranking = ranking.sort_values(
    "Mean_RMSE"
).reset_index(drop=True)

ranking.insert(
    0,
    "Rank",
    np.arange(1, len(ranking) + 1)
)

# ----------------------------------------------------------
# 10. Compare against conventional benchmarks
# ----------------------------------------------------------

benchmark_file = (
    ROOT / "Step32C_Conventional_Benchmarks" /
    "Step32C_Rolling_Ranking.csv"
)

benchmarks = pd.read_csv(
    benchmark_file
).set_index("Model")

for label, benchmark in [
    ("Persistence", "Persistence"),
    ("AR1", "AR(1)"),
    ("Ridge", "Ridge_Residual_F1_History")
]:

    reference = benchmarks.loc[
        benchmark, "Mean_RMSE"
    ]

    ranking[f"Gain_vs_{label}_pct"] = (
        100 * (
            reference - ranking["Mean_RMSE"]
        ) / reference
    )

save_csv(
    ranking,
    OUT / "Step32D3_Neural_Ranking.csv"
)

# ----------------------------------------------------------
# 11. Matched ablation comparisons
# ----------------------------------------------------------

comparisons = [
    (
        "M1_History",
        "M2_History_Controls",
        "Additional_controls"
    ),
    (
        "M2_History_Controls",
        "M3_All_NoAux",
        "Digital_features"
    ),
    (
        "M3_All_NoAux",
        "M4_All_Aux",
        "Auxiliary_with_digital"
    ),
    (
        "M2_History_Controls",
        "M5_History_Controls_Aux",
        "Auxiliary_without_digital"
    ),
    (
        "M1_History",
        "M4_All_Aux",
        "Full_model_vs_history"
    )
]

comparison_records = []

for baseline, extended, label in comparisons:

    a = runs[
        runs["Model"] == baseline
    ].set_index(["Fold", "Seed"])

    b = runs[
        runs["Model"] == extended
    ].set_index(["Fold", "Seed"])

    if not a.index.sort_values().equals(
        b.index.sort_values()
    ):
        raise ValueError("Unmatched ablation runs.")

    a = a.sort_index()
    b = b.sort_index()

    differences = (
        a["Mean_RMSE"] - b["Mean_RMSE"]
    )

    fold_differences = differences.groupby(
        level="Fold"
    ).mean()

    comparison_records.append({
        "Comparison": label,
        "Baseline": baseline,
        "Extended": extended,
        "Baseline_RMSE": a["Mean_RMSE"].mean(),
        "Extended_RMSE": b["Mean_RMSE"].mean(),
        "Mean_RMSE_gain": differences.mean(),
        "Gain_pct":
            100 * differences.mean() /
            a["Mean_RMSE"].mean(),
        "Seed_fold_pairs_improved":
            int((differences > 0).sum()),
        "Total_pairs": len(differences),
        "Folds_improved":
            int((fold_differences > 0).sum())
    })

comparison_table = pd.DataFrame(
    comparison_records
)

save_csv(
    comparison_table,
    OUT / "Step32D3_Matched_Ablations.csv"
)

# ----------------------------------------------------------
# 12. Final console output
# ----------------------------------------------------------

print("\n" + "=" * 110)
print("FINAL ROLLING-ORIGIN NEURAL RANKING")
print("=" * 110)

print(
    ranking.round(7).to_string(index=False)
)

print("\n" + "=" * 110)
print("FOLD-SPECIFIC NEURAL PERFORMANCE")
print("=" * 110)

print(
    fold_summary.round(7).to_string(index=False)
)

print("\n" + "=" * 110)
print("MATCHED NEURAL ABLATION RESULTS")
print("=" * 110)

print(
    comparison_table.round(7).to_string(index=False)
)

print("\n" + "=" * 95)
print("FINAL SUMMARY")
print("=" * 95)

print("Neural evaluations:", len(runs))
print("Architectures:", runs["Model"].nunique())
print("Temporal folds:", runs["Fold"].nunique())
print("Random seeds:", runs["Seed"].nunique())
print("Target-level results:", len(targets_table))
print("Prediction records:", len(predictions))

print(
    "Checkpoint files:",
    len(list(MODELS.glob("*.pt")))
)

print(
    "Best neural model:",
    ranking.iloc[0]["Model"]
)

print(
    "Best neural RMSE:",
    ranking.iloc[0]["Mean_RMSE"]
)

print(
    "Persistence RMSE:",
    benchmarks.loc["Persistence", "Mean_RMSE"]
)

print(
    "Best residual Ridge RMSE:",
    benchmarks.loc[
        "Ridge_Residual_F1_History",
        "Mean_RMSE"
    ]
)

print(
    "Internal runs reaching 100 epochs:",
    int(
        (runs["Selection_epochs_run"] == 100).sum()
    )
)

print("Outer validation used for early stopping: NO")
print("Test observations evaluated: 0")
print("Results saved:", OUT)
print("Checkpoints saved:", MODELS)

print("=" * 95)
print("STEP 32D.3 COMPLETED")
print("=" * 95)
