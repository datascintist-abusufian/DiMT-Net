from pathlib import Path

REV = Path(r"E:\Haque-Dissertation\DiMT-Net_Journal_Revision")

SOURCE = REV / "13_Source_Code"

original = SOURCE / "Step29_Original_Reproduction.py"

destination = SOURCE / "Step30A_Matched_NoAux.py"

OUT = (
    REV / "08_Ablation_Analysis" /
    "Step30A_Original_NoAux"
)

MODELS = (
    REV / "12_Trained_Models" /
    "Step30A_Original_NoAux"
)

OUT.mkdir(parents=True, exist_ok=True)
MODELS.mkdir(parents=True, exist_ok=True)

text = original.read_text(encoding="utf-8-sig")

def replace_once(text, old, new):

    if text.count(old) != 1:
        raise ValueError(
            f"Expected source pattern missing: {old}"
        )

    return text.replace(old, new, 1)

# Redirect all new outputs.

text = replace_once(
    text,
    '''OUT = (
    REV / "07_Hyperparameter_Sensitivity" /
    "Step29_Original_Reproduction"
)''',
    f'OUT = Path(r"{OUT}")'
)

text = replace_once(
    text,
    '''MODELS = (
    REV / "12_Trained_Models" /
    "Step29_Original_Reproduction"
)''',
    f'MODELS = Path(r"{MODELS}")'
)

# Change only the auxiliary loss contribution.

text = replace_once(
    text,
    "AUX_WEIGHT = 0.25",
    "AUX_WEIGHT = 0.0"
)

# Preserve training implementation.
# Replace the reproduction reporting block.

start = text.index(
    '    original = reference.loc[seed]'
)

text = text[:start]

text += r'''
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
'''

text = text.replace(
    "STEP 29: ORIGINAL DiMT-Net REPRODUCTION",
    "STEP 30A: MATCHED DiMT-Net WITHOUT AUXILIARY LOSS"
)

compile(text, str(destination), "exec")

destination.write_text(
    text,
    encoding="utf-8"
)

print("=" * 75)
print("STEP 30A SCRIPT GENERATED")
print("=" * 75)
print("Original architecture preserved.")
print("Original seeds preserved.")
print("Original training procedure preserved.")
print("Auxiliary loss weight changed from 0.25 to 0.00.")
print("Original files preserved.")
print("Test evaluation disabled.")
print("Script:", destination)
