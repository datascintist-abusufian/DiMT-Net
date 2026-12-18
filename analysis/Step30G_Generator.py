from pathlib import Path

REV = Path(
    r"E:\Haque-Dissertation\DiMT-Net_Journal_Revision"
)

SOURCE = (
    REV / "13_Source_Code" /
    "Step30D_GPU_Verification.py"
)

DESTINATION = (
    REV / "13_Source_Code" /
    "Step30G_Final_Verification.py"
)

source = SOURCE.read_text(encoding="utf-8-sig")

source = source.replace(
    "Step30C_Original_Hidden_Size",
    "Step30F_Extended_Budget"
)

source = source.replace(
    "Step30C_Individual_Runs.csv",
    "Step30F2_Individual_Runs.csv"
)

source = source.replace(
    "Step30D_GPU_Checkpoint_Verification.csv",
    "Step30G_GPU_Checkpoint_Verification.csv"
)

source = source.replace(
    "Step30D_Verification_Summary.csv",
    "Step30G_Verification_Summary.csv"
)

source = source.replace(
    "STEP 30D",
    "STEP 30G"
)

source = source.replace(
    "Expected checkpoints: 24",
    "Expected checkpoints: 10"
)

source = source.replace(
    "/24 |",
    "/10 |"
)

source = source.replace(
    "ALL 24 CHECKPOINTS VERIFIED",
    "ALL 10 EXTENDED CHECKPOINTS VERIFIED"
)

start = source.index("expected = {")

end = source.index(
    'print("Training configuration verification: PASS")',
    start
)

replacement = '''
audit = pd.read_csv(
    OUT / "Step30F1_Convergence_Audit.csv"
)

if len(runs) != 10 or len(audit) != 10:
    raise ValueError("Expected ten extended runs.")

if runs["Run_ID"].duplicated().any():
    raise ValueError("Duplicate extended run identifiers.")

if set(runs["Run_ID"]) != set(audit["Run_ID"]):
    raise ValueError("Extended run identification mismatch.")

if not runs["First300_verified"].astype(
    str
).str.lower().eq("true").all():
    raise ValueError("Original learning curves unverified.")

if not (runs["Maximum_epochs"] == 600).all():
    raise ValueError("Extended epoch budget mismatch.")

if (runs["Epochs_run"] >= 600).any():
    raise ValueError("At least one run reached 600 epochs.")

'''

source = source[:start] + replacement + source[end:]

source = source.replace(
    'print("STEP 30G COMPLETED")',
    'print("STEP 30G GPU VERIFICATION COMPLETED")'
)

source += '''

# ==========================================================
# FINAL CONSOLIDATION
# ==========================================================

from scipy.stats import t

FINAL = (
    REV / "07_Hyperparameter_Sensitivity" /
    "Step30G_Final_Sensitivity"
)

FINAL.mkdir(parents=True, exist_ok=True)

ORIGINAL = (
    REV / "07_Hyperparameter_Sensitivity" /
    "Step30E_Consolidated_Results" /
    "Step30E_All_30_Runs.csv"
)

original = pd.read_csv(ORIGINAL)

extended = pd.read_csv(
    OUT / "Step30F2_Individual_Runs.csv"
)

if len(original) != 30:
    raise ValueError("Original 30-run dataset incomplete.")

if not results["Verified"].all():
    raise ValueError("Checkpoint verification incomplete.")

original["Run_ID"] = original.apply(
    lambda r:
        f"H{int(r['Hidden_size'])}_{r['Auxiliary']}_Seed{int(r['Seed'])}",
    axis=1
)

if original["Run_ID"].duplicated().any():
    raise ValueError("Duplicate original run IDs.")

affected = original[
    original["Epochs_run"] >= 300
].copy()

unaffected = original[
    original["Epochs_run"] < 300
].copy()

if len(affected) != 10 or len(unaffected) != 20:
    raise ValueError("Affected run count mismatch.")

if set(affected["Run_ID"]) != set(extended["Run_ID"]):
    raise ValueError("Replacement configuration mismatch.")

old_check = affected.set_index("Run_ID").sort_index()

new_check = extended.set_index("Run_ID").sort_index()

if not np.allclose(
    old_check["Mean_RMSE"],
    new_check["Original_RMSE"],
    atol=1e-7,
    rtol=0
):
    raise ValueError("Original RMSE values mismatch.")

for column in [
    "Seed",
    "Hidden_size",
    "Aux_weight",
    "Total_parameters"
]:
    if not np.allclose(
        old_check[column],
        new_check[column]
    ):
        raise ValueError(
            f"Matched configuration mismatch: {column}"
        )

unaffected["Budget_status"] = "Original_early_stop"
extended["Budget_status"] = "Extended_early_stop"

extended["Source_step"] = "Step30F2"

columns = [
    "Run_ID",
    "Hidden_size",
    "Auxiliary",
    "Aux_weight",
    "Seed",
    "Best_epoch",
    "Epochs_run",
    "Mean_MAE",
    "Mean_RMSE",
    "Mean_R2",
    "Training_RMSE",
    "Total_parameters",
    "Budget_status",
    "Source_step"
]

final = pd.concat(
    [
        unaffected[columns],
        extended[columns]
    ],
    ignore_index=True
)

final = final.sort_values(
    ["Hidden_size", "Aux_weight", "Seed"]
).reset_index(drop=True)

final["Generalisation_gap"] = (
    final["Mean_RMSE"] -
    final["Training_RMSE"]
)

expected = {
    (h, w, s)
    for h in [16, 32, 64, 128, 256]
    for w in [0.0, 0.25]
    for s in [42, 123, 2026]
}

observed = set(
    zip(
        final["Hidden_size"],
        final["Aux_weight"],
        final["Seed"]
    )
)

if len(final) != 30 or observed != expected:
    raise ValueError("Final experimental design incomplete.")

if final["Run_ID"].duplicated().any():
    raise ValueError("Duplicate final runs.")

if not np.isfinite(
    final[
        [
            "Mean_MAE",
            "Mean_RMSE",
            "Mean_R2",
            "Training_RMSE",
            "Generalisation_gap"
        ]
    ].to_numpy()
).all():
    raise ValueError("Non-finite final metrics.")

final.to_csv(
    FINAL / "Step30G_Final_30_Runs.csv",
    index=False
)

print("\\n" + "=" * 100)
print("FINAL EXPERIMENTAL INTEGRITY")
print("=" * 100)

print("Original runs:", len(original))
print("Unaffected retained:", len(unaffected))
print("Extended verified replacements:", len(extended))
print("Final matched runs:", len(final))
print("Experimental design: PASS")

# ----------------------------------------------------------
# Final architecture performance
# ----------------------------------------------------------

summary = final.groupby(
    ["Hidden_size", "Auxiliary", "Aux_weight"],
    as_index=False
).agg(
    Runs=("Seed", "size"),
    Parameters=("Total_parameters", "first"),
    Mean_MAE=("Mean_MAE", "mean"),
    SD_MAE=("Mean_MAE", "std"),
    Mean_RMSE=("Mean_RMSE", "mean"),
    SD_RMSE=("Mean_RMSE", "std"),
    Mean_R2=("Mean_R2", "mean"),
    SD_R2=("Mean_R2", "std"),
    Mean_training_RMSE=("Training_RMSE", "mean"),
    Mean_gap=("Generalisation_gap", "mean"),
    SD_gap=("Generalisation_gap", "std"),
    Mean_best_epoch=("Best_epoch", "mean"),
    Mean_epochs_run=("Epochs_run", "mean"),
    Maximum_epochs_run=("Epochs_run", "max")
)

if not (summary["Runs"] == 3).all():
    raise ValueError("Incomplete matched seed groups.")

summary["RMSE_rank"] = (
    summary["Mean_RMSE"]
    .rank(method="min")
    .astype(int)
)

margin = (
    t.ppf(0.975, 2) *
    summary["SD_RMSE"] /
    np.sqrt(3)
)

summary["Seed_CI95_lower"] = (
    summary["Mean_RMSE"] - margin
)

summary["Seed_CI95_upper"] = (
    summary["Mean_RMSE"] + margin
)

summary = summary.sort_values("RMSE_rank")

summary.to_csv(
    FINAL / "Step30G_Final_Architecture_Summary.csv",
    index=False
)

print("\\n" + "=" * 100)
print("FINAL HIDDEN-SIZE VALIDATION RANKING")
print("=" * 100)

print(
    summary[
        [
            "RMSE_rank",
            "Hidden_size",
            "Auxiliary",
            "Parameters",
            "Mean_MAE",
            "Mean_RMSE",
            "SD_RMSE",
            "Mean_R2"
        ]
    ].round(7).to_string(index=False)
)

# ----------------------------------------------------------
# Original versus extended budget
# ----------------------------------------------------------

original_summary = original.groupby(
    ["Hidden_size", "Auxiliary"],
    as_index=False
).agg(
    Original_RMSE=("Mean_RMSE", "mean"),
    Original_MAE=("Mean_MAE", "mean"),
    Original_R2=("Mean_R2", "mean")
)

budget = original_summary.merge(
    summary[
        [
            "Hidden_size",
            "Auxiliary",
            "Mean_RMSE",
            "Mean_MAE",
            "Mean_R2"
        ]
    ],
    on=["Hidden_size", "Auxiliary"],
    validate="one_to_one"
)

budget["RMSE_gain_pct"] = (
    100 *
    (budget["Original_RMSE"] - budget["Mean_RMSE"]) /
    budget["Original_RMSE"]
)

budget.to_csv(
    FINAL / "Step30G_Training_Budget_Comparison.csv",
    index=False
)

print("\\n" + "=" * 100)
print("ORIGINAL VERSUS EXTENDED TRAINING BUDGET")
print("=" * 100)

print(
    budget[
        [
            "Hidden_size",
            "Auxiliary",
            "Original_RMSE",
            "Mean_RMSE",
            "RMSE_gain_pct"
        ]
    ].round(7).to_string(index=False)
)

# ----------------------------------------------------------
# Auxiliary supervision comparison
# ----------------------------------------------------------

paired = final.pivot(
    index=["Hidden_size", "Seed"],
    columns="Auxiliary",
    values="Mean_RMSE"
).reset_index()

paired["RMSE_gain"] = (
    paired["NoAux"] - paired["Aux"]
)

paired["RMSE_gain_pct"] = (
    100 * paired["RMSE_gain"] /
    paired["NoAux"]
)

paired["Improved"] = paired["RMSE_gain"] > 0

paired.to_csv(
    FINAL / "Step30G_Paired_Seed_Results.csv",
    index=False
)

aux_summary = paired.groupby(
    "Hidden_size",
    as_index=False
).agg(
    NoAux_RMSE=("NoAux", "mean"),
    Aux_RMSE=("Aux", "mean"),
    Mean_gain=("RMSE_gain", "mean"),
    SD_gain=("RMSE_gain", "std"),
    Seeds_improved=("Improved", "sum")
)

aux_summary["Gain_pct"] = (
    100 *
    aux_summary["Mean_gain"] /
    aux_summary["NoAux_RMSE"]
)

margin = (
    t.ppf(0.975, 2) *
    aux_summary["SD_gain"] /
    np.sqrt(3)
)

aux_summary["Seed_CI95_lower"] = (
    aux_summary["Mean_gain"] - margin
)

aux_summary["Seed_CI95_upper"] = (
    aux_summary["Mean_gain"] + margin
)

aux_summary.to_csv(
    FINAL / "Step30G_Final_Auxiliary_Effect.csv",
    index=False
)

print("\\n" + "=" * 100)
print("FINAL AUXILIARY SUPERVISION COMPARISON")
print("=" * 100)

print(aux_summary.round(7).to_string(index=False))

# ----------------------------------------------------------
# Generalisation gap
# ----------------------------------------------------------

gap = summary[
    [
        "Hidden_size",
        "Auxiliary",
        "Parameters",
        "Mean_training_RMSE",
        "Mean_RMSE",
        "Mean_gap",
        "SD_gap",
        "Mean_best_epoch",
        "Mean_epochs_run",
        "Maximum_epochs_run"
    ]
].sort_values(
    ["Hidden_size", "Auxiliary"]
)

gap.to_csv(
    FINAL / "Step30G_Final_Generalisation_Gap.csv",
    index=False
)

print("\\n" + "=" * 100)
print("FINAL GENERALISATION GAP")
print("=" * 100)

print(gap.round(6).to_string(index=False))

# ----------------------------------------------------------
# H128 versus H256
# ----------------------------------------------------------

efficiency_records = []

for condition in ["Aux", "NoAux"]:

    subset = final[
        final["Auxiliary"] == condition
    ]

    a = subset[
        subset["Hidden_size"] == 128
    ].set_index("Seed")

    b = subset[
        subset["Hidden_size"] == 256
    ].set_index("Seed")

    differences = (
        a["Mean_RMSE"] - b["Mean_RMSE"]
    )

    mean_difference = differences.mean()

    margin = (
        t.ppf(0.975, 2) *
        differences.std(ddof=1) /
        np.sqrt(3)
    )

    efficiency_records.append({
        "Auxiliary": condition,
        "H128_RMSE": a["Mean_RMSE"].mean(),
        "H256_RMSE": b["Mean_RMSE"].mean(),
        "H256_RMSE_gain": mean_difference,
        "H256_gain_pct":
            100 * mean_difference /
            a["Mean_RMSE"].mean(),
        "H128_parameter_saving_pct":
            100 * (
                1 -
                a["Total_parameters"].iloc[0] /
                b["Total_parameters"].iloc[0]
            ),
        "H256_seeds_improved":
            int((differences > 0).sum()),
        "Seed_CI95_lower":
            mean_difference - margin,
        "Seed_CI95_upper":
            mean_difference + margin
    })

efficiency = pd.DataFrame(efficiency_records)

efficiency.to_csv(
    FINAL / "Step30G_Final_Parameter_Efficiency.csv",
    index=False
)

print("\\n" + "=" * 100)
print("FINAL H128 VERSUS H256 COMPARISON")
print("=" * 100)

print(efficiency.round(7).to_string(index=False))

# ----------------------------------------------------------
# Publication table
# ----------------------------------------------------------

publication = summary.sort_values(
    ["Hidden_size", "Auxiliary"]
).copy()

for metric in ["MAE", "RMSE", "R2"]:

    publication[metric] = publication.apply(
        lambda r:
            f"{r['Mean_' + metric]:.4f} ± "
            f"{r['SD_' + metric]:.4f}",
        axis=1
    )

publication = publication[
    [
        "Hidden_size",
        "Auxiliary",
        "Parameters",
        "MAE",
        "RMSE",
        "R2",
        "Mean_gap",
        "Mean_best_epoch"
    ]
]

publication.to_csv(
    FINAL / "Step30G_Final_Publication_Table.csv",
    index=False,
    encoding="utf-8-sig"
)

best = summary.iloc[0]

print("\\n" + "=" * 100)
print("FINAL STEP 30G SUMMARY")
print("=" * 100)

print("Extended GPU checkpoints verified:", len(results))
print("Final experimental runs:", len(final))
print("Final configurations:", len(summary))
print("Matched seed comparisons:", len(paired))

print("Best hidden dimension:", best["Hidden_size"])
print("Best auxiliary setting:", best["Auxiliary"])
print("Best mean RMSE:", best["Mean_RMSE"])
print("Best RMSE SD:", best["SD_RMSE"])
print("Best mean MAE:", best["Mean_MAE"])
print("Best mean R2:", best["Mean_R2"])

print(
    "Auxiliary supervision improvements:",
    int(paired["Improved"].sum()),
    "/",
    len(paired)
)

print(
    "Maximum training epochs used:",
    int(final["Epochs_run"].max())
)

print(
    "Runs reaching extended budget:",
    int((final["Epochs_run"] >= 600).sum())
)

print("Original results preserved: YES")
print("Models retrained: 0")
print("Test observations evaluated: 0")

print("\\nSeed intervals measure training variability only.")

print("\\nFINAL SAVED FILES")

for file in sorted(FINAL.glob("*.csv")):
    print(" -", file.name)

print("\\nResults saved:", FINAL)
print("=" * 100)
print("STEP 30G COMPLETED")
print("=" * 100)
'''

compile(source, str(DESTINATION), "exec")

DESTINATION.write_text(
    source,
    encoding="utf-8"
)

print("=" * 80)
print("STEP 30G VERIFICATION SCRIPT GENERATED")
print("=" * 80)
print("Original GPU verification procedure preserved.")
print("Extended checkpoints: 10")
print("Final experimental runs: 30")
print("Retraining disabled.")
print("Test evaluation disabled.")
print("Script:", DESTINATION)
