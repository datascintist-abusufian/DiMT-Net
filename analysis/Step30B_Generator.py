from pathlib import Path

REV = Path(
    r"E:\Haque-Dissertation\DiMT-Net_Journal_Revision"
)

SOURCE = REV / "13_Source_Code"

original = SOURCE / "Step29B_GPU_Verification.py"

destination = SOURCE / "Step30B_GPU_Verification.py"

text = original.read_text(encoding="utf-8-sig")

def replace_once(text, old, new):

    if text.count(old) != 1:
        raise ValueError(
            f"Expected pattern missing: {old}"
        )

    return text.replace(old, new, 1)

text = replace_once(
    text,
    '''OUT = (
    REV / "07_Hyperparameter_Sensitivity" /
    "Step29_Original_Reproduction"
)''',
    '''OUT = (
    REV / "08_Ablation_Analysis" /
    "Step30A_Original_NoAux"
)'''
)

text = replace_once(
    text,
    '''MODELS = (
    REV / "12_Trained_Models" /
    "Step29_Original_Reproduction"
)''',
    '''MODELS = (
    REV / "12_Trained_Models" /
    "Step30A_Original_NoAux"
)'''
)

text = replace_once(
    text,
    "Step29_Original_Reproduction.py",
    "Step30A_Matched_NoAux.py"
)

text = replace_once(
    text,
    "Step29_Reproduction_Results.csv",
    "Step30A_Matched_Runs.csv"
)

text = replace_once(
    text,
    "Step29_Validation_Predictions.csv",
    "Step30A_Validation_Predictions.csv"
)

text = replace_once(
    text,
    "Original_H128_Seed{seed}.pt",
    "NoAux_H128_Seed{seed}.pt"
)

text = replace_once(
    text,
    '''    if checkpoint["use_attention"]:
        raise ValueError("Unexpected attention configuration.")''',
    '''    if checkpoint["use_attention"]:
        raise ValueError("Unexpected attention configuration.")

    if float(checkpoint["aux_weight"]) != 0.0:
        raise ValueError("Auxiliary loss must be disabled.")'''
)

text = text.replace(
    'ref["Mean_RMSE"]',
    'ref["NoAux_RMSE"]'
)

text = text.replace(
    'ref["Mean_MAE"]',
    'ref["NoAux_MAE"]'
)

text = text.replace(
    'ref["Mean_R2"]',
    'ref["NoAux_R2"]'
)

text = text.replace(
    "Step29B_GPU_Checkpoint_Verification.csv",
    "Step30B_NoAux_GPU_Verification.csv"
)

text = text.replace(
    "STEP 29B:",
    "STEP 30B:"
)

text = text.replace(
    "STEP 29B COMPLETED",
    "STEP 30B COMPLETED"
)

text = text.replace(
    "ORIGINAL CHECKPOINT GPU VERIFICATION",
    "MATCHED NO-AUXILIARY GPU VERIFICATION"
)

text = text.replace(
    "ALL ORIGINAL CHECKPOINTS VERIFIED",
    "ALL NO-AUXILIARY CHECKPOINTS VERIFIED"
)

compile(text, str(destination), "exec")

destination.write_text(
    text,
    encoding="utf-8"
)

print("=" * 75)
print("STEP 30B VERIFICATION SCRIPT GENERATED")
print("=" * 75)
print("Original verification procedure preserved.")
print("Auxiliary weight verification enabled.")
print("Original numerical tolerances preserved.")
print("Retraining disabled.")
print("Test evaluation disabled.")
print("Script:", destination)
