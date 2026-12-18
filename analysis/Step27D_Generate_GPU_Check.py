from pathlib import Path

REV = Path(r"E:\Haque-Dissertation\DiMT-Net_Journal_Revision")

source = (
    REV / "13_Source_Code" /
    "Step27C_Checkpoint_Verification.py"
)

destination = (
    REV / "13_Source_Code" /
    "Step27D_GPU_Checkpoint_Verification.py"
)

text = source.read_text(encoding="utf-8-sig")

def replace_once(text, old, new):

    if text.count(old) != 1:
        raise ValueError(
            f"Expected code pattern missing: {old}"
        )

    return text.replace(old, new, 1)

text = replace_once(
    text,
    'os.environ["CUDA_VISIBLE_DEVICES"] = "-1"',
    'os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"'
)

text = replace_once(
    text,
    'print("Device: CPU")',
    '''if not torch.cuda.is_available():
    raise RuntimeError("CUDA is unavailable.")

DEVICE = torch.device("cuda")

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.use_deterministic_algorithms(True)

print("Device:", DEVICE)
print("GPU:", torch.cuda.get_device_name(0))
print("CUDA version:", torch.version.cuda)'''
)

text = replace_once(
    text,
    '        model.eval()',
    '''        model = model.to(DEVICE)
        model.eval()'''
)

text = replace_once(
    text,
    'torch.from_numpy(inputs)',
    'torch.from_numpy(inputs).to(DEVICE)'
)

text = replace_once(
    text,
    'delta.numpy()',
    'delta.cpu().numpy()'
)

text = text.replace(
    'STEP 27C:',
    'STEP 27D:'
)

text = text.replace(
    'STEP 27C COMPLETED',
    'STEP 27D COMPLETED'
)

text = text.replace(
    'INDEPENDENT CPU CHECKPOINT VERIFICATION',
    'ORIGINAL GPU CHECKPOINT VERIFICATION'
)

text = text.replace(
    'REPRODUCED ON CPU',
    'REPRODUCED ON GPU'
)

text = text.replace(
    'CPU_prediction',
    'GPU_prediction'
)

text = text.replace(
    'CPU_RMSE',
    'GPU_RMSE'
)

text = text.replace(
    'Step27C_Checkpoint_Verification.csv',
    'Step27D_GPU_Checkpoint_Verification.csv'
)

text = text.replace(
    'Step27C_Verification_Summary.csv',
    'Step27D_GPU_Verification_Summary.csv'
)

compile(text, str(destination), "exec")

destination.write_text(
    text,
    encoding="utf-8"
)

print("=" * 75)
print("GPU verification script generated successfully.")
print("Original CPU verification script preserved.")
print("Original numerical tolerances preserved.")
print("No retraining required.")
print("Test evaluation disabled.")
print("=" * 75)
