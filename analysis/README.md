# Analysis scripts

This folder preserves the 61 Python files from the December 2026 analysis. For a quick check of the archived results, run `python results/verify.py` from the repository root. That command reads files only.

## Which scripts answer which question?

| Files | Purpose |
| --- | --- |
| Steps 09–13 | Reproduce earlier panel results and audit index direction and scaling. |
| Steps 14–16 | Compare reference periods, joint components, PCA and component exclusions. |
| Step 17 | Estimate the corrected A2 disinformation models. Use these instead of the earlier joint runs. |
| Steps 18–19 | Compare both temporal directions with and without prior outcomes. |
| Steps 20–24 | Audit forecasts, add persistence and autoregressive benchmarks, construct five-year histories. |
| Steps 25–27 | Compare matched feature sets, residual objectives and GRU widths. |
| Steps 28–30G | Reproduce original DiMT-Net and assess auxiliary supervision, model size and training duration. |
| Steps 31A–31E | Evaluate control selection, collinearity, residuals and influence. |
| Steps 32A–32D4 | Run expanding-window validation with internal stopping years. |
| Steps 33A–33C | Refit and verify 21 matched forecasting models. |
| Step 34 | Paired country bootstrap and simultaneous RMSE intervals. |
| Steps 35A–35C | Audit, plot and package results. |

## Restoring the research layout

These are the original Windows research scripts. Do not run every file alphabetically. Some are generators, recovery scripts or audits that depend on a previous run. Several create or overwrite intermediate files. Work in a separate copy.

1. Use [the source manifest](../results/Source_Code_Manifest.csv) to restore scripts beneath `DiMT-Net_Journal_Revision/13_Source_Code/`. The four `Step27_Train_H*.py` files belong in `Step27_Hidden_Size/` there. The public directory stores them alongside the other scripts.
2. Set the local project paths in the scripts before running them. Some expect the original Windows project root and sibling `analysis_outputs` folder. The [data manifest](../results/Verified_Data_Manifest.csv) maps nine archived CSVs to their original relative paths.
3. A full rerun requires additional inputs, including the underlying country panel, original notebooks, sequence arrays, split metadata and earlier model outputs. These files are outside this snapshot. Output checks alone cannot reproduce training.
4. For the recorded environment see [Software_Environment.json](../results/Software_Environment.json). Other recorded package versions include scikit-learn 1.9.0, SciPy 1.18.1, statsmodels 0.15.0, matplotlib 3.11.1 and openpyxl 3.1.5. The full machine-specific environment export is omitted. GPU and CPU predictions may differ slightly.

The source checksums refer to the original bytes. For checksum checks use a checkout without automatic line-ending conversion.
