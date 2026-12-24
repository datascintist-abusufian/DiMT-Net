Additional checks for the DiMT-Net manuscript (Tables 10 and 17-19).

Run from the code folder, in this order:
1. python extract_vdem.py vdem.RData
   Download vdem.RData (V-Dem v16) from github.com/vdeminstitute/vdemdata
2. python analysis1_rater_and_uncertainty.py
3. python analysis3_separate_inputs.py
   Writes a3.pkl, which the next two scripts need
4. python analysis2_equivalence_planted_signal.py
5. python analysis2_planted_signal_high.py

Needs numpy, pandas, scipy, scikit-learn, torch and pyreadr.
The scripts read the forecasting arrays in ../journal_revision.
results/my_rerun holds the authors' run reported in the paper.
The other files in results are from an earlier run used as a check.
Small differences can occur between software versions.
Analysis 1 covers 2000-2023, the period of the archived control series.
The 1% equivalence margin was chosen after the main results were known.
