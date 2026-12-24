Set R in code/common.py to your DiMT-Net repository folder, then run from code/ in this order:
1. python extract_vdem.py <path to vdem.RData>   (V-Dem v16, github.com/vdeminstitute/vdemdata)
2. python analysis1_rater_and_uncertainty.py
3. python analysis3_separate_inputs.py           (writes a3.pkl, needed next)
4. python analysis2_equivalence_planted_signal.py
5. python analysis2_planted_signal_high.py
Needs numpy pandas scipy scikit-learn torch pyreadr. Analysis 1 covers 2000-2023: the repository has no 2024 World Bank controls.
Equivalence margins (1%, 0.5% of persistence RMSE) were chosen after the original results were known.
