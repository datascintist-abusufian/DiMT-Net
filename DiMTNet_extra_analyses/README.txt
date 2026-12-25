Additional checks for the DiMT-Net manuscript (Tables 11-13 and 21-35, Figure 10).

Run from the code folder, in this order:
1. python extract_vdem.py vdem.RData
   Download vdem.RData (V-Dem v16) from github.com/vdeminstitute/vdemdata
2. python analysis1_rater_and_uncertainty.py
3. python analysis3_separate_inputs.py
   Writes a3.pkl, which steps 4, 5 and 7 need
4. python analysis2_equivalence_planted_signal.py
5. python analysis2_planted_signal_high.py
6. python analysis4_regime_elections_association.py
7. python analysis4_regime_elections_forecasts.py
8. python analysis5_longer_horizons.py 2
9. python analysis5_longer_horizons.py 3
10. python analysis5_summary.py
11. python analysis6_unseen_year.py
12. Voter surveys: see second-data/README.txt, then
    python analysis7_voter_surveys.py
13. python analysis8_decision_and_dependence.py (needs a3.pkl from step 3)
14. python extract_vintages.py
    Put vdem.RData from the V12, V13, V14 and V15 tags of vdemdata in code/vintages as V12.RData to V15.RData
15. python analysis9_boosting_and_real_time.py
16. python analysis10_model_settings.py
    Saves progress in a10_saved.pkl, so it can be stopped and restarted
17. python analysis11_outcomes_arx_signals.py (needs a3.pkl from step 3)
18. Weighted US surveys: see Third-data/README.txt

Needs numpy, pandas, scipy, scikit-learn, torch and pyreadr.
The scripts read the forecasting arrays in ../journal_revision.
results/my_rerun holds the authors' run reported in the paper.
The other files in results are from an earlier run used as a check.
Small differences can occur between software versions.
Analysis 1 and step 6 cover 2000-2023, the period of the archived control series.
The 1% equivalence margin was chosen after the main results were known.
