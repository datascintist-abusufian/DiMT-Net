# DiMT-Net

**Digital Platform Activity, Disinformation and Political Polarisation Across Countries**  
*What does digital activity tell us beyond political history?*

This repository accompanies a cross-national study of political polarisation, societal polarisation and political-party hate speech. The December 2026 revision distinguishes associations within countries from forecasts of the following year.

[Results workbook](results/Final_Publication_Tables.xlsx) · [Analysis guide](analysis/README.md) · [Figures](results/Step35B_Figure_Contact_Sheet.png) · [Original software DOI](https://doi.org/10.5281/zenodo.23608200)

## Findings

The 2000–2024 panel contains 4,457 country-years in 179 countries. The common regression sample covers 3,955 country-years in 170 countries. Estimates include country and year effects, country-specific trends and eight controls, with standard errors clustered by country and year.

| Outcome | Activity coefficient (95% CI) | With all three disinformation sources | Reduction |
| --- | ---: | ---: | ---: |
| Political polarisation | 0.296 (0.118 to 0.474) | 0.188 | 36.5% |
| Societal polarisation | 0.407 (0.220 to 0.595) | 0.286 | 29.8% |
| Political-party hate speech | 0.281 (0.119 to 0.443) | 0.158 | 43.6% |

The activity index averages standardised domestic online media consumption, social media campaigning and public mobilisation. Coefficient reductions describe shared variation. They do not identify causal mediation. After adjustment for the prior outcome, all six forward estimates at one- and two-year lags have intervals spanning zero.

![Forward associations with and without the lagged outcome](results/Figure01_Temporal_Associations.png)

[Control sensitivity](results/Table1_Control_Sensitivity.csv) · [Nine joint models](results/Table2_Joint_Models.csv) · [All sources together](results/Table3_Simultaneous.csv) · [Dynamic models](results/Table4_Dynamic_Panel.csv)

## Forecasting

Five annual observations precede each target year. Expanding-window validation covers 2010–2021 in four three-year blocks. Final models use 3,025 development sequences through 2021 and 536 evaluation sequences across 2022–2024. Each successive one-year forecast can use the preceding year's observed outcome. The evaluation years had already been examined during earlier analyses, so the comparison is retrospective.

| Selected model | Mean RMSE | Mean MAE | Mean R² |
| --- | ---: | ---: | ---: |
| History-only residual GRU (M1) | **0.37377** | 0.22207 | 0.92474 |
| AR(1) | 0.37540 | 0.21944 | 0.92407 |
| Full residual GRU with auxiliary supervision (M4) | 0.37765 | 0.22650 | 0.92332 |
| Persistence | 0.37822 | **0.20906** | 0.92293 |

History-only residual ridge had the lowest mean validation RMSE across the four blocks. M1 had the lowest evaluation RMSE among 21 matched models. Persistence had the lowest MAE in both periods. The M1 RMSE improvement over persistence was 0.00445 (simultaneous 95% interval 0.00095 to 0.00794). Differences versus AR(1) and AR(3) remained uncertain. The paired country bootstrap used 5,000 resamples and simultaneous RMSE intervals across 210 model pairs.

F1 contains the three outcome histories. F2 adds connectivity and socioeconomic and political controls. F3 adds activity and disinformation indicators. M1–M3 predict changes using F1–F3 respectively. M4 and M5 add auxiliary disinformation prediction to M3 and M2. We found no consistent incremental forecast gain from digital indicators or the auxiliary task.

![RMSE reduction relative to persistence across evaluation periods](results/Figure04_Rolling_Origin_Performance.png)

[All 21 models](results/Table5_Forecasting.csv) · [Bootstrap comparisons](results/Table6_Bootstrap.csv) · [Rolling validation](results/TableS2_Rolling_Origin.csv) · [Hidden-size sensitivity](results/TableS1_Hidden_Size.csv)

### Original DiMT-Net

The [original architecture diagram](docs/dimtnet_pipeline.svg) describes the earlier network without political outcome histories. Its evaluation RMSE was 0.61106, MAE 0.44499 and mean R² 0.79934. It is distinct from the residual GRUs above. The diagram's 4,636 observations include 2025 in the source extract. The analytical period ends in 2024.

## Check the published files

Run from the repository root with Python 3.9 or later. No GPU or third-party packages are required for this check.

```sh
python results/verify.py
```

The utility checks SHA-256 digests for 61 scripts, nine source tables and 15 figure exports. It also checks the evaluation winners and nine coefficient reductions and calculates validation averages. Use a checkout that preserves original line endings.

The [analysis guide](analysis/README.md) describes dependencies and the original directory layout. This snapshot supports result verification. A complete training run also requires the original panel, notebooks and intermediate arrays. The full workflow has not been independently replicated in a clean environment.

## Data and citation

- [V-Dem version 16](https://doi.org/10.23696/vdemds26), including [Digital Society Project indicators](https://doi.org/10.1080/19331681.2024.2350495)
- [World Bank World Development Indicators](https://databank.worldbank.org/source/world-development-indicators)

Obtain source data from the providers under their terms. The [MIT licence](LICENSE) covers repository code.

Sufian, M. A. (2026). *DiMT-Net: Digital Platforms, Disinformation and Political Polarization - code and data*. Zenodo.

The [v1.0.0 software release](https://doi.org/10.5281/zenodo.23608200) dates from 24 October 2026. The [concept DOI](https://doi.org/10.5281/zenodo.23608199) identifies the software project. For the December analyses, cite the specific Git commit used alongside the software citation in [CITATION.cff](CITATION.cff). The October archive predates these results.
