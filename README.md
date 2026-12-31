# H7 demand forecasting — EECCIS expanded TSB revision
Galuh Sanjaya Putra and Cahyo Prianto | Universitas Logistik dan Bisnis Internasional

This source package is the reproducibility reference for the revised seven-day product–warehouse demand forecasting article. It preserves the original fixed-configuration XGBoost and Random Forest refit and adds an executed, chronologically selected TSB baseline. It is not an independently validated inventory management system.

## Results and version separation
| Model | H2 2015 WAPE (%) | 2016 WAPE (%) | MASE | RMSSE |
|---|---:|---:|---:|---:|
| XGBoost blend | 69.97* | 68.89 | 21.449 | 29.987 |
| Random Forest blend | 70.49* | 72.32 | 1.788 | 8.021 |
| TSB fixed (0.10, 0.10) | 74.50 | 72.86 | 2.141 | 14.336 |
| TSB tuned, original 25 settings (0.05, 0.05) | 72.07 | 70.27 | 2.097 | 12.535 |
| TSB expanded, 225 settings (0.010, 0.015) | 70.29 | **68.48** | 1.932 | 9.492 |

*Historical exploratory validation, not a fresh blend search. Coefficient order: size alpha, occurrence beta. Selection minimizes H2 2015 WAPE (RMSE and coefficient order tie-break); 2016 is retrospective. The original 2016 test cohort has 133,475 pair-weeks, and scaled errors use 132,486 positive-scale rows. XGBoost minus expanded TSB WAPE is +0.403 pp (95% four-week paired block interval [−0.624, +1.527]); RF minus expanded TSB is +3.834 pp [2.821, 5.127]. No XGBoost superiority against expanded TSB is established. The prior XGB/RF model predictions are unchanged; only the added TSB forecasts were computed for this revision. All seven MASE values exceed 1.

Historical snapshots 6add27c and 60e0bb8 use different notebook outputs. The existing [H7-repro-20261231 release](https://github.com/galuhsanjayaputra1/Demand_Forecast_H7/releases/tag/H7-repro-20261231), at 31715834104b1a7c35b3e70aa2133e2d8c64d45f, is the authoritative **original refit archive**, SHA-256 e0c61306c3a58a20990546d7d30ae78ab7635ebd2fc502e89d73e66f3f45185b. The tag's source tree did not include all reproduction files. This revised package contains the original refit scripts/evidence and new expansion as separate records; do not treat the historical notebook as the current benchmark. The public source tree and release archive should be checked against the new SHA256SUMS manifest.

## Reproduce and verify
Use Python 3.12 with `requirements_reproduction.txt`. Obtain the original [Kaggle dataset](https://www.kaggle.com/datasets/felixzhao/productdemandforecasting) independently. Dataset ZIP SHA-256: `2bf973d5318637ae0cfbe78b363932e6c996ac47dcbbd8eab14798ae82cb6812`. The exact bytes are required (archive name is arbitrary).

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements_reproduction.txt
python verify_package_checksums.py
python verify_extended_evidence.py
python expand_tsb_grid.py --dataset Dataset.zip --out rerun_expansion
python run_reproducible_experiment.py --dataset Dataset.zip
python supplementary_diagnostics.py --release-dir . --dataset Dataset.zip --out rerun_supplementary
python plot_expanded_tsb.py
```

The expansion script uses existing preprocessing and identical eligibility/targets; all 25 old H2 scores, 51 weekly targets and both old TSB weekly error sums are checked before trusting the new result. It selects only from validation, evaluates the selected setting on 2016 and compares new weekly errors to those of the original refit. Error sums have a tolerance of 0.2 units and 1e-7 relative to accommodate float32 subtraction. The prior refit script separately regenerates the original ML predictions (and original TSB grid) and deduplication, but does not rerun expanded tuning. The leaf script requires its retained predictions. No dataset, trained model or row-level test forecasts are distributed. The expanded TSB and recomputed weekly patterns were newly executed; the supplied leaf results were not retrained during this revision.

## Evidence map
- `CRISP_DM_H7_Research_Reproduction.ipynb`: original saved evidence plus a new executed summary of the expanded TSB comparison. Its original cells reflect the previous grid.
- `CRISP_DM_XGBoost_RandomForest_H7_FINAL_Audit_Reviewer.ipynb`: historical exploratory notebook; not the numerical reference for new tuning.
- `run_reproducible_experiment.py`, `forecast_pipeline_h7.py`, `audit_methods.py`, `verify_bootstrap_baselines.py`: frozen original refit and paired comparisons.
- `expand_tsb_grid.py`, `verify_extended_evidence.py`, `plot_expanded_tsb.py`: new reproducible extension and figures.
- `audit_results/tsb_expanded_validation.csv`: 225 validation settings; `tsb_expanded_test_metrics.csv`, `tsb_expanded_scaled_errors.csv`, `tsb_expanded_grouped_metrics.csv`, `bootstrap_expanded.csv`, `bootstrap_weekly_sums_expanded.csv`: updated evaluations.
- `audit_results/tsb_expanded_execution.log`, `tsb_expanded_run.json`, `verify_extended_evidence.log`: executed evidence and verification.
- `supplementary_diagnostics.py`, `audit_results/weekly_patterns.csv`, `weekly_pattern_counts.csv`, `raw_leaf_diagnostic.json`, `check_review.log`, `validation_2015_selected_members.csv`: supplied supplementary evidence (2015 member results are transcribed historical outputs). Weekly classification was independently recomputed to 2,777 matching rows. Leaf diagnostic: 36,711 zero-actual band observations share one 230-tree leaf vector; prior refit matched frozen forecasts at rtol 2e-6 and atol 0.003.
- `audit_results/fig5_expanded.png`, `fig6_expanded.png`, `tsb_validation_grid.png`: updated figures; all earlier plots are historical, except unaffected plots as identified in the article.
- `api_h7.py` and `app_h7.py`: legacy research prototype; model binary not included and not retested by this revision.
- `Referensi_EECCIS_H7_Zotero_Mendeley.ris`: citation metadata; verify in Word and relink Zotero/Mendeley locally.
- `SHA256SUMS` and `verify_package_checksums.py`: package-file integrity, including both notebooks and README.

The 2016 comparison remains retrospective; external validation, operational stock data, selector and artifact parity checks remain necessary.
