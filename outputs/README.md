# Experiment outputs

Every script in `scripts/` writes its results here (`--output-dir`, default
`outputs`).  The results produced by release v1.0.0 are kept at git tag
`v1.0.0` (Zenodo DOI 10.5281/zenodo.24664527); git history records how each
file changed since.  Run logs go to `logs/`, which is
not tracked.

| Script | Files |
|---|---|
| 01 dependency-gap figure | `dependency_gap.pdf`, `dependency_gap.png` |
| 02 HIF calibration under corruption | `hif_calibration_<strategy>_<dataset>.csv`, `_summary.csv`, `_monotonicity.csv` |
| 03 cross-architecture benchmark | `full_benchmark.csv`, `full_benchmark_errors.csv` (failed cells, retried on rerun), `full_benchmark_summary.csv` |
| 05 error detection, all methods at one false-rejection rate | `detection_<dataset>_raw.csv`, `_summary.csv`, `_genuine_frr.csv`, `_genuine_frr_summary.csv` |
| 06 component and aggregator ablation | `ablation_detection_<dataset>_*.csv`, `ablation_utility_<dataset>_<generator>_*.csv` |
| 07 hyperparameter sensitivity | `hyperparameter_sensitivity_<dataset>_raw.csv`, `hyperparameter_sensitivity_<dataset>.csv` (census_acs, adult) |
| 08 scalability | `scalability_benchmark.csv` |
| 09 identity-violating rows per method | `identity_verification_raw.csv`, `_summary.csv` |
| 10 threshold vs. utility | `threshold_utility_sensitivity_raw.csv`, `_summary.csv` |
| 11 sample-complexity bounds | `sample_complexity_bounds.csv` |
| 14 real-data reference (Table 1) | `real_data_reference_raw.csv`, `real_data_reference.csv` |
| 15 multiple-comparison correction (Bonferroni and Holm) of Table 1 | `multiple_comparisons.csv` |
| 17 stock SDV audit | `stock_sdv_audit_raw.csv`, `stock_sdv_audit_summary.csv` |
| 18 representation drift | `representation_drift_raw.csv`, `_groups.csv`, `_summary.csv` |
| 19-22 leakage-free utility | `leakage_free/` |
| 23 rule calibration | `rule_calibration_raw.csv`, `_rules.csv`, `_summary.csv`, `_check.csv` |
| 24 generator convergence check | `generator_convergence.csv` |
| 25 aggregators across the number of attributes | `aggregator_dimensionality_<dataset>_raw.csv`, `_summary.csv`, `_frr.csv` |
| 26 per-row detail of HIF on identity-violating rows | `identity_violation_detail_raw.csv.gz`, `identity_violation_detail_summary.csv` |
| 27 fidelity vs. HIF pass rate (rank correlation) | `fidelity_integrity_correlation.csv` |
| 28 paired differences, HIF minus each learned baseline, on planted errors (detection and attribution) and on identity violations | `detection_paired_differences.csv`, `identity_paired_differences.csv` |
| 29 false-rejection rate of a single audit (calibration-conditional) | `calibration_conditional.csv` |

The archived `identity_violation_detail_*` files were produced on a CPU-only
machine: the CTGAN, TVAE and TabDDPM cohorts were regenerated there with the
same seeds and settings, so they differ slightly from the GPU cohorts behind
`identity_verification_*`; the copula cohorts are the same.

Every `_summary` table (and `hyperparameter_sensitivity_<dataset>.csv`,
`real_data_reference.csv`, `aggregator_dimensionality_*_frr.csv`) gives, per metric, the mean over seeds with its
standard error and 95% t-interval (`_mean`, `_sem`, `_ci_low`, `_ci_high`;
`seed_summary` in `scripts/_exp_utils.py`).  Paired differences (10, 15,
19-22) have their own 95% t-intervals. The multiple-comparisons artifact
additionally records the paired t statistic and degrees of freedom for each
estimable generator--dataset comparison.

`tables/` holds LaTeX tables of the results, one booktabs `tabular` per file,
computed from the per-seed files by `scripts/make_tables.py`; `figures/` holds
the figures of the results, drawn by `scripts/make_figures.py`. Both are the
last steps of `scripts/run_all.sh` and can be run alone.

Scripts that checkpoint (03, 19-22, 24, 25) resume from the files they find here, so
a file from another protocol must not be left in place.
