# Experiment outputs

Every script in `scripts/` writes its results here (`--output-dir`, default
`outputs`).  The results of the originally submitted manuscript are those of
release v1.0.0 (git tag `v1.0.0`, Zenodo DOI 10.5281/zenodo.24664527); git
history records how each file changed since.  Run logs go to `logs/`, which is
not tracked.

| Script | Files |
|---|---|
| 03 cross-architecture benchmark | `full_benchmark.csv`, `full_benchmark_errors.csv` (failed cells, retried on rerun), `full_benchmark_summary.csv` |
| 05 error detection, all methods at one false-rejection rate | `detection_<dataset>_raw.csv`, `_summary.csv`, `_genuine_frr.csv` |
| 06 component and aggregator ablation | `ablation_detection_<dataset>_*.csv`, `ablation_utility_<dataset>_<generator>_*.csv` |
| 09 identity-violating rows per method | `identity_verification_raw.csv`, `_summary.csv` |
| 18 representation drift | `representation_drift_raw.csv`, `_groups.csv`, `_summary.csv` |
| 19-22 leakage-free utility | `leakage_free/` |
| 23 rule calibration | `rule_calibration_raw.csv`, `_rules.csv`, `_summary.csv`, `_check.csv` |
| 24 generator convergence check | `generator_convergence.csv` |

Scripts that checkpoint (03, 19-22, 24) resume from the files they find here, so
a file from another protocol must not be left in place.
