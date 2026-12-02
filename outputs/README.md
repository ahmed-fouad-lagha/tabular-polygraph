# Output layout

## Error-detection experiments

`scripts/05_heldout_error_baselines.py` runs HIF and every baseline
(`scripts/_baselines`) on the same split, all calibrated to the same
false-rejection rate on held-out real rows, and writes three files per
dataset:

- detection_<dataset>_raw.csv: per seed, cohort (real / synthetic),
  corruption, level and method: precision, recall, F1, ROC-AUC, PR-AUC, flag
  rates, and attribution accuracy against a random column.
- detection_<dataset>_summary.csv: means and standard errors over seeds.
- detection_<dataset>_genuine_frr.csv: each method's measured false-rejection
  rate on untouched genuine rows, and the HIF layer behind each such flag.

    python scripts/05_heldout_error_baselines.py --dataset census_acs --output-dir outputs/detection

The heldout_census_acs/ and heldout_online_purchases/ directories hold the
v1.0.0 results of the earlier protocol (oracle contamination thresholds) and
are replaced when the experiments are rerun.
