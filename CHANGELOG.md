# Changelog

## 2.0.0 — journal revision (unreleased)

### HIF method
- Hubs are ranked by normalised gain over the majority class instead of raw
  accuracy; columns gaining less than `LSEConfig.min_hub_gain` (0.01) are excluded.
- NIC predicts each numeric column from all other columns (categorical context
  plus the other numeric columns) and audits every numeric column, including hubs.
- Conformal calibration: part of the real data (`calibration_fraction`, 0.2) is
  held out; each layer score becomes a conformal p-value and the flag threshold
  rejects `target_frr` (0.05) of held-out real rows.
- Rules carry a confidence-aware penalty `-log(1 - c)` using held-out confidence;
  the hard veto remains available (`RulesConfig.penalty="veto"`).
- Aggregators: geometric (default), arithmetic, harmonic, product, min, vote.
- Each flagged row is attributed to a layer and a column.
- `HIFConfig.legacy()` / `hif_score(..., legacy=True)` / `--hif-legacy`
  reproduce the v1 behaviour.

### API
- `hif_score` returns `row_flags`, `row_validity`, `row_attribution`,
  `row_attribution_layer`, `layer_pvalues`, per-rule held-out statistics and the
  calibrated threshold. In v2, `hif_score` is the fraction of passing rows.
- `hif_score` accepts a full `config=` and builds configurations with
  `build_hif_config`; unknown options raise `TypeError`.
- HIF configuration modes are typed (`Literal`) and validated.
- `HIFMetric` / `fidelity_report` pass the complete `HIFConfig` (previously
  only selected fields were forwarded); new `hif_legacy`, `hif_target_frr`,
  `hif_config` arguments and `--hif-legacy` / `--hif-target-frr` CLI options.
- New `TabDDPMGenerator` (synthcity), run in a separate environment.

### Experiments
- CTGAN/TVAE train for 300 epochs (v1 experiments used 50).
- Generated cohorts and training-loss traces are cached on disk.
- Scripts use the auditor's `row_flags` instead of a fixed 0.5 cut-off.

## 1.0.0 — submitted version

Archived at https://doi.org/10.5281/zenodo.24664527.
