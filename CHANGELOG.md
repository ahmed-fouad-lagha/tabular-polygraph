# Changelog

## 2.0.14 (2026-12-10)

### Analyses
- `scripts/26_identity_violation_detail.py`: the attribution a column drawn
  at random would reach (`attribution_chance`, `pairing_attribution_chance`)
  and the size of the violations (`error_below_1pct`, `error_below_5pct`,
  `error_median`); existing columns unchanged.
- `scripts/28_detection_paired_differences.py`: paired differences in
  attribution on planted errors (`attribution_accuracy`, `attributed_share`)
  and, in `identity_paired_differences.csv`, in recall and ROC-AUC on
  identity-violating synthetic records; existing rows unchanged.
- `scripts/make_tables.py`: association similarity in `architecture`; the
  chance level in `identity_size`; new table `identity_paired`; in the
  identity tables, the flag rate on satisfying rows and the ROC-AUC use only
  seeds with at least ten identity-satisfying rows.

## 2.0.13 (2026-12-10)

### Analyses
- `scripts/28_detection_paired_differences.py`: HIF minus each learned
  baseline (FRaC, ALSO, Gaussian mixture) in ROC-AUC and recall, paired by
  seed, with 95% t-intervals.
- `scripts/29_calibration_conditional.py`: the false-rejection rate of a
  single audit given its calibration sample (Beta(k, n+1-k)), the range it
  implies for the measured rate (beta-binomial), and the measured rates per
  seed.
- `scripts/15_multiple_comparisons.py`: Holm-adjusted p-values (`p_holm`,
  `sig_holm`) next to the Bonferroni decisions; existing columns unchanged.
- `scripts/make_tables.py`: tables `detection_paired` and
  `calibration_conditional`; a Holm column in `multiple_comparisons`.

## 2.0.12 (2026-12-10)

### Analyses
- `scripts/26_identity_violation_detail.py`: per-row detail of HIF on the
  identity-violating synthetic rows of script 09 (recall by violation size,
  whether the blamed column belongs to a violated identity, the branch--city
  pairing of Supermarket Sales as categorical ground truth with the ROC-AUC
  of each layer, and the distance to real rows of identity-satisfying rows).
  The archived outputs were produced on a CPU-only machine; see
  `outputs/README.md`.
- `scripts/27_fidelity_integrity_correlation.py`: Spearman correlation of KS
  complement, association similarity and alpha-precision with the HIF pass
  rate, over all cells, without the vine copula and within each dataset,
  with bootstrap intervals.
- `scripts/make_tables.py`: tables `identity_size`, `pairing` and
  `fidelity_correlation`; an empty header span over several columns now
  keeps the header aligned.

## 2.0.11 (2026-12-10)

### Statistics
- `scripts/15_multiple_comparisons.py` now runs the paired $t$-test and the
  Wilcoxon test as HIF-filtered minus unfiltered, the same direction as the
  reported difference and effect size. Only the sign of the $t$ statistic in
  `outputs/multiple_comparisons.csv` changes; $p$-values, intervals and
  effect sizes are unchanged.
- `scripts/make_tables.py` formats signed $t$ statistics and effect sizes
  with a typographic minus sign.

### Packaging
- Package version aligned with the release tag.

## 2.0.10 (2026-12-06)

### Repository distribution
- Removed the manuscript directory from the public repository and its Git
  history. The manuscript remains available separately to the authors.

## 2.0.9 (2026-12-06)

### Documentation
- Aligned the manuscript and response letter with the corrected GitHub release
  identifier for this revision.

## 2.0.8 (2026-12-06)

### Documentation
- Updated the manuscript, response letter and README to cite the stable
  Zenodo concept DOI and identify the current revision as GitHub release
  v2.0.7; the previous v2.0.6 version DOI is no longer presented as current.

## 2.0.7 (2026-12-06)

### Manuscript and response letter
- Narrowed the statistical-reporting claims so that full paired inferential
  reporting is explicitly tied to the 15 generator--dataset utility
  comparisons; auxiliary filtering comparisons are described separately.
- Corrected the stock-SDV flag-rate wording to match the unrounded output and
  clarified that exchangeability is a sampling assumption.
- Added paired $t$ statistics and degrees of freedom to the multiple-
  comparisons table and documented them in the archived output README.

### Scripts and outputs
- `15_multiple_comparisons.py` records `t_stat` and `df` in
  `multiple_comparisons.csv`.
- `make_tables.py` includes the paired $t$ statistic and degrees of freedom in
  `multiple_comparisons.tex`.

## 2.0.6 (2026-12-05)

### Scripts
- `make_tables.py`: new `rule_stats.tex` summarises the mined rules per
  dataset from `rule_calibration_rules.csv`: number of rules, support,
  held-out matches and smoothed held-out confidence (median and range),
  and the share of rules with held-out confidence below 1.  Experiment
  outputs are unchanged.

## 2.0.5 (2026-12-05)

### Scripts
- `make_tables.py`: the utility tables no longer repeat rows.
  `leakage_free.tex` gives the model trained on the real training records
  once when it is the same for every generator and names the cohorts
  plainly (unfiltered, HIF filter, mined-rule filter); `label_noise.tex`
  has one row per generator for the label-noise filter, against the
  unfiltered cohort and against HIF.  Experiment outputs are unchanged.

## 2.0.4 (2026-12-05)

### Scripts
- `make_tables.py`: `identity_hif.tex` is a compact table of HIF on the
  identity-violating records, one row per generator and one column group per
  dataset (share of violating records, HIF recall, Spearman correlation of
  the score with the size of the violation).  The rule checks, which flag
  every violating record, and the metrics computed on the few
  identity-satisfying records remain in `identity_all_<dataset>.tex`, whose
  block headings now say records instead of rows.  Experiment outputs are
  unchanged.

## 2.0.3 (2026-12-05)

### Scripts
- `make_tables.py`: signed differences and their interval bounds keep their
  sign when they round to zero, so an interval such as [-0.0078, -0.0002]
  is printed as [-0.008, -0.000] rather than [-0.008, +0.000], which read as
  touching zero.  Five cells change in `leakage_free.tex`,
  `target_sweep.tex` and `ablation_utility_gaussian_copula.tex`.
  Experiment outputs are unchanged.

## 2.0.2 (2026-12-05)

### Scripts
- `make_tables.py`: the identity table of every method is written per dataset
  (`identity_all_online_purchases.tex`, `identity_all_supermarket_sales.tex`;
  a single table exceeded a page), and the cross-architecture table adds the
  HIF pass rate of the real training records next to that of held-out ones.
  Experiment outputs are unchanged.

## 2.0.1 (2026-12-05)

### Scripts
- `scripts/make_figures.py` draws four more figures of the results, from the
  same per-seed summaries as the tables: ROC-AUC of every detector per error
  type (`detection.pdf`), the share of each generator's records each HIF layer
  rejects (`layer_rejections.pdf`), the false-rejection rate and ROC-AUC per
  aggregator against the number of columns (`dimensionality.pdf`), and the
  change in macro-F1 from filtering with its 95% interval for every generator
  and dataset (`filtering_effects.pdf`).  Experiment outputs are unchanged.

## 2.0.0 (2026-12-05)

### HIF method
- Leave-one-out calibration p-values are computed from integer counts, so a
  calibration row and a new row with the same score get bit-identical
  p-values (the float subtraction differed by one ulp for about a quarter of
  the rows, which could break ties at the threshold).
- In an ablation mode, a layer the mode leaves out reports a NaN violation
  rate (was 0.0) and its rule counts and rules are not reported.
- Boolean columns are categorical in HIF, as in the rest of the package
  (they were numeric, so NIC regressed on them).
- Hubs are ranked by normalised gain over the majority class instead of raw
  accuracy.  A candidate must beat the majority guess significantly (one-sided
  z-test, `LSEConfig.hub_min_z` = 2.33) and gain at least `min_hub_gain`
  (0.01); stratified CV uses no more folds than the rarest value allows.
- NIC predicts each numeric column from all other columns (categorical context
  plus the other numeric columns) and audits every numeric column, including hubs.
- Conformal calibration: part of the real data (`calibration_fraction`, 0.2) is
  held out; each layer score becomes a conformal p-value and the flag threshold
  is the split-conformal order statistic (k = floor(alpha (n + 1)) smallest
  leave-one-out calibration validity), so a fresh genuine row is rejected with
  probability at most `target_frr` (0.05).  Too-small calibration sets flag
  nothing and warn.  This replaces the fixed 0.5 penalty threshold and the
  `violation_threshold`/`component_floor` options.
- Rules carry a confidence-aware penalty `-log(1 - c)` using held-out confidence
  (estimated on `RulesConfig.holdout_fraction` of the fitting rows, never on the
  calibration rows);
  a hard veto is available as an ablation (`RulesConfig.penalty="veto"`).
- Aggregators: geometric (default), arithmetic, harmonic, product, min, vote
  (strict-majority vote, i.e. the m-th smallest layer p-value, m = floor(k/2)+1,
  calibrated like the others; previously a fixed cut rejecting ~0.7% for a 5%
  target);
  ablation modes `lse_rules` and `nic_rules` added.
- Each flagged row is attributed to a layer and a column: the layer with the
  smallest p-value, ties broken by how far the row lies beyond that layer's
  calibration scores in robust (median/IQR) units.
- One-hot features have positional names, so a column whose name prefixes
  another (`age` / `age_group`) can no longer leak a hub's own column into its
  sentinel; label-based names could also collide.
- NIC's categorical context is the categorical columns only; tables without
  categorical columns no longer predict a numeric column from its own bin.
- Rule mining is exhaustive and deterministic: Apriori join + prune, with all
  candidates counted via packed-bitset popcounts (previously a random sample of
  candidates above 10,000, so the rule set depended on the seed).  Only rules
  with a minimal antecedent are kept, so one inconsistency is not counted by
  several nested rules.  `random_state` is no longer a mining parameter;
  `RulesConfig.max_candidates`/`quantization_bins` (never read) are removed.
- NIC's per-column residual thresholds come from out-of-fold predictions
  (`NICConfig.cv_folds`, 5), as in FRaC.  In-sample residuals were optimistic:
  on the benchmarks 7-15% of fresh genuine rows exceeded a column's 95th
  percentile threshold (up to 20% for single columns); now about 5%.
- Discrete numeric values are labelled by value, not dtype (`3` and `3.0` are
  both `bin_3`), so a float copy of an integer column no longer violates rules.
- Binning labels depend only on the fitted edges (constant subsets of a column
  were previously relabelled `bin_0`).
- `LSEConfig.cv_splits`, `high_cardinality_cap` and `confidence_floor` are now
  honoured (they were previously hard-coded).

### Metrics
- The vine copula generator fitted the independence copula: its default
  truncation level 0 means *no* trees in pyvinecopulib, so every numeric
  dependence was lost (a 0.9 correlation came out as 0.0).  This affects
  every vine-copula result produced with v1.0.0.  The default now fits the full
  vine (`trunc_lvl=None`); 0 is refused.
- The correlation ratio ignores unused levels of a categorical dtype (an
  absent level made an independent pair score a perfect association).
- `AlphaBeta.compute` uses only the `columns` it is given.
- beta-recall follows Alaa et al. (2022) / synthcity: a real point is covered
  only if its nearest synthetic point is closer than its nearest other real
  point and lies within the beta-quantile radius around the synthetic centre.
  The previous version omitted the nearest-neighbour condition and used the
  real centre and radii, so it barely reacted to missing modes (0.84-0.95 on
  copula data where the definition gives 0.05-0.48; 0.37-0.52 for a fully
  collapsed generator, now ~0).  `alpha_beta_scores` matches synthcity's
  `AlphaPrecision.metrics` to 1e-6 on identical inputs.
- Authenticity follows Alaa et al. (2022): a synthetic row is authentic if it
  is farther from its nearest real row than that row is from its own nearest
  real neighbour.  The previous version compared against the nearest
  *synthetic* row, so a generator copying its training data scored ~1; it now
  scores 0 (copula data: 0.84-0.97).

- One convention for all fidelity scores: fractions in [0, 1], higher is
  better, named for what they compute (percentages are display only).
  `tvd` -> `tv_complement` (was 100 x (1 - TVD)), `ks_test` ->
  `ks_complement`, `correlation` (`correlation_distance_score`, 0-100) ->
  `association_similarity`, moment matching and stylized facts 0-100 -> 0-1,
  stylized `predictive_parity` -> table-level `correlation_rank_agreement`,
  HIF metric `*_pct` -> fractions; report section `categorical_tvd` ->
  `categorical_fit`, summary `ks_score`/`tvd_score`/`joint_score`/`logic_score`
  -> `ks_complement`/`tv_complement`/`association_similarity`/`hif_score`.
- Association similarity normalises each pair by its own maximum difference
  (2 for Spearman pairs, 1 for Cramer's V / correlation ratio); the old
  normaliser assumed 2 throughout, so categorical and mixed pairs counted at
  half weight.  Unchanged for all-numeric tables.
- CLI: per-column KS scores were drawn and printed on a 0-100 scale
  ("0.85%"); all bars and percentages now come from the 0-1 scores.
- Experiment helper `aggregate_metrics` no longer swallows metric errors.
- The fidelity pipeline aligns the synthetic frame to the real frame's
  representation before computing metrics (`_utils.align_to_reference`):
  category codes such as `"06"` read back from CSV as `6`/`6.0` no longer
  produce a TV complement of 0 (Census ACS `state`), and numeric columns read
  as text are parsed, with a warning for unparsable values.
- Downstream (TSTR) matches class labels by value for numeric targets (a
  float-typed synthetic target `0.0` matched no real label `0` and the
  evaluation failed), and accepts a real holdout (`Downstream(real_holdout=...)`,
  `fidelity_report(real_holdout=...)`, CLI `--real-holdout`).  Without one it
  tests on a split of the real data the generator may have seen, and reports
  `leakage_free: False`.
- Without a holdout, Downstream's classes are those of the real training
  split: a class whose real rows all fell in the internal test split was
  kept and counted against the real baseline only, which can never predict
  it, so the TSTR/TRR ratio came out too high.
- `fidelity_report(columns=...)` names a requested column missing from the
  real or synthetic data (a `ValueError`) instead of failing with a
  `KeyError`.
- The privacy module (`privacy_audit`, `--privacy`) is removed.  Checked against
  Anonymeter and a true holdout, its membership-inference, singling-out and
  linkability scores rated a generator that copies its training data as low
  risk, and its exact-copy check depended on dtypes.  A faithful
  implementation (e.g. Anonymeter) can be added later as a separately
  validated component.

### API
- `requirements.lock` is generated from `uv.lock` (`uv export`; a pre-commit
  hook fails when they differ).  It was compiled separately with Python 3.13
  and pinned other versions (torch 2.13.0 instead of 2.14.1).  CI installs
  it, so tests run on the locked versions instead of the newest releases.
- CLI help: `--hif-epochs` sets the size of each sentinel random forest
  (10 x N trees); it was described as training epochs of a neural model.
  `evaluate --type` accepts only `cross_sectional`, the only data type
  supported (other values were accepted and ignored).
- `hif_score` returns `row_flags`, `row_validity`, `row_attribution`,
  `row_attribution_layer`, `layer_pvalues`, `calibration_validity`, per-rule
  held-out statistics and the calibrated `validity_threshold`; `hif_score` is the
  fraction of passing rows.  `calibration.flags_at_frr` re-thresholds a result at
  another target rate without refitting.
- `hif_score` accepts a full `config=` and `calibration_data=`; options are
  applied with `build_hif_config`, and unknown options raise `TypeError`.
- Fix: real categorical columns holding non-string values (e.g. a
  `category` column with integer categories) are put in text form before
  the synthetic frame is aligned to them; the aligned synthetic values were
  text, so the two no longer matched (TV complement 0, beta-recall near 0,
  an exact copy reported as authentic).
- Fix: the hyperparameter sweep (script 07) counted a re-drawn row as
  corrupted even when it drew its own values back, biasing recall low; rows
  now count only if a value changed.
- Fix: HIF fixes its active layers at calibration and scores every frame
  on them; NIC keeps every fitted column, scoring missing values as no
  evidence even when a whole column is missing (it used to drop the column,
  so calibration and scoring could aggregate different layers or columns),
  and binned columns keep object dtype when every value is missing (an
  all-missing numeric column crashed the sentinel encoder).
- Fix: TSTR returns an error when fewer than 10 test rows keep a label seen
  in the real data; rows with unseen labels were dropped after the size
  check, so scores could rest on almost no rows.
- A real holdout lacking evaluated columns raises a `ValueError` naming
  them, instead of a bare `KeyError` that aborted the report.
- Fix: CTGAN and TVAE declare column types from the data types instead of
  SDV's name-based detection, which took Census `state` for an
  administrative unit and Supermarket `city` for a city and replaced both
  with invented values ("Alabama", "Abbottfort") rather than learning them.
  Every CTGAN/TVAE cohort on those datasets was affected (TV complement 0).
- Fix: NIC rounds its SVD latent features to 1e-6.  The SVD's sums depend
  on the BLAS thread count and CPU, so latent features differed by ~1e-13
  between runs, which flipped tree splits and HIF flags (about one point of
  flag rate on Supermarket Sales); HIF is now identical across thread
  counts.
- `HIFAuditor.rule_statistics(rows)` reports each mined rule's support,
  confidence and held-out confidence, and its matches, violations and
  empirical confidence on any rows (e.g. fresh genuine rows, to check that
  the held-out confidence is calibrated).
- HIF configuration modes are typed (`Literal`) and validated.
- `HIFMetric` / `fidelity_report` pass the complete `HIFConfig` (previously only
  selected fields were forwarded); `fidelity_report(hif_config=...,
  hif_target_frr=...)` and the `--hif-target-frr` CLI option.
- New `TabDDPMGenerator` (Kotelnikov et al., 2023), available as
  `--generator tabddpm` with the `tabddpm` extra (torch only).  It is a
  package: `generator.py` (data handling, training, configuration) and
  `model.py` (the ported diffusion model).  The model is
  reduced to the configuration TabDDPM uses and runs in process like CTGAN
  and TVAE.  `tests/generators/test_tabddpm_parity.py` checks it against the
  reference implementation, TabSyn's TabDDPM baseline (the authors' code
  without label conditioning, commit cb5ac0f), with shared weights and an
  MLP of unequal layer widths: every diffusion function to float tolerance,
  and the seeded training loss and ancestral sample.  TabDDPM has no
  official default configuration; the defaults (`DEFAULT_HYPERPARAMETERS`)
  are the one its first author recommends as a starting point for any
  dataset (yandex-research/tab-ddpm issue #29: `exp/abalone/ddpm_cb_best`;
  30,000 steps, batch 4,096, lr 3.44e-4, weight decay 0, T = 100, MLP
  512-128, embedding 128, unconditional), used on every dataset and not
  tuned on our data.  Two other published configurations failed on our
  tables, in the authors' code too: TabSyn's (100,000 steps, MLP
  1024-2048-2048-1024) diverged in sampling on Credit (43% of continuous
  values at the real min/max, real 9.6%; mean KS 0.31), and the authors'
  Adult configuration did not learn the numeric columns of Online
  Purchases (98.8% at the min/max).  Data handling and training
  follow the original implementation (yandex-research/tab-ddpm): column
  types are declared (categorical = not numeric by dtype; synthcity alone
  treats any column with more than 10 values as continuous, so US states
  would be diffused as Gaussian noise over integer codes), quantile
  normalisation, a budget of gradient steps (`steps`) over batches
  reshuffled each epoch with the learning rate decayed linearly per step,
  and `round_columns` for integer columns with at most 32 values.  Seeding
  is per generator (synthcity reseeds the global RNG to 0 while building its
  MLP, so its training noise did not depend on the seed).  Synthcity's
  generic post-processing (schema filter and `drop_duplicates`) is not
  applied.  Unconditional, like the other generators (the original
  conditions on the class label).  `fit_info` reports the column types used.
  `generate` without a seed draws a fresh sample, like the other
  generators; with filters that match fewer than `n` rows it warns; the loss
  trace ends at the last step; `verbose=True` prints the loss every 1,000
  steps.

### Experiments
- `scripts/make_tables.py` writes LaTeX tables of the results (booktabs
  `tabular` bodies) to `outputs/tables/`; it is the last step of
  `scripts/run_all.sh`.  Every cell is computed from the per-seed outputs
  with `seed_summary` (mean ± SEM; paired differences with their 95%
  t-interval).  A table whose inputs are missing is skipped; one with a
  malformed input is reported and the script exits with status 1, after
  writing the others.
- `scripts/make_figures.py` draws the figures of the results to
  `outputs/figures/` (marginal fidelity against HIF pass rate per generator
  and dataset); it runs after the tables.
- Hyperparameter sensitivity (07) also runs on Adult.  On Census ACS the only
  categorical column is `state` (the others are area-level rates), so the
  corruption is near-invisible and recall cannot move; on Adult it is
  detectable.  Output files carry the dataset name.
- `generate()` leaves the global random state just after `set_seed(seed)` on
  a cache hit and a miss alike (a miss consumed it in training), and writes
  the cohort file after its metadata, so a present cohort is a complete one.
- `audit_hif` gives the synthetic rows the real rows' representation
  (`align_to_reference`), as `FidelityPipeline` does; `aggregate_metrics`
  and the utility encoding treat boolean columns as categorical.
- `seed_summary` keeps groups whose key is missing.
- The cross-architecture benchmark (03) records `rows` and refuses to resume
  a results file written with another `--rows`.
- Stock SDV audit (17): every seed sampled the same cohort (SDV samples
  from its own fixed random state, and the global seed was set to 0), so
  its spread across seeds was spurious; SDV's random state is now set to the
  seed.  It uses the real rows of the Table 1 cell and checks the identities
  script 09 uses (`_baselines.rules.identity_error`; the supermarket tax
  identity was missing) on the full-table HIF audit, no longer on a
  projection.
- Real-data reference (14) uses the rows of the Table 1 cell: fitted on the
  training split HIF is fitted on in Table 1 and scored on its test split
  (Adult, Credit, Census ACS), or 80/20 of Table 1's rows (the other two).
  It was fitted on 2,000 other rows.
- Script 24 names a missing loss trace or metadata file; scripts 24 and 25
  resume only a checkpoint written with the same settings; script 03's
  error log lists the failures of the current run only; script 02 reports
  an undefined Spearman correlation (a metric constant across levels) as
  missing, not 0; script 15 explains an empty comparison family.
- `scripts/run_all.sh` runs every experiment in dependency order, with
  the arguments of the reported results, logging each step to `logs/`.
- Downstream utility is evaluated only on datasets with a genuine target
  (Adult, Credit, Census ACS; `UTILITY_TARGETS`).  In Online Purchases and
  Supermarket Sales every learnable target is an arithmetic identity of other
  columns (real-data macro-F1 = 1.0) and every other target is at chance, so
  utility there measures identity reproduction; both datasets remain in the
  audits and the identity-verification experiments (`IDENTITY_DATASETS`).
- Utility features exclude only ID-like categorical columns (more distinct
  values than half the rows) instead of columns above 50 levels; Census
  `state` (51 levels) was kept or dropped depending on the seed's sample.
- CTGAN/TVAE train for 300 epochs (the v1.0.0 experiments used 50).
- Generated cohorts and training-loss traces are cached on disk.  The cache key
  covers the full recipe: training data, generator, seed, epochs, settings,
  release versions of the generating libraries (local build tags such as
  torch's `+cu130` are dropped, so CPU and CUDA builds share a key), a
  fingerprint of the generator's source code, and `CACHE_VERSION`.  Cached
  files are validated on read (rows, columns), each has a `.json` record of
  how it was made.  The benchmark frames are defined once
  (`benchmark_cohort`): the training split for datasets with a utility
  target, every sampled row otherwise.
- TabDDPM joins the arithmetic-identity check (script 09); its frames are
  the benchmark frames, so it reuses the benchmark cohorts.  The benchmark
  (script 03) runs on the same seeds as the other paired-utility experiments.
- Baselines live in `scripts/_baselines/` behind one interface (`Detector`:
  `fit` on real rows, `score` with higher = more anomalous, optional
  per-column `attribute`).  `CalibratedDetector` sets every baseline's flag
  threshold by split-conformal calibration on held-out real rows, with the
  functions HIF uses, so all detectors flag at the same false-rejection rate
  on genuine data.  Isolation Forest, LOF and the Gaussian mixture are the
  first detectors on it.
- FRaC baseline (Noto et al., 2012; `_baselines/frac.py`), implemented from
  the paper with the authors' DMKD-era code as the reference for unstated
  details (10-fold out-of-fold error models, smoothed sqrt(n)-bin error
  histograms padded by one range, confusion matrices with a pseudocount of
  1, entropy normalisation, linear SVM + RBF SVM + pruned tree summed).
  Adaptations are listed in the module docstring.
- Data-SUITE baseline (Seedat et al., 2022; `_baselines/datasuite.py`),
  ported from the official code (Apache-2.0) in the configuration of its
  real-data experiments (no copula, PCA to ceil(d/2), per-feature trees with
  1-NN-normalised split-conformal intervals at significance 0.1).  Both of
  the paper's per-row quantities are available: `uncertainty` (Definition
  3.2, the code's ranking) and `inconsistency` (Definition 3.1, features
  outside their interval, uncertainty breaking ties).  Bounds are inclusive
  as in Definition 3.1; the code's strict comparison counted every exactly
  predicted 0/1 value as outside its zero-width interval.
- ALSO baseline (Paulheim & Meusel, 2015; `_baselines/also.py`),
  implemented from the paper: z-standardised attributes, per-attribute
  models with 10-fold cross-validated RRSE pooled over folds, weights
  1 - min(1, RRSE), the weighted Euclidean score of Eq. 3.  A pruned
  regression tree (at least 4 rows per leaf) stands in for M5', which
  scikit-learn lacks.  Our adaptations: models refitted on all training
  rows score new rows (the paper scores its training rows out of fold), and
  categorical attributes, which the paper leaves to future work, use the
  Brier error relative to the class-prior predictor.
- Rule-check baseline of Long et al. (2025; `_baselines/rules.py`):
  per-row hierarchy consistency (tuple seen in the training rows) and
  arithmetic identities (relative tolerance 1e-3), with hand-written rule
  sets as in the paper.  Only the paper's rule kinds are used and only rules
  every real row satisfies: Supermarket Sales (four identities, branch-city)
  and Online Purchases (two identities).  Adult, Credit Default and Census
  ACS have no such rules; a test checks every rule against all real rows.
- Baselines checked against their papers and the authors' code (ALSO:
  weights equal the reference package's to 6 decimals; Data-SUITE: conformal
  intervals identical to `nonconformist` 2.1.0's).  FRaC compared nominal
  predictor values as text, so a 0/1 column scored differently as int and as
  float (a generator returning 0.0/1.0 had its rows flagged for that alone);
  values are now compared by value.  ALSO chooses a classifier's pruning by
  the Brier score it uses, not accuracy, and draws folds over the rows whose
  value is known (a column known on fewer rows than folds failed).  The
  remaining differences from the authors' code are listed in each module
  docstring.
- The error-detection experiment (script 05) runs HIF and every baseline on
  one split per seed (model 60%, calibration 20%, evaluation 20%), all
  calibrated on the same calibration rows to the same false-rejection rate;
  the baselines were previously given the true corruption rate
  (`contamination=level`).  Errors are planted into genuine evaluation rows
  (primary: unmodified rows are verified-valid negatives) and into
  Gaussian-copula rows (with the negative controls).  It reports precision,
  recall and F1 at the cut-off, ROC/PR-AUC, the measured false-rejection
  rate on untouched genuine rows with the HIF layer behind each flag, and
  attribution accuracy (blamed column among the changed ones) against a
  random column.  Corruptions return the cells they changed; a selected
  row that drew its own values back no longer counts as corrupted.  The
  matched-threshold script (05_heldout_matched_threshold) is removed: every
  method is now matched on the false-rejection rate.
- The component ablation (script 06) covers detection as well as utility,
  for every subset of the three layers and every aggregator, all calibrated
  to the same false-rejection rate on held-out real rows (measured and
  reported).  Detection uses the protocol of script 05; utility compares
  each variant with a random filter at the same retention and reports the
  unfiltered and train-on-real F1 alongside.  It replaces the utility-only
  comparison at differing retention.
- The leakage-free utility experiment (script 19) compares each filter with
  a random filter that keeps as many rows (mean of five draws;
  `random_filter_utility`, shared with script 06) as well as with the
  unfiltered cohort, both with paired intervals and p-values, and reports a
  model trained on the real training rows as the reference.  Checkpoints
  without these fields are rejected instead of upgraded in place.
- The identity check (script 09) reports, for HIF and every baseline at the
  same false-rejection rate, how many identity-violating synthetic rows each
  flags (recall), the flag rate on satisfying rows, precision, ROC-AUC and
  the correlation with the size of the violation, plus the HIF layer behind
  each caught violation.  Whole rows are audited (previously only the
  identity columns), and the identities are those of the rule-check
  baseline (one definition instead of two).
- Rule-calibration report (script 23, new): per mined rule its support,
  mining and held-out confidence and its record on fresh genuine rows,
  checked pooled (predicted against observed violations, since a handful of
  fresh rows match each rule); the share of fresh genuine rows breaking at
  least one rule next to HIF's calibrated false-rejection rate; and the
  hard-veto and confidence-aware rule penalties compared on false
  rejections and on planted errors.
- The representation-drift audit (script 18) no longer adds a derived
  age-quartile column to the data the generator and HIF see (age groups are
  training quartiles, for reporting only); it uses the leakage-free
  benchmark frames and reports, per group, the share shift against a random
  filter at the same retention, HIF's flag rate on synthetic rows, and its
  false-rejection rate on held-out genuine rows.  Gaps compare groups with
  at least 30 rows.
- Aggregators across the number of attributes (script 25, new): per
  seed, nested column subsets of Credit (4, 8, 12, 16, 24
  columns, each with the table's share of numeric columns) and, at each
  width, every aggregator of the full model fitted and calibrated on the
  same rows.  Reports the measured false-rejection rate on genuine rows and
  detection of each planted error type.  The HIF variants and the detection
  loop of script 06 moved to `_detection.py` (`VARIANTS`,
  `variant_auditor`, `detection_rows`) so both scripts share them.
- Every table reports its spread across seeds the same way: one helper, `seed_summary`, gives per metric the mean over
  seeds, its standard error and 95% t-interval.  Scripts 02, 03, 05, 06, 07,
  09, 14, 17, 18 and 23 use it; before, 03 and 17 gave standard deviations,
  05, 06, 07 and 09 standard errors, and 02, 18 and 23 the mean only.
  Script 02 now writes per-level and monotonicity summaries, 05 a summary
  of the genuine false-rejection rate, and 07 its per-seed rows.  The
  real-data reference of Table 1 (14) was one split; it now runs over the
  seeds of script 03, and no longer depends on a module-level variable.
- Generator convergence check (script 24, new): for each dataset and neural
  generator (CTGAN, TVAE, TabDDPM), the benchmark cohort of one seed (the
  cached cohort script 03 uses) is checked for a settled training loss
  (change over the last 10% of the trace relative to the loss range; CTGAN's
  generator and discriminator losses), marginal fit (share of continuous
  values at the real min/max, KS, total variation), coverage
  (alpha-precision and beta-recall against half the training rows, next to
  the scores of the other half: the reference a perfect generator would
  reach) and copying (Gower distance to the closest training row against the
  real rows' own nearest-neighbour distance, and exact copies against real
  duplicates).  Cohort metadata now records the fit time of every generator
  and the device.
- One seed policy (`N_SEEDS`, `N_SEEDS_PAIRED` in `_exp_utils`): 10 seeds
  for every experiment whose downstream-utility differences are tested
  pairwise across seeds (03 via 15, 06, 10, 19-22; with 5 seeds a two-sided
  Wilcoxon test cannot go below p = 0.0625), 5 for descriptive experiments
  (02, 05, 07, 09, 17, 18).  Defaults used to range from 1 to 10.
- Held-out corruption experiments (05, 05_matched): every (seed, strategy,
  level) cell has its own random stream and both scripts build cohorts with
  the same functions (`seed_cohort`, `corrupt`).  05_matched loaded the seed-42
  real sample for every seed and shared one stream across cells, so it scored
  different cohorts than script 05 for seeds 43+ (and for different level
  sets); a mismatch with script 05's results is now an error, and detector
  failures are no longer recorded as all-zero predictions.
- Planted corruptions live in one module (`scripts/_corruptions.py`) with
  honest names: three error types (`marginal_resampling`, was
  `random_injection`; `conditional_swap`, was `semantic_hallucination` and
  script 02's copy; `imputation_artifact`, was `feature_dropout`) scored with
  F1/AUC, and two negative controls whose marked rows are valid, reported as
  flag rates: `near_duplicate` (was `row_duplication`, labelled as an error)
  and `real_shifted` (was `covariate_shift`, which marked the detectors' own
  training rows as errors; now genuine rows from a disjoint 20% real holdout,
  drawn without replacement).  Level 0 changes nothing (it corrupted one row).
- Script 03 keeps failed cells out of its results file
  (`full_benchmark_errors.csv`, retried on resume), checks the CSV header when
  appending, and exits with an error when cells failed.  Error rows used to be
  appended to the results CSV, which broke its parsing and made resume
  silently recompute everything.
- Label-noise baseline (scripts 16 and 22) shares one implementation
  (`label_model_curation`).  Script 16 clipped unseen labels (-1) to class 0
  and indexed probability columns by label value, which reads the wrong column
  when classes are not 0..K-1; labels are now looked up among the model's
  classes and unseen labels rejected, as script 22 already did.
- Hyperparameter sensitivity (script 07) evaluates HIF on held-out real rows:
  per seed the real sample is split in half, HIF fits on one half and 5% of
  the other half is corrupted; recall and the false-rejection rate on the
  clean held-out rows are reported.  It used to score a corrupted copy of
  HIF's own fit rows from one seed-42 sample for every seed.  The defaults
  are fixed a priori; the script does not select them.
- All downstream-utility results use the leakage-free protocol (the real
  sample is split before the generator, HIF or any filter is fitted).  Script
  19 gains the rules-only filter arm (rules mined on the training split) and
  a per-filter paired summary; script 04, its overlapping-cohort predecessor,
  is removed.  The leakage-free target sweep (script 20) now covers Census
  ACS and Credit and reads hub membership from the fitted auditor; script 13,
  its overlapping-cohort predecessor with hard-coded v1 hub lists, is removed.
  Scripts 12 (target-leakage control) and 16 (label-noise baseline) are
  removed in favour of their leakage-free versions, scripts 21 and 22.
  The cross-architecture benchmark (03), the component ablation (06) and
  the threshold-utility sweep (10) split the same way: the generator, the
  fidelity metrics, HIF and the rule miner see only the training split, and
  F1 is measured on the test split.  Their rows record `n_real_train` and
  `n_real_test`.  Datasets without a utility target (03) still use every
  sampled row.  The ablation no longer turns a failed configuration into a
  NaN row; the error propagates.  Script 10's summary now pairs the full and
  filtered F1 by seed (a missing filtered F1 used to misalign the arms).
- The overlapping-cohort utility helper (`utility_metrics`, which split the
  same real rows the generator and HIF were fitted on) is removed.
  Downstream features and labels are encoded by one `UtilityEncoding`,
  learned from the real training rows and applied to the training,
  synthetic and test frames alike.  Before, the training and test frames
  were encoded by two different rules (an ID-like share vs. a 50-level cap),
  so the 51-level Census `state` column existed in training but not in test
  and every Census utility cell raised `KeyError`.  The label-noise baseline
  (script 22) uses the same encoding.
- Scripts use the auditor's `row_flags`; threshold sweeps vary `target_frr`.

## 1.0.0

Archived at https://doi.org/10.5281/zenodo.24664527.
