# High Fidelity, Broken Dependencies: Row-Level Integrity Auditing for Synthetic Tabular Data

<div align="center">

<img src="assets/logo.png" alt="Tabular Polygraph logo" width="140"/>

[![CI](https://github.com/ahmed-fouad-lagha/tabular-polygraph/actions/workflows/ci.yml/badge.svg)](https://github.com/ahmed-fouad-lagha/tabular-polygraph/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.12-blue)](requirements.lock)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)](https://pytorch.org)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24664526.svg)](https://doi.org/10.5281/zenodo.24664526)

**A Hybrid Integrity Framework (HIF) for row-level auditing of synthetic tabular data.**

---

</div>

The Hybrid Integrity Framework (HIF) is a row-level audit for synthetic tabular data. Aggregate metrics can show close marginal alignment even when individual synthetic rows break dependencies present in the real data. HIF checks every synthetic row with three complementary layers (sentinel classifiers for categorical dependencies, residual checks for numeric columns, and mined implication rules), turns each layer's score into a conformal p-value against held-out real rows, and flags the row when the combined validity falls below a calibrated threshold. The threshold is set so that a genuine row is flagged with probability at most a chosen rate (5% by default; guaranteed when the held-out and audited genuine rows are exchangeable), and every flag names the layer and column responsible. HIF is a diagnostic relative to the available reference data, not a universal validity certificate.

<p align="center">
	<img src="assets/hif_architecture.png" alt="Hybrid Integrity Framework architecture" width="88%"/>
	<br>
	<em>Figure 1: The Hybrid Integrity Framework (HIF)</em>
</p>

HIF provides:

- **Logical Sentinel Ensemble (LSE):** conditional classifiers over binned feature values, including quantized numeric hubs. Hubs are the columns the rest of the row predicts best, ranked by gain over always guessing the majority value.
- **Neighbor-Invariant Continuity (NIC):** residual checks that predict each numeric column from all other columns (categorical context and the other numeric columns).
- **Implication-rule checks:** automatically mined, high-confidence rules; a violation costs `-log(1 - c)` where `c` is the rule's confidence on held-out real rows.
- **Calibrated aggregation:** each layer's score is turned into a conformal p-value against held-out real rows, the layers are combined (geometric mean by default; arithmetic, harmonic, product, min and majority vote are available), and the flag threshold is set so that a target fraction of genuine rows (`target_frr`, default 5%) is rejected.
- **Attribution:** every flagged row names the layer and column responsible.

#### Core workflow
1. Hold out part of the real reference data for calibration.
2. Fit binnings, sentinels, NIC regressors, and implication rules on the rest.
3. Calibrate each layer and the flag threshold on the held-out real rows.
4. Score each synthetic row, flag it, and attribute the flag to a layer and column.

#### Versions

The code accompanying the originally submitted manuscript is release
[v1.0.0](https://doi.org/10.5281/zenodo.24664527) (git tag `v1.0.0`); see
[CHANGELOG.md](CHANGELOG.md) for what changed since.

#### Validation and scope

The repository includes cross-generator audits on five public benchmarks, leakage-free utility analyses, and representation-drift checks. HIF can identify dependency violations that aggregate metrics do not localize, but its filtering utility is target- and dataset-dependent; density-based baselines can be stronger for near-deterministic continuous arithmetic constraints.

## Setup

```bash
git clone https://github.com/ahmed-fouad-lagha/tabular-polygraph.git
cd tabular-polygraph
pip install -e .

# Verify environment
tabular-polygraph list
```

To reproduce the experiments exactly, use the locked environment (`uv sync`, see
`uv.lock`). The experiment scripts live in `scripts/`; generated cohorts are cached
in `data/synthetic_cache/` so each generator is trained once per dataset and seed.
`bash scripts/run_all.sh` runs every experiment of the paper with its arguments
(`bash scripts/run_all.sh 03 15` runs selected steps); results go to `outputs/`
(see `outputs/README.md`) and one log per step to `logs/`.

### Optional generators

CTGAN, TVAE, TabDDPM and the vine copula are optional extras, e.g.
`pip install -e ".[ctgan,tvae,tabddpm,vine]"`.  TabDDPM (Kotelnikov et al., 2023)
is part of the package and needs only torch; it uses a GPU when one is available.
It runs with the configuration its first author recommends for any dataset,
and its model is checked against the [TabSyn](https://github.com/amazon-science/tabsyn)
version of the authors' code in `tests/generators/test_tabddpm_parity.py`.

## Quick Start

Evaluate synthetic data against real reference data. The evaluation reports fidelity metrics and the HIF integrity diagnostic; downstream utility is included when a target is supplied.

> **Reproducibility:** pinned dataset snapshots are bundled in `data/cache/*.parquet`.
> `load_dataset` uses these snapshots by default, so bundled experiment runs can be
> reproduced offline without relying on live Census API or UCI sources. Delete
> `data/cache/` to instead use freshly downloaded data.

```bash
# 1. Generate synthetic data from the bundled Census ACS snapshot
tabular-polygraph generate census_acs --rows 100 --output synthetic.csv

# 2. Audit the synthetic rows against the real reference data
tabular-polygraph evaluate data/cache/census_acs.parquet synthetic.csv --type cross_sectional --hif-epochs 10
```

## CLI Reference

### Generate Synthetic Data

```bash
tabular-polygraph generate <dataset_id_or_path> \
  --rows <number_of_rows> \
  --generator <type> \
  --seed <integer> \
  --output <filename.csv>
```

### Audit Synthetic Data (Fidelity Report)

```bash
tabular-polygraph evaluate <real_data_path> <synthetic_data_path> \
  --type <cross_sectional|time_series|panel> \
  --hif-epochs <integer> \
  --hif-target-frr <rate> \
  --seed <integer> \
  --target <target_column_for_utility> \
  --output <report.json>
```

`--hif-target-frr` sets the fraction of held-out real rows HIF may reject (default
0.05).

## Python API

```python
import pandas as pd
from tabular_polygraph import hif_score  # one-liner row-level audit
from tabular_polygraph.dataset import load_dataset
from tabular_polygraph.fidelity import fidelity_report

# 1. Load Data
real = load_dataset("census_acs")
syn = pd.read_csv("synthetic.csv")

# 2. Generate a fidelity report, including the HIF diagnostic
report = fidelity_report(real, syn, dataset_type="cross_sectional")
# hif_score: share of synthetic rows that pass the audit
print(f"HIF pass rate: {report['summary']['hif_score']:.1%}")

# 3. Row-level audit: flags, penalties and attribution
# Penalties lie in [0, 1]; higher values mean less consistent with the reference
# data. Rows are flagged at a threshold calibrated so that about 5% of held-out
# real rows would be flagged (target_frr).
hif_results = hif_score(real, syn, target_frr=0.05)
syn["hif_penalty"] = hif_results["row_penalties"]
syn["hif_flag"] = hif_results["row_flags"]
syn["hif_layer"] = hif_results["row_attribution_layer"]  # lse / nic / rules
syn["hif_column"] = hif_results["row_attribution"]  # column blamed for the flag

print(syn[syn["hif_flag"]].sort_values("hif_penalty", ascending=False).head(5))
```

## License

This project is licensed under the Apache License 2.0 — see [LICENSE](LICENSE) for details.
