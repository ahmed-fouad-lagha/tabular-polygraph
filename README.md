<div align="center">

<img src="assets/logo.png" alt="Tabular Polygraph logo" width="140"/>

# Tabular Polygraph

**Row-level integrity auditing for synthetic tabular data**

[![CI](https://github.com/ahmed-fouad-lagha/tabular-polygraph/actions/workflows/ci.yml/badge.svg)](https://github.com/ahmed-fouad-lagha/tabular-polygraph/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-%E2%89%A53.10-blue)](pyproject.toml)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache_2.0-blue.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24664526.svg)](https://doi.org/10.5281/zenodo.24664526)

</div>

Synthetic tables can match the real data column by column and still contain
rows that no real record could have: a five-year-old with a high-school
diploma, an income that contradicts the hours worked. Aggregate fidelity
metrics average such rows away. Tabular Polygraph audits each synthetic row
individually with the **Hybrid Integrity Framework (HIF)**, flags the rows that
break dependencies present in the real data, and names the layer and column
responsible for each flag.

The package also provides five tabular generators, a fidelity report that
places HIF next to standard metrics, and the scripts that reproduce the
accompanying experiments.

## Contents

- [How HIF works](#how-hif-works)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Python API](#python-api)
- [Command-line interface](#command-line-interface)
- [Datasets and generators](#datasets-and-generators)
- [Reproducing the experiments](#reproducing-the-experiments)
- [Scope and limitations](#scope-and-limitations)
- [Development](#development)
- [License](#license)

## How HIF works

HIF is fitted on real reference data and then scores synthetic rows. Three
layers each check a different kind of dependency:

| Layer | Checks | How |
|---|---|---|
| **Logical Sentinel Ensemble (LSE)** | Categorical dependencies | Random-forest classifiers predict *hub* columns (binned) from the rest of the row. Hubs are the columns the rest of the row predicts best, ranked by gain over always guessing the majority value. |
| **Neighbor-Invariant Continuity (NIC)** | Numeric dependencies | Gradient-boosting regressors predict each numeric column from all other columns; a row is scored by its residual relative to the residuals of real rows. |
| **Implication rules** | Deterministic co-occurrences | High-confidence rules (`IF A and B THEN C`) are mined from the real data; breaking a rule with confidence `c` costs `-log(1 - c)`, where `c` is measured on held-out real rows. |

The layers are combined by **conformal calibration**:

1. Part of the real data (20% by default) is held out and never used for fitting.
2. Each layer's score on a synthetic row is converted into a p-value against
   the scores of the held-out real rows.
3. The p-values are combined (geometric mean by default; arithmetic,
   harmonic, product, minimum and majority vote are available) into a row
   validity.
4. A row is flagged when its validity falls below a threshold set on the
   held-out rows, so that a genuine row is flagged with probability at most
   `target_frr` (5% by default). The bound holds whenever the held-out and
   audited genuine rows are exchangeable.
5. Each flagged row is attributed to the layer with the smallest p-value and
   to the column that layer blames.

Because the threshold is calibrated, the flag rate on synthetic data reads
directly against the rate expected for genuine rows: a generator whose rows
are flagged at 30% is producing far more implausible rows than the 5%
expected of real ones.

## Installation

Tabular Polygraph requires Python 3.10 or later and is tested on Python 3.12.

```bash
git clone https://github.com/ahmed-fouad-lagha/tabular-polygraph.git
cd tabular-polygraph
pip install -e .
```

The core installation includes HIF, the fidelity metrics and the Gaussian
copula generator. The other generators are optional extras:

| Extra | Adds |
|---|---|
| `ctgan` | CTGAN (`ctgan` library, PyTorch) |
| `tvae` | TVAE (SDV, PyTorch) |
| `tabddpm` | TabDDPM (PyTorch; a GPU is used when available) |
| `vine` | Vine copula (`pyvinecopulib`) |
| `plot` | Figures produced by the experiment scripts (`matplotlib`, `seaborn`) |
| `test`, `dev` | Test suite; development tools |

```bash
pip install -e ".[ctgan,tvae,tabddpm,vine]"
```

## Quick start

Generate synthetic rows from a bundled dataset and audit them against the
real data:

```bash
tabular-polygraph generate census_acs --rows 1000 --output synthetic.csv
tabular-polygraph evaluate data/cache/census_acs.parquet synthetic.csv
```

`evaluate` prints the fidelity report, including the HIF pass rate, the
rules most often broken and example violating rows. Add `--output report.json`
to save it.

## Python API

### Row-level audit

```python
import pandas as pd

from tabular_polygraph import hif_score, load_dataset

real = load_dataset("census_acs")
synthetic = pd.read_csv("synthetic.csv").drop(columns="syn_id")

audit = hif_score(real, synthetic, target_frr=0.05)

synthetic["flagged"] = audit["row_flags"]
synthetic["validity"] = audit["row_validity"]          # in [0, 1]; low = implausible
synthetic["layer"] = audit["row_attribution_layer"]    # "lse", "nic" or "rules"
synthetic["column"] = audit["row_attribution"]         # column blamed for the flag

print(f"pass rate: {audit['hif_score']:.1%}")
print(synthetic[synthetic["flagged"]].sort_values("validity").head())
```

`hif_score` fits HIF on `real` and scores `synthetic` in one call. Keyword
arguments override the defaults (for example `hif_hubs`, `aggregation` or
`rule_min_confidence`), and `calibration_data=` calibrates on real rows of
your choice instead of an internal 20% hold-out. `load_dataset` returns at
most 2,000 rows by default; pass `n` to fit on more of the reference data.

To audit several synthetic tables against the same reference, fit once and
score each table:

```python
from tabular_polygraph.fidelity.hif import HIFAuditor

auditor = HIFAuditor().fit(real)
for name, table in {"model_a": synthetic_a, "model_b": synthetic_b}.items():
    print(name, auditor.score(table)["hif_score"])
```

### Fidelity report

`fidelity_report` places HIF next to standard metrics:

```python
from tabular_polygraph import fidelity_report

report = fidelity_report(real, synthetic, target_col="household_income")
summary = report["summary"]
```

| Summary key | Measures |
|---|---|
| `moment_matching_score` | Agreement of per-column moments |
| `ks_complement`, `tv_complement` | Per-column distribution similarity (numeric, categorical) |
| `association_similarity` | Agreement of pairwise associations |
| `alpha_precision`, `beta_recall`, `authenticity` | Fidelity, coverage and novelty of the synthetic rows in feature space |
| `hif_score` | Share of synthetic rows that pass the HIF audit |
| `tstr_ratio` | Train-on-synthetic / train-on-real performance (requires `target_col`) |

### Generators

```python
from tabular_polygraph import GaussianCopulaGenerator, load_dataset

real = load_dataset("adult")
generator = GaussianCopulaGenerator().fit(real)
synthetic = generator.generate(5000, seed=0)
```

`CTGANGenerator`, `TVAEGenerator`, `TabDDPMGenerator` and
`VineCopulaGenerator` share this interface.

## Command-line interface

| Command | Purpose |
|---|---|
| `tabular-polygraph list` | List the bundled datasets |
| `tabular-polygraph info <dataset>` | Show a dataset's source and columns |
| `tabular-polygraph validate <file>` | Check a real data file before fitting |
| `tabular-polygraph generate <dataset>` | Fit a generator and write synthetic rows |
| `tabular-polygraph evaluate <real> <synthetic>` | Fidelity report with the HIF audit |
| `tabular-polygraph download <dataset>` | Download a dataset from its public source |

Frequently used options:

```bash
tabular-polygraph generate adult --generator ctgan --rows 5000 --seed 0 \
  --output adult_ctgan.csv

tabular-polygraph evaluate adult_train.csv adult_ctgan.csv --target income \
  --real-holdout adult_test.csv --hif-target-frr 0.05 --output report.json
```

| Option | Effect |
|---|---|
| `generate --generator` | `copula` (default), `ctgan`, `tvae`, `vine` or `tabddpm` |
| `generate --input FILE` | Fit on your own file instead of a bundled dataset |
| `evaluate --target COL` | Add train-on-synthetic, test-on-real utility for `COL` |
| `evaluate --real-holdout FILE` | Real rows the generator never saw, so utility is measured without leakage |
| `evaluate --hif-target-frr RATE` | Share of genuine rows HIF may flag (default 0.05) |

Every command documents all of its options under `--help`.

## Datasets and generators

Five public datasets are bundled as snapshots in `data/cache/`, so every
example and experiment runs offline and on the same data. `load_dataset(id)`
returns a random sample of up to 2,000 rows (set `n` for more) without the
identifier and excluded columns listed in the dataset registry; the column
counts below are as loaded.

| ID | Dataset | Rows | Columns | Source |
|---|---|---:|---:|---|
| `census_acs` | Census ACS income and housing | 2,462 | 10 | US Census ACS 5-year estimates, 2022 |
| `adult` | Adult census income | 30,162 | 11 | UCI Machine Learning Repository |
| `credit` | Credit card default | 30,000 | 24 | UCI Machine Learning Repository |
| `online_purchases` | Online purchases, 2006–2019 | 664 | 7 | ptvan/datasets |
| `supermarket_sales` | Supermarket sales | 1,000 | 13 | Plotly datasets |

| Generator | Option | Implementation |
|---|---|---|
| Gaussian copula | `copula` | Built in |
| Vine copula | `vine` | `pyvinecopulib`; full vine, families selected by BIC |
| CTGAN | `ctgan` | `ctgan` library, default hyperparameters |
| TVAE | `tvae` | SDV, default hyperparameters |
| TabDDPM | `tabddpm` | Built in; the model is tested against the authors' reference implementation |

## Reproducing the experiments

The experiments run in the locked environment defined by `uv.lock`:

```bash
uv sync --all-extras
source .venv/bin/activate
bash scripts/run_all.sh            # every experiment, in dependency order
bash scripts/run_all.sh 05 06      # selected steps only
```

Without uv, the same versions install with pip from `requirements.lock`,
which is generated from `uv.lock`:

```bash
pip install -r requirements.lock
pip install --no-deps -e .
```

Each script in `scripts/` writes its results to `outputs/` (described in
[`outputs/README.md`](outputs/README.md)) and its log to `logs/`. Generated
synthetic cohorts are cached in `data/synthetic_cache/`, so each generator is
trained once per dataset and seed. TabDDPM dominates the running time; a GPU
is strongly recommended. The last step writes LaTeX tables of all results to
`outputs/tables/`.

Releases are archived on Zenodo
([concept DOI 10.5281/zenodo.24664526](https://doi.org/10.5281/zenodo.24664526));
the git tag of each release identifies the code that produced its results.
[`CHANGELOG.md`](CHANGELOG.md) lists the changes between releases.

## Scope and limitations

- HIF judges plausibility **relative to the reference data**. A dependency
  absent from, or too rare in, the real data cannot be checked, and a flag is
  evidence of implausibility, not proof of an error.
- The false-flag bound assumes the held-out and audited genuine rows are
  exchangeable; under distribution shift between them it does not hold.
- Filtering flagged rows does not always improve downstream models; the
  effect depends on the dataset and the prediction target.
- Only cross-sectional tables are supported; time series and panel data are
  not.

## Development

```bash
pip install -e ".[dev,ctgan,tvae,tabddpm,vine]"
pre-commit install
pytest
```

Continuous integration runs the linters and the test suite, on the locked
dependency versions, on every push and pull request to `main`.

## License

Apache License 2.0; see [LICENSE](LICENSE).
