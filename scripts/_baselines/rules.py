"""Row-level rule checks of Long, Xu & Brintrup (2025), "Evaluating
Inter-Column Logical Relationships in Synthetic Tabular Data Generation"
(arXiv:2502.04055).

Implemented from the paper.  The authors' later code (TabLogicEval, no
license) was read for unstated details only:

* Hierarchical Consistency (HCS, Eq. 1): for a group G_k of columns, a row is
  consistent when its tuple of values over G_k is among the tuples C_k seen
  in the real data (values compared as strings, as in the code).  C_k comes
  from the training rows only, so held-out real rows are not trivially
  consistent.
* Multivariate Dependency (MDI, Eq. 2): an arithmetic identity
  target = f(sources) holds when |target - f| <= 1e-3 * max(|target|, 1e-8)
  (the code's relative tolerance; the paper writes "=").

HCS and MDI are reported in the paper as cohort averages of exactly these
per-row, per-check indicators.  Long et al. write their rules by hand for
their one dataset; ``RULE_SETS`` below does the same for ours, keeping only
the paper's kinds (hierarchies and arithmetic identities; no dataset as loaded
has the paper's third kind, date order: the Online Purchases source has order
and shipment dates, which the loader drops) and only rules every real row
satisfies.
Adult, Credit Default and Census ACS have none: their constraints are at most
semantic (e.g. "Husband" implies male), which the paper's code discards, and
the arithmetic candidates (Credit's month-to-month delay chain, Census cost
burden = 12 housing cost / income) fail on 32% and 100% of real rows.

Our choices, beyond the paper: the per-row score pools both kinds as the share
of checks violated (the paper reports HCS and MDI separately), and
``attribute`` splits each violated check equally among its columns (the paper
attributes nothing).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .base import Detector

RELATIVE_TOLERANCE = 1e-3


@dataclass(frozen=True)
class Identity:
    """``target = formula(frame)``; ``sources`` are the formula's columns."""

    target: str
    sources: tuple[str, ...]
    formula: Callable[[pd.DataFrame], pd.Series]
    description: str

    @property
    def columns(self) -> tuple[str, ...]:
        return (self.target, *self.sources)

    def relative_error(self, rows: pd.DataFrame) -> np.ndarray:
        """|target - formula| / max(|target|, 1e-8) per row."""
        actual = rows[self.target].to_numpy(float)
        expected = np.asarray(self.formula(rows), dtype=float)
        return np.abs(actual - expected) / np.maximum(np.abs(actual), 1e-8)

    def violated(self, rows: pd.DataFrame) -> np.ndarray:
        return ~(self.relative_error(rows) <= RELATIVE_TOLERANCE)


@dataclass(frozen=True)
class RuleSet:
    groups: tuple[tuple[str, ...], ...] = ()
    identities: tuple[Identity, ...] = ()
    note: str = ""


# Rules written from each dataset's documented column definitions and checked
# to hold on every real row (tests/scripts/test_baselines_rules.py).
RULE_SETS: dict[str, RuleSet] = {
    "supermarket_sales": RuleSet(
        groups=(("branch", "city"),),
        identities=(
            Identity(
                "cogs",
                ("unit_price", "quantity"),
                lambda d: d["unit_price"] * d["quantity"],
                "cost of goods sold = unit price x quantity",
            ),
            Identity(
                "tax_5pct",
                ("cogs",),
                lambda d: 0.05 * d["cogs"],
                "5% tax on the cost of goods sold",
            ),
            Identity(
                "total",
                ("cogs", "tax_5pct"),
                lambda d: d["cogs"] + d["tax_5pct"],
                "total = cost of goods sold + tax",
            ),
            Identity(
                "gross_income",
                ("total", "cogs"),
                lambda d: d["total"] - d["cogs"],
                "gross income = total - cost of goods sold",
            ),
        ),
    ),
    "online_purchases": RuleSet(
        identities=(
            Identity(
                "item_subtotal",
                ("purchase_price", "quantity"),
                lambda d: d["purchase_price"] * d["quantity"],
                "subtotal = purchase price x quantity",
            ),
            Identity(
                "item_total",
                ("item_subtotal", "item_tax"),
                lambda d: d["item_subtotal"] + d["item_tax"],
                "total = subtotal + tax",
            ),
        ),
    ),
    "adult": RuleSet(note="no hierarchy, identity or date-order rule"),
    "credit": RuleSet(note="no exact rule holds on the real data"),
    "census_acs": RuleSet(note="area aggregates: no exact rule holds"),
}


def identity_error(dataset: str, rows: pd.DataFrame) -> np.ndarray:
    """Largest relative error over the dataset's identities, per row."""
    identities = RULE_SETS[dataset].identities
    if not identities:
        raise ValueError(f"{dataset} has no arithmetic identities")
    return np.max([i.relative_error(rows) for i in identities], axis=0)


@dataclass
class LongRulesDetector(Detector):
    """Share of a row's rule checks it violates (higher = more anomalous)."""

    rules: RuleSet = field(default_factory=RuleSet)
    name: str = "Long et al. rules"

    @classmethod
    def for_dataset(cls, dataset_id: str) -> LongRulesDetector:
        return cls(RULE_SETS[dataset_id])

    @property
    def n_checks(self) -> int:
        return len(self.rules.groups) + len(self.rules.identities)

    @staticmethod
    def _tuples(rows: pd.DataFrame, group: tuple[str, ...]) -> pd.Series:
        return rows[list(group)].astype(str).agg("||".join, axis=1)

    def fit(self, real: pd.DataFrame) -> LongRulesDetector:
        missing = {
            c
            for check in (
                *self.rules.groups,
                *(i.columns for i in self.rules.identities),
            )
            for c in check
        } - set(real.columns)
        if missing:
            raise KeyError(f"rule columns missing from the data: {sorted(missing)}")
        self.columns = list(real.columns)
        self.valid = {g: set(self._tuples(real, g)) for g in self.rules.groups}
        return self

    def _violations(
        self, rows: pd.DataFrame
    ) -> list[tuple[tuple[str, ...], np.ndarray]]:
        rows = rows.reset_index(drop=True)
        out = [
            (g, ~self._tuples(rows, g).isin(self.valid[g]).to_numpy())
            for g in self.rules.groups
        ]
        out += [(i.columns, i.violated(rows)) for i in self.rules.identities]
        return out

    def attribute(self, rows: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(0.0, index=range(len(rows)), columns=self.columns)
        for columns, violated in self._violations(rows):
            for col in columns:
                out[col] += violated / (len(columns) * self.n_checks)
        return out

    def score(self, rows: pd.DataFrame) -> np.ndarray:
        if self.n_checks == 0:
            return np.zeros(len(rows))
        return self.attribute(rows).sum(axis=1).to_numpy()
