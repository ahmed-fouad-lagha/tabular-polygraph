"""Row-level baselines compared with HIF, all calibrated the same way.

See ``base.py`` for the interface and the shared split-conformal calibration.
"""

from .also import ALSODetector
from .base import CalibratedDetector, Detector, TabularEncoder, is_categorical
from .datasuite import DataSuiteDetector
from .density import GMMDetector, IsolationForestDetector, LOFDetector
from .frac import FRaCDetector
from .rules import RULE_SETS, LongRulesDetector

__all__ = [
    "comparators",
    "ALSODetector",
    "CalibratedDetector",
    "DataSuiteDetector",
    "Detector",
    "FRaCDetector",
    "GMMDetector",
    "IsolationForestDetector",
    "LOFDetector",
    "LongRulesDetector",
    "RULE_SETS",
    "TabularEncoder",
    "is_categorical",
]


def comparators(dataset: str, seed: int) -> dict[str, Detector]:
    """The baselines every detection experiment compares HIF with."""
    return {
        "IsolationForest": IsolationForestDetector(seed=seed),
        "LOF": LOFDetector(),
        "GMM": GMMDetector(seed=seed),
        "FRaC": FRaCDetector(seed=seed),
        "ALSO": ALSODetector(seed=seed),
        "Data-SUITE (uncertainty)": DataSuiteDetector("uncertainty", seed=seed),
        "Data-SUITE (inconsistency)": DataSuiteDetector("inconsistency", seed=seed),
        "Long et al. rules": LongRulesDetector.for_dataset(dataset),
    }
