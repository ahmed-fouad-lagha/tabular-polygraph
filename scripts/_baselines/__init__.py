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
