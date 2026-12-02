"""Row-level baselines compared with HIF, all calibrated the same way.

See ``base.py`` for the interface and the shared split-conformal calibration.
"""

from .base import CalibratedDetector, Detector, TabularEncoder, is_categorical
from .datasuite import DataSuiteDetector
from .density import GMMDetector, IsolationForestDetector, LOFDetector
from .frac import FRaCDetector

__all__ = [
    "CalibratedDetector",
    "DataSuiteDetector",
    "Detector",
    "FRaCDetector",
    "GMMDetector",
    "IsolationForestDetector",
    "LOFDetector",
    "TabularEncoder",
    "is_categorical",
]
