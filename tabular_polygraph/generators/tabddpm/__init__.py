"""TabDDPM (Kotelnikov et al., ICML 2023).

``generator``: ``TabDDPMGenerator`` (data handling, training loop, the
default hyperparameters).  ``model``: the diffusion model, ported from the
reference implementation and checked against it
(``tests/generators/test_tabddpm_parity.py``).
"""

from .generator import DEFAULT_HYPERPARAMETERS, TabDDPMGenerator

__all__ = ["DEFAULT_HYPERPARAMETERS", "TabDDPMGenerator"]
