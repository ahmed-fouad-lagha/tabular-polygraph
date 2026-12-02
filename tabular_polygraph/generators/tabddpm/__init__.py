"""TabDDPM (Kotelnikov et al., ICML 2023).

``generator``: ``TabDDPMGenerator`` (data handling, training loop, the
TabSyn configuration).  ``model``: the diffusion model, ported from the
reference implementation and checked against it
(``tests/generators/test_tabddpm_parity.py``).
"""

from .generator import TABSYN_CONFIG, TabDDPMGenerator

__all__ = ["TABSYN_CONFIG", "TabDDPMGenerator"]
