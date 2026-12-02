"""Seed policy (see N_SEEDS / N_SEEDS_PAIRED in scripts/_exp_utils.py): every
experiment whose downstream-utility differences are tested pairwise across
seeds defaults to N_SEEDS_PAIRED; descriptive experiments default to N_SEEDS."""

import re
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
PAIRED = ("03", "06", "10", "19", "20", "21", "22")
DESCRIPTIVE = ("02", "05", "07", "09", "17", "18")


def _seed_default(path: Path) -> str:
    match = re.search(r'"--seeds",.*?default=([^\n]+)', path.read_text(), re.DOTALL)
    assert match, f"{path.name}: no --seeds argument"
    return match.group(1)


@pytest.mark.parametrize(
    "prefix,constant",
    [(p, "N_SEEDS_PAIRED") for p in PAIRED] + [(p, "N_SEEDS") for p in DESCRIPTIVE],
)
def test_seed_defaults_follow_the_policy(prefix, constant):
    for path in sorted(SCRIPTS.glob(f"{prefix}_*.py")):
        if '"--seeds"' not in path.read_text():
            continue
        default = _seed_default(path)
        assert re.search(rf"\b{constant}\b", default), (path.name, default)


def test_wilcoxon_rationale_holds():
    """The reason for N_SEEDS_PAIRED: n = 5 cannot reach p < 0.0625."""
    from scipy.stats import wilcoxon

    assert wilcoxon([1, 2, 3, 4, 5]).pvalue == pytest.approx(0.0625)
    assert wilcoxon(list(range(1, 11))).pvalue < 0.01
