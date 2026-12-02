from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, get_args

__all__ = [
    "HIFConfig",
    "FidelityConfig",
]

# ── Fidelity metric defaults ─────────────────────────────────────────────────

DEFAULT_MOMENT_WEIGHTS: tuple[float, float, float, float] = (0.40, 0.35, 0.15, 0.10)
DEFAULT_MOMENT_EPS: float = 1e-8
DEFAULT_MOMENT_MIN_SAMPLES: int = 10
DEFAULT_KS_MIN_SAMPLES: int = 10
DEFAULT_TVD_MIN_SAMPLES: int = 1
DEFAULT_JOINT_MIN_COLS: int = 2
DEFAULT_ALPHA_BETA_N_STEPS: int = 30
DEFAULT_ALPHA_BETA_MAX_ROWS: int = 10000
DEFAULT_ALPHA_BETA_MIN_ROWS: int = 10
DEFAULT_STYLIZED_MIN_SAMPLES: int = 50
DEFAULT_STYLIZED_TAIL_PERCENTILES: tuple[int, int] = (99, 50)
DEFAULT_STYLIZED_CONCENTRATION_TOP: float = 0.05
DEFAULT_DOWNSTREAM_TEST_FRAC: float = 0.3
DEFAULT_DOWNSTREAM_N_ESTIMATORS: int = 100
DEFAULT_DOWNSTREAM_CLASS_THRESHOLD: int = 10
DEFAULT_NIC_LATENT_DIM_CAP: int = 32
DEFAULT_NIC_Z_PERCENTILE: int = 95
DEFAULT_NIC_GAMMA_PERCENTILE: int = 98
DEFAULT_NIC_COLLAPSE_THRESHOLD: float = 0.1
DEFAULT_NIC_COLLAPSE_PENALTY: float = 0.6
DEFAULT_NIC_MAX_ITER: int = 100
DEFAULT_NIC_MAX_DEPTH: int = 5
DEFAULT_NIC_LEARNING_RATE: float = 0.1
DEFAULT_NIC_L2_REGULARIZATION: float = 1.0
DEFAULT_LSE_N_ESTIMATORS_DISCOVERY: int = 25
DEFAULT_LSE_MAX_DEPTH_DISCOVERY: int = 8
DEFAULT_LSE_MAX_FEATURES_DISCOVERY: str = "sqrt"
DEFAULT_LSE_MAX_FEATURES_TRAIN: str = "log2"
DEFAULT_LSE_CONFIDENCE_FLOOR: float = 0.01
DEFAULT_LSE_MIN_SAMPLES_LEAF: int = 5
DEFAULT_LSE_CV_SPLITS: int = 5
DEFAULT_LSE_HIGH_CARDINALITY_CAP: int = 50
DEFAULT_RULE_QUANTIZATION_BINS: int = 10
DEFAULT_RULE_MAX_CANDIDATES: int = 10000
DEFAULT_RULE_MAX_EXAMPLES: int = 20
DEFAULT_RULE_MIN_CONFIDENCE: float = 0.95
DEFAULT_RULE_MIN_SUPPORT: float = 0.005
DEFAULT_RULE_MAX_RULES: int = 25
DEFAULT_RULE_MIN_LIFT: float = 1.0
DEFAULT_RULE_MAX_ANTECEDENTS: int = 2
DEFAULT_HIF_EPOCHS: int = 10
DEFAULT_HIF_HUBS: int = 5
DEFAULT_HIF_DEPTH: int = 12
DEFAULT_HIF_CONFIDENCE_PERCENTILE: float = 5.0

# ── HIF modes ────────────────────────────────────────────────────────────────

Aggregation = Literal["geometric", "arithmetic", "harmonic", "product", "min", "vote"]
AblationMode = Literal[
    "full", "lse_only", "nic_only", "rules_only", "lse_nic", "lse_rules", "nic_rules"
]
RulePenalty = Literal["surprise", "veto"]

HIF_AGGREGATIONS: tuple[str, ...] = get_args(Aggregation)
HIF_ABLATION_MODES: tuple[str, ...] = get_args(AblationMode)

DEFAULT_HIF_ABLATION_MODE: AblationMode = "full"
DEFAULT_HIF_AGGREGATION: Aggregation = "geometric"
DEFAULT_HIF_CALIBRATION_FRACTION: float = 0.2
DEFAULT_HIF_TARGET_FRR: float = 0.05
DEFAULT_LSE_MIN_HUB_GAIN: float = 0.01  # min normalised gain over majority
DEFAULT_RULE_PENALTY: RulePenalty = "surprise"
# Share of the fitting rows reserved to estimate rule confidence out of sample
# (rules are mined on the rest).  Never the calibration rows: reusing those
# would break the exchangeability behind the false-rejection guarantee.
DEFAULT_RULE_HOLDOUT_FRACTION: float = 0.25


def _check_choice(owner: str, name: str, value: Any, literal: Any) -> None:
    allowed = get_args(literal)
    if value not in allowed:
        raise ValueError(f"{owner}.{name}={value!r}; expected one of {allowed}")


DEFAULT_FIDELITY_RANDOM_STATE: int = 42
DEFAULT_FIDELITY_DATASET_TYPE: str = "cross_sectional"
DEFAULT_FIDELITY_PARALLEL: bool = False
DEFAULT_FIDELITY_MAX_WORKERS: int = 4
DEFAULT_FIDELITY_INCLUDE_DOWNSTREAM: bool = True
DEFAULT_FIDELITY_VERBOSE: bool = False
DEFAULT_PRIVACY_HOLDOUT_FRAC: float = 0.2
DEFAULT_PRIVACY_N_ATTACKS: int = 300
DEFAULT_PRIVACY_N_SAMPLE: int = 200
DEFAULT_PRIVACY_SYN_MULTIPLIER: int = 5
DEFAULT_PRIVACY_BATCH: int = 100
DEFAULT_PRIVACY_SEED: int = 42
DEFAULT_PRIVACY_QUASI_ID_MAX: int = 8
DEFAULT_PRIVACY_MIN_DATA: int = 20
DEFAULT_PRIVACY_SINGLING_OUT_N_ATTACKS: int = 500
DEFAULT_PRIVACY_LINKABILITY_BASELINE: float = 0.5


# ── Config dataclasses ───────────────────────────────────────────────────────


@dataclass
class NICConfig:
    latent_dim_cap: int = DEFAULT_NIC_LATENT_DIM_CAP
    z_percentile: int = DEFAULT_NIC_Z_PERCENTILE
    gamma_percentile: int = DEFAULT_NIC_GAMMA_PERCENTILE
    collapse_threshold: float = DEFAULT_NIC_COLLAPSE_THRESHOLD
    collapse_penalty: float = DEFAULT_NIC_COLLAPSE_PENALTY
    max_iter: int = DEFAULT_NIC_MAX_ITER
    max_depth: int = DEFAULT_NIC_MAX_DEPTH
    learning_rate: float = DEFAULT_NIC_LEARNING_RATE
    l2_regularization: float = DEFAULT_NIC_L2_REGULARIZATION


@dataclass
class LSEConfig:
    n_estimators_discovery: int = DEFAULT_LSE_N_ESTIMATORS_DISCOVERY
    max_depth_discovery: int = DEFAULT_LSE_MAX_DEPTH_DISCOVERY
    max_features_discovery: str = DEFAULT_LSE_MAX_FEATURES_DISCOVERY
    max_features_train: str = DEFAULT_LSE_MAX_FEATURES_TRAIN
    confidence_floor: float = DEFAULT_LSE_CONFIDENCE_FLOOR
    min_samples_leaf: int = DEFAULT_LSE_MIN_SAMPLES_LEAF
    cv_splits: int = DEFAULT_LSE_CV_SPLITS
    high_cardinality_cap: int = DEFAULT_LSE_HIGH_CARDINALITY_CAP
    min_hub_gain: float = DEFAULT_LSE_MIN_HUB_GAIN


@dataclass
class RulesConfig:
    quantization_bins: int = DEFAULT_RULE_QUANTIZATION_BINS
    max_candidates: int = DEFAULT_RULE_MAX_CANDIDATES
    max_examples: int = DEFAULT_RULE_MAX_EXAMPLES
    min_confidence: float = DEFAULT_RULE_MIN_CONFIDENCE
    min_support: float = DEFAULT_RULE_MIN_SUPPORT
    max_rules: int = DEFAULT_RULE_MAX_RULES
    min_lift: float = DEFAULT_RULE_MIN_LIFT
    max_antecedents: int = DEFAULT_RULE_MAX_ANTECEDENTS
    penalty: RulePenalty = DEFAULT_RULE_PENALTY
    holdout_fraction: float = DEFAULT_RULE_HOLDOUT_FRACTION

    def __post_init__(self) -> None:
        _check_choice("RulesConfig", "penalty", self.penalty, RulePenalty)
        if not 0.0 <= self.holdout_fraction < 1.0:
            raise ValueError(
                f"RulesConfig.holdout_fraction={self.holdout_fraction}; need 0 <= x < 1"
            )


@dataclass
class HIFConfig:
    """Hybrid Integrity Framework settings.

    ``calibration_fraction`` of the real data is held out (unless explicit
    calibration data is supplied) and the flag threshold is set so that
    ``target_frr`` of those genuine rows are rejected.
    """

    epochs: int = DEFAULT_HIF_EPOCHS
    hubs: int = DEFAULT_HIF_HUBS
    depth: int = DEFAULT_HIF_DEPTH
    confidence_percentile: float = DEFAULT_HIF_CONFIDENCE_PERCENTILE
    ablation_mode: AblationMode = DEFAULT_HIF_ABLATION_MODE
    aggregation: Aggregation = DEFAULT_HIF_AGGREGATION
    verbose: bool = False
    progress_callback: Any | None = None
    random_state: int = DEFAULT_FIDELITY_RANDOM_STATE
    calibration_fraction: float = DEFAULT_HIF_CALIBRATION_FRACTION
    target_frr: float = DEFAULT_HIF_TARGET_FRR

    nic: NICConfig = field(default_factory=NICConfig)
    lse: LSEConfig = field(default_factory=LSEConfig)
    rules: RulesConfig = field(default_factory=RulesConfig)

    def __post_init__(self) -> None:
        _check_choice("HIFConfig", "aggregation", self.aggregation, Aggregation)
        _check_choice("HIFConfig", "ablation_mode", self.ablation_mode, AblationMode)
        if not 0.0 < self.target_frr < 1.0:
            raise ValueError(f"HIFConfig.target_frr={self.target_frr}; need 0 < x < 1")
        if not 0.0 <= self.calibration_fraction < 1.0:
            raise ValueError(
                f"HIFConfig.calibration_fraction={self.calibration_fraction}; "
                "need 0 <= x < 1"
            )


@dataclass
class FidelityConfig:
    columns: list[str] | None = None
    target_col: str | None = None
    include_downstream: bool = DEFAULT_FIDELITY_INCLUDE_DOWNSTREAM
    random_state: int = DEFAULT_FIDELITY_RANDOM_STATE
    dataset_type: str = DEFAULT_FIDELITY_DATASET_TYPE
    verbose: bool = DEFAULT_FIDELITY_VERBOSE
    progress_callback: Any | None = None

    parallel: bool = DEFAULT_FIDELITY_PARALLEL
    max_workers: int = DEFAULT_FIDELITY_MAX_WORKERS

    hif: HIFConfig = field(default_factory=HIFConfig)
