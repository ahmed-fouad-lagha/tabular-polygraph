from __future__ import annotations

from dataclasses import dataclass, field, replace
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
DEFAULT_HIF_VIOLATION_THRESHOLD: float = 0.5
DEFAULT_HIF_COMPONENT_FLOOR: float = 1e-4

# ── HIF mode types (v2 revision) ─────────────────────────────────────────────
# ``HIFConfig.legacy()`` restores the originally submitted (v1) behaviour; the
# v1 value of each mode is noted alongside.

Calibration = Literal["conformal", "none"]  # v1: "none"
Aggregation = Literal["geometric", "arithmetic", "harmonic", "product", "min", "vote"]
AblationMode = Literal[
    "full", "lse_only", "nic_only", "rules_only", "lse_nic", "lse_rules", "nic_rules"
]
HubRanking = Literal["gain", "accuracy"]  # v1: "accuracy"
NICContext = Literal["all", "categorical"]  # v1: "categorical"
NICTargets = Literal["all_numeric", "non_hub"]  # v1: "non_hub"
RulePenalty = Literal["surprise", "veto"]  # v1: "veto"

HIF_AGGREGATIONS: tuple[str, ...] = get_args(Aggregation)
HIF_ABLATION_MODES: tuple[str, ...] = get_args(AblationMode)

DEFAULT_HIF_ABLATION_MODE: AblationMode = "full"
DEFAULT_HIF_AGGREGATION: Aggregation = "geometric"
DEFAULT_HIF_CALIBRATION: Calibration = "conformal"
DEFAULT_HIF_CALIBRATION_FRACTION: float = 0.2
DEFAULT_HIF_TARGET_FRR: float = 0.05
DEFAULT_LSE_HUB_RANKING: HubRanking = "gain"
DEFAULT_LSE_MIN_HUB_GAIN: float = 0.01  # min normalised gain over majority
DEFAULT_NIC_CONTEXT: NICContext = "all"
DEFAULT_NIC_TARGETS: NICTargets = "all_numeric"
DEFAULT_RULE_PENALTY: RulePenalty = "surprise"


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
    context: NICContext = DEFAULT_NIC_CONTEXT
    targets: NICTargets = DEFAULT_NIC_TARGETS

    def __post_init__(self) -> None:
        _check_choice("NICConfig", "context", self.context, NICContext)
        _check_choice("NICConfig", "targets", self.targets, NICTargets)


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
    hub_ranking: HubRanking = DEFAULT_LSE_HUB_RANKING
    min_hub_gain: float = DEFAULT_LSE_MIN_HUB_GAIN

    def __post_init__(self) -> None:
        _check_choice("LSEConfig", "hub_ranking", self.hub_ranking, HubRanking)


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

    def __post_init__(self) -> None:
        _check_choice("RulesConfig", "penalty", self.penalty, RulePenalty)


@dataclass
class HIFConfig:
    epochs: int = DEFAULT_HIF_EPOCHS
    hubs: int = DEFAULT_HIF_HUBS
    depth: int = DEFAULT_HIF_DEPTH
    confidence_percentile: float = DEFAULT_HIF_CONFIDENCE_PERCENTILE
    violation_threshold: float = DEFAULT_HIF_VIOLATION_THRESHOLD
    component_floor: float = DEFAULT_HIF_COMPONENT_FLOOR
    ablation_mode: AblationMode = DEFAULT_HIF_ABLATION_MODE
    aggregation: Aggregation = DEFAULT_HIF_AGGREGATION
    verbose: bool = False
    progress_callback: Any | None = None
    random_state: int = DEFAULT_FIDELITY_RANDOM_STATE
    calibration: Calibration = DEFAULT_HIF_CALIBRATION
    calibration_fraction: float = DEFAULT_HIF_CALIBRATION_FRACTION
    target_frr: float = DEFAULT_HIF_TARGET_FRR

    nic: NICConfig = field(default_factory=NICConfig)
    lse: LSEConfig = field(default_factory=LSEConfig)
    rules: RulesConfig = field(default_factory=RulesConfig)

    def __post_init__(self) -> None:
        _check_choice("HIFConfig", "calibration", self.calibration, Calibration)
        _check_choice("HIFConfig", "aggregation", self.aggregation, Aggregation)
        _check_choice("HIFConfig", "ablation_mode", self.ablation_mode, AblationMode)
        if not 0.0 < self.target_frr < 1.0:
            raise ValueError(f"HIFConfig.target_frr={self.target_frr}; need 0 < x < 1")
        if not 0.0 <= self.calibration_fraction < 1.0:
            raise ValueError(
                f"HIFConfig.calibration_fraction={self.calibration_fraction}; "
                "need 0 <= x < 1"
            )
        if self.calibration == "none" and self.aggregation not in (
            "geometric",
            "arithmetic",
        ):
            raise ValueError(
                "calibration='none' (v1) supports only geometric/arithmetic aggregation"
            )

    @property
    def is_legacy(self) -> bool:
        return self.calibration == "none"

    @classmethod
    def legacy(cls, **overrides: Any) -> HIFConfig:
        """Configuration reproducing the originally submitted (v1) HIF.

        Raw-accuracy hub ranking, categorical-only NIC context on non-hub
        targets, hard rule vetoes, no held-out calibration and a fixed 0.5
        penalty threshold.  ``overrides`` replace top-level fields.
        """
        base = cls(
            calibration="none",
            nic=NICConfig(context="categorical", targets="non_hub"),
            lse=LSEConfig(hub_ranking="accuracy"),
            rules=RulesConfig(penalty="veto"),
        )
        return replace(base, **overrides)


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
