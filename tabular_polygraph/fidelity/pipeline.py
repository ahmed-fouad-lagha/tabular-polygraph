from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable

import pandas as pd

from tabular_polygraph._config import (
    FidelityConfig,
    HIFConfig,
)
from tabular_polygraph._types import (
    CoverageScore,
    DownstreamScore,
    FidelityReport,
    JointScore,
    LogicalScore,
    Metric,
    PerColumnScore,
    StylizedFactsScore,
    Summary,
)
from tabular_polygraph._utils import (
    DEFAULT_DROP_LIST,
    align_to_reference,
    categorical_columns,
    categorical_text,
    numeric_columns,
)

from . import metrics as _metrics
from .console import ConsoleFormatter

logger = logging.getLogger(__name__)


def _shared_columns(
    real: pd.DataFrame, synthetic: pd.DataFrame, columns: list[str] | None
) -> list[str]:
    if columns:
        for name, frame in (("real", real), ("synthetic", synthetic)):
            missing = [c for c in columns if c not in frame.columns]
            if missing:
                raise ValueError(f"{name} data lacks requested column(s) {missing}")
        return list(columns)
    drop_lower = {s.lower() for s in DEFAULT_DROP_LIST}
    return [
        c
        for c in real.columns
        if c in synthetic.columns and c.lower() not in drop_lower
    ]


def _resolve_columns(real: pd.DataFrame, column_types: set[str]) -> list[str]:
    result: list[str] = []
    if "numeric" in column_types or "all" in column_types:
        result.extend(numeric_columns(real))
    if "categorical" in column_types or "all" in column_types:
        result.extend(c for c in categorical_columns(real) if c not in result)
    return result


# Metric name -> report section.
_SECTION_OF: dict[str, str] = {
    "moment_matching": "moment_matching",
    "ks_complement": "distribution_fit",
    "tv_complement": "categorical_fit",
    "association_similarity": "joint",
    "alpha_beta": "coverage",
    "stylized_facts": "stylized_facts",
    "downstream": "downstream",
    "hif": "logical",
}


def _build_summary(report: FidelityReport) -> Summary:
    mm = report.moment_matching
    ks = report.distribution_fit
    tv = report.categorical_fit
    jt = report.joint
    cv = report.coverage
    lg = report.logical
    sf = report.stylized_facts
    ds = report.downstream

    stylized_mean = sf.mean_score if sf else None
    tstr_ratio = ds.ratio if ds else None

    return Summary(
        moment_matching_score=mm.mean if mm else 0.0,
        ks_complement=ks.mean if ks else 0.0,
        tv_complement=tv.mean if tv else 0.0,
        association_similarity=jt.association_similarity if jt else 0.0,
        alpha_precision=cv.alpha_precision if cv else None,
        beta_recall=cv.beta_recall if cv else None,
        authenticity=cv.authenticity if cv else None,
        hif_score=lg.hif_score if lg and lg.error is None else None,
        stylized_facts_score=stylized_mean,
        tstr_ratio=tstr_ratio,
        rows_real=0,
        rows_synthetic=0,
        elapsed_seconds=0.0,
    )


_SCORE_HANDLERS: dict[str, Callable[[FidelityReport, dict], None]] = {}


def _per_col(report: FidelityReport, result: dict) -> None:
    cols = result.get("column_scores", {})
    report.distribution_fit = PerColumnScore(
        columns=cols, mean=result.get("mean_score", 0.0)
    )


def _moment_matching(report: FidelityReport, result: dict) -> None:
    cols = result.get("column_scores", {})
    report.moment_matching = PerColumnScore(
        columns=cols, mean=result.get("mean_score", 0.0)
    )


def _categorical_fit(report: FidelityReport, result: dict) -> None:
    cols = result.get("column_scores", {})
    report.categorical_fit = PerColumnScore(
        columns=cols, mean=result.get("mean_score", 0.0)
    )


def _joint(report: FidelityReport, result: dict) -> None:
    report.joint = JointScore(
        association_similarity=result.get("association_similarity", 0.0),
        pairwise_deltas=result.get("pairwise_deltas", {}),
    )


def _coverage(report: FidelityReport, result: dict) -> None:
    report.coverage = CoverageScore(
        alpha_precision=result.get("alpha_precision"),
        beta_recall=result.get("beta_recall"),
        authenticity=result.get("authenticity"),
    )


def _stylized_facts(report: FidelityReport, result: dict) -> None:
    report.stylized_facts = StylizedFactsScore(
        per_column=result.get("per_column", {}),
        correlation_rank_agreement=result.get("correlation_rank_agreement"),
        mean_score=result.get("mean_score"),
        columns_tested=result.get("columns_tested", 0),
        applicable=result.get("applicable", True),
    )


def _downstream(report: FidelityReport, result: dict) -> None:
    if "error" in result:
        report.downstream = DownstreamScore(status="skipped", reason=result["error"])
    else:
        report.downstream = DownstreamScore(
            target_col=result.get("target_col", ""),
            metric=result.get("metric", ""),
            task=result.get("task", ""),
            tstr_score=result.get("tstr_score", 0.0),
            trr_score=result.get("trr_score", 0.0),
            ratio=result.get("ratio", 0.0),
            leakage_free=result.get("leakage_free", False),
        )


def _logical(report: FidelityReport, result: dict) -> None:
    if "error" in result:
        report.logical = LogicalScore(error=result["error"])
    else:
        report.logical = LogicalScore(
            hif_score=result.get("hif_score", 0.0),
            violation_rate=result.get("violation_rate", 0.0),
            mean_penalty=result.get("mean_penalty", 0.0),
            num_violations=result.get("num_violations", 0),
            validity_threshold=result.get("validity_threshold"),
            target_frr=result.get("target_frr"),
            nic_violation_rate=result.get("nic_violation_rate", 0.0),
            lse_violation_rate=result.get("lse_violation_rate", 0.0),
            rule_violation_rate=result.get("rule_violation_rate", 0.0),
            num_rule_violations=result.get("num_rule_violations", 0),
            num_rules_mined=result.get("num_rules_mined", 0),
            columns_used=result.get("columns_used", []),
            top_violated_rules=result.get("top_violated_rules", []),
            violation_examples=result.get("violation_examples", []),
        )


_SCORE_HANDLERS = {
    "moment_matching": _moment_matching,
    "distribution_fit": _per_col,
    "categorical_fit": _categorical_fit,
    "joint": _joint,
    "coverage": _coverage,
    "stylized_facts": _stylized_facts,
    "downstream": _downstream,
    "logical": _logical,
}


def fidelity_report(
    real: pd.DataFrame,
    synthetic: pd.DataFrame,
    dataset_type: str = "cross_sectional",
    target_col: str | None = None,
    include_downstream: bool = True,
    columns: list[str] | None = None,
    rule_min_confidence: float | None = None,
    rule_min_support: float | None = None,
    rule_max_rules: int | None = None,
    rule_min_lift: float | None = None,
    rule_max_antecedents: int | None = None,
    hif_epochs: int | None = None,
    hif_hubs: int | None = None,
    hif_depth: int | None = None,
    random_state: int | None = None,
    verbose: bool = False,
    progress_callback: Any | None = None,
    hif_target_frr: float | None = None,
    hif_config: HIFConfig | None = None,
    real_holdout: pd.DataFrame | None = None,
) -> dict:
    """Run the fidelity pipeline.

    HIF uses ``hif_config`` (default ``HIFConfig()``); ``hif_*``/``rule_*``
    arguments and ``random_state`` override it when not ``None``.
    """
    from tabular_polygraph.fidelity.hif.orchestrator import build_hif_config

    hif = build_hif_config(
        hif_config,
        hif_epochs=hif_epochs,
        hif_hubs=hif_hubs,
        hif_depth=hif_depth,
        random_state=random_state,
        target_frr=hif_target_frr,
        rule_min_confidence=rule_min_confidence,
        rule_min_support=rule_min_support,
        rule_max_rules=rule_max_rules,
        rule_min_lift=rule_min_lift,
        rule_max_antecedents=rule_max_antecedents,
    )
    config = FidelityConfig(
        columns=columns,
        target_col=target_col,
        include_downstream=include_downstream,
        random_state=hif.random_state,
        dataset_type=dataset_type,
        verbose=verbose,
        progress_callback=progress_callback,
        hif=hif,
    )

    pipeline = FidelityPipeline(config)
    report = pipeline.run(real, synthetic, real_holdout=real_holdout)
    report_dict = report.to_dict()

    return report_dict


def format_report(report: dict, width: int = 60) -> str:
    return ConsoleFormatter(width=width).format(report)


class FidelityPipeline:
    def __init__(self, config: FidelityConfig | None = None):
        self.config = config or FidelityConfig()
        self._metric_failures: list[str] = []

    def run(
        self,
        real: pd.DataFrame,
        synthetic: pd.DataFrame,
        real_holdout: pd.DataFrame | None = None,
    ) -> FidelityReport:
        """Compute all metrics.  ``real_holdout`` (real rows the generator did
        not see) makes the downstream TSTR estimate leakage-free."""
        t0 = time.time()
        self._metric_failures = []
        cols = _shared_columns(real, synthetic, self.config.columns)
        # Compare like with like: categorical values as text in both frames
        # (e.g. integer categories), codes "06" vs 6 after a CSV round trip.
        real = categorical_text(real[cols])
        syn = align_to_reference(real, synthetic[cols])
        if real_holdout is not None:
            missing = [c for c in cols if c not in real_holdout.columns]
            if missing:
                raise ValueError(
                    f"real_holdout lacks evaluated column(s) {missing}; it must "
                    "have the same columns as the real data."
                )
            real_holdout = align_to_reference(real, real_holdout[cols])

        report = FidelityReport(
            dataset_type=self.config.dataset_type,
            columns_evaluated=cols,
        )

        metric_instances: list[Metric] = []
        metric_targets: dict[str, list[str]] = {}

        for name in _metrics.list_metrics():
            if name == "downstream" and not self.config.include_downstream:
                continue
            cls = _metrics.get_metric_cls(name)
            if name == "downstream":
                inst = cls(  # type: ignore[call-arg]
                    target_col=self.config.target_col,
                    random_state=self.config.random_state,
                    real_holdout=real_holdout,
                )
            elif name == "hif":
                if (
                    self.config.progress_callback is not None
                    and self.config.hif.progress_callback is None
                ):
                    self.config.hif.progress_callback = self.config.progress_callback
                inst = cls(config=self.config.hif)  # type: ignore[call-arg]
            elif name == "alpha_beta":
                inst = cls(random_state=self.config.random_state)  # type: ignore[call-arg]
            else:
                inst = cls()

            err = inst.validate(real, syn)
            if err is not None:
                logger.debug("Skipping metric '%s': %s", name, err)
                continue

            mcols = _resolve_columns(real, inst.required_column_types())
            if not mcols:
                logger.debug("Skipping metric '%s': no matching columns", name)
                continue

            metric_instances.append(inst)
            metric_targets[name] = mcols

        if self.config.parallel and len(metric_instances) > 1:
            self._run_parallel(real, syn, metric_instances, metric_targets, report)
        else:
            self._run_sequential(real, syn, metric_instances, metric_targets, report)

        report.summary = _build_summary(report)
        report.summary.rows_real = len(real)
        report.summary.rows_synthetic = len(syn)
        report.summary.elapsed_seconds = round(time.time() - t0, 3)
        report.summary.failed_metrics = list(self._metric_failures)

        return report

    def _run_sequential(
        self,
        real: pd.DataFrame,
        syn: pd.DataFrame,
        metrics: list[Metric],
        targets: dict[str, list[str]],
        report: FidelityReport,
    ) -> None:
        for inst in metrics:
            try:
                inst.fit(real, targets[inst.name])
                result = inst.compute(real, syn, targets[inst.name])
                self._assign_result(report, inst.name, result)
            except Exception as e:
                logger.warning("Metric '%s' failed: %s", inst.name, e)
                self._metric_failures.append(inst.name)

    def _run_parallel(
        self,
        real: pd.DataFrame,
        syn: pd.DataFrame,
        metrics: list[Metric],
        targets: dict[str, list[str]],
        report: FidelityReport,
    ) -> None:
        with ThreadPoolExecutor(max_workers=self.config.max_workers) as ex:
            # Submit fit tasks with independent copies per metric
            fit_futures = {
                ex.submit(inst.fit, real.copy(), targets[inst.name]): inst
                for inst in metrics
            }
            failed_fit: set[str] = set()
            for fut in as_completed(fit_futures):
                inst = fit_futures[fut]
                try:
                    fut.result()
                except Exception as e:
                    logger.warning("Metric '%s'.fit() failed: %s", inst.name, e)
                    failed_fit.add(inst.name)
                    self._metric_failures.append(inst.name)

            # Submit compute tasks with independent copies per metric
            compute_futures = {}
            for inst in metrics:
                if inst.name in failed_fit:
                    continue

                # wrap to satisfy executor typing (compute returns dict, submit expects None)
                def _compute_wrapper(inst=inst, r=real, s=syn, t=targets[inst.name]):
                    return inst.compute(r, s, t)

                fut = ex.submit(_compute_wrapper)
                compute_futures[fut] = inst

            for fut in as_completed(compute_futures):
                inst = compute_futures[fut]
                try:
                    result = fut.result()
                    if result is not None:
                        self._assign_result(report, inst.name, result)
                except Exception as e:
                    logger.warning("Metric '%s'.compute() failed: %s", inst.name, e)
                    self._metric_failures.append(inst.name)

    def _assign_result(
        self, report: FidelityReport, metric_name: str, result: dict
    ) -> None:
        section = _SECTION_OF.get(metric_name)
        if section is None:
            return
        handler = _SCORE_HANDLERS.get(section)
        if handler is not None:
            handler(report, result)
