from __future__ import annotations

from typing import Any

PLACEHOLDER = "\u2014"


def _pct(value: float | None) -> str:
    """Format a [0, 1] score as a percentage for display."""
    return PLACEHOLDER if value is None else f"{100 * value:6.2f}%"


def _bar(value: float, width: int = 20) -> str:
    filled = int(round(max(0.0, min(1.0, value)) * width))
    return "\u2588" * filled + "\u2591" * (width - filled)


class ConsoleFormatter:
    def __init__(self, width: int = 60):
        self.width = width

    def format(self, report: dict[str, Any]) -> str:
        lines = []
        s = report.get("summary", {})

        lines.append("=" * self.width)
        lines.append("  FIDELITY REPORT")
        lines.append("=" * self.width)
        lines.append(f"  Dataset type    : {report.get('dataset_type', PLACEHOLDER)}")
        lines.append(
            f"  Rows (real/syn) : {s.get('rows_real', '?')} / {s.get('rows_synthetic', '?')}"
        )
        lines.append("")
        lines.append("-" * self.width)
        lines.append(f"  Moment matching : {_pct(s.get('moment_matching_score'))}")
        lines.append(f"  KS complement   : {_pct(s.get('ks_complement'))}")
        lines.append(f"  TV complement   : {_pct(s.get('tv_complement'))}")
        lines.append(f"  Assoc. similar. : {_pct(s.get('association_similarity'))}")

        failed = s.get("failed_metrics") or []
        if failed:
            lines.append(
                f"  WARNING: metric(s) failed and report 0.0: {', '.join(failed)}"
            )

        ap = s.get("alpha_precision")
        br = s.get("beta_recall")
        au = s.get("authenticity")
        if ap is not None:
            lines.append(f"  Alpha-precision : {ap:>6.3f}")
            lines.append(f"  Beta-recall     : {br:>6.3f}")
            lines.append(f"  Authenticity    : {au:>6.3f}")
        hif = s.get("hif_score")
        if hif is not None:
            lines.append(f"  HIF pass rate   : {_pct(hif)}")
        lines.append("-" * self.width)
        lines.append("")

        sf = report.get("stylized_facts", {})
        lines.append("  Stylized facts:")
        if sf.get("applicable", True):
            lines.append(f"    Mean score  : {_pct(sf.get('mean_score'))}")
            lines.append(f"    Columns     : {sf.get('columns_tested', PLACEHOLDER)}")
        else:
            lines.append(f"    {sf.get('note', 'Not evaluated.')}")
        lines.append("")

        mm_cols = report.get("moment_matching", {}).get("column_scores", {})
        if mm_cols:
            lines.append("")
            lines.append("  Per-column moment matching scores:")
            for col, sc in mm_cols.items():
                lines.append(f"    {col:<26} {_bar(sc)}  {_pct(sc)}")

        ks_cols = report.get("distribution_fit", {}).get("column_scores", {})
        if ks_cols:
            lines.append("")
            lines.append("  Per-column KS complement:")
            for col, sc in ks_cols.items():
                lines.append(f"    {col:<26} {_bar(sc)}  {_pct(sc)}")

        ds = report.get("downstream")
        if ds:
            lines.append("")
            lines.append("  Downstream (TSTR):")
            if ds.get("status") == "skipped":
                lines.append(f"    Skipped: {ds.get('reason')}")
            elif ds.get("tstr_score") is not None:
                lines.append(f"    Target  : {ds.get('target_col')}")
                lines.append(
                    f"    Metric  : {ds.get('metric')} | TSTR {ds.get('tstr_score')} | TRR {ds.get('trr_score')}"
                )
                lines.append(f"    Ratio   : {ds.get('ratio')}")
                if not ds.get("leakage_free"):
                    lines.append(
                        "    Note    : tested on real rows the generator may have "
                        "seen; pass a real holdout for a leakage-free estimate"
                    )

        lg = report.get("logical", {})
        lines.append("")
        lines.append("  Logical:")
        if lg.get("error"):
            lines.append(f"    Status         : ERROR ({lg['error']})")
        else:
            lines.append(
                f"    Unified violation rate : {_pct(lg.get('violation_rate'))}"
            )
            lines.append(
                f"    NIC (Continuous) rate  : {_pct(lg.get('nic_violation_rate'))}"
            )
            lines.append(
                f"    Rule violation rate    : {_pct(lg.get('rule_violation_rate'))}"
            )
            lines.append(f"    Mean penalty           : {_pct(lg.get('mean_penalty'))}")
            lines.append(
                f"    Calibrated FRR target  : {lg.get('target_frr', PLACEHOLDER)}"
            )
            lines.append(
                f"    Violations found       : {lg.get('num_violations', PLACEHOLDER)} (rules mined: {lg.get('num_rules_mined', PLACEHOLDER)})"
            )

            top_rules = lg.get("top_violated_rules", [])
            if top_rules:
                lines.append("    Top violated rules:")
                for rule in top_rules[:5]:
                    ant = rule.get("antecedent_repr") or (
                        f"{rule.get('antecedent_feature')}={rule.get('antecedent_value')}"
                        if rule.get("antecedent_feature") is not None
                        else "(unknown antecedent)"
                    )
                    lines.append(
                        f"      IF {ant} "
                        f"THEN {rule.get('consequent_feature')}={rule.get('consequent_value')} "
                        f"| conf={rule.get('confidence')} lift={rule.get('lift', PLACEHOLDER)} "
                        f"support={rule.get('support')} violations={rule.get('violation_count')}"
                    )

            examples = lg.get("violation_examples", [])
            if examples:
                lines.append("    Example violating rows:")
                for ex in examples[:5]:
                    lines.append(
                        f"      row={ex.get('row_index')} | {ex.get('antecedent')} | "
                        f"expected {ex.get('expected')} | actual {ex.get('actual')}"
                    )

        lines.append("")
        lines.append(f"  Computed in {s.get('elapsed_seconds', '?')}s")
        lines.append("=" * self.width)

        return "\n".join(lines)
