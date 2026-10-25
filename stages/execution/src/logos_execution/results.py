"""``results.md``: one table row per analysis, rendered by code from the judged rows."""

from __future__ import annotations

from logos_contract.artifacts.execution import ExecutionRun, JudgedRow


def _number(value: float | None) -> str:
    return "" if value is None else f"{value:.4g}"


def _estimate(row: JudgedRow) -> str:
    estimate = row.result.estimate
    if estimate is None:
        return ""
    interval = f"[{_number(estimate.ci_low)}, {_number(estimate.ci_high)}]"
    return f"{_number(estimate.value)} {interval}"


def render(run: ExecutionRun) -> str:
    lines = [
        "# Results",
        "",
        f"Seal: {run.seal_id or 'none'}. Rule: {run.rule}. "
        f"{'Confirmatory' if run.confirmatory else 'Not confirmatory'}. "
        f"Job attempts: {run.attempts}.",
        "",
        "| Analysis | Role | Family | Estimate [CI] | p | p adjusted | Verdict | Flags |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in run.rows:
        estimate = row.result.estimate
        lines.append(
            "| "
            + " | ".join(
                [
                    row.experiment_id,
                    row.role,
                    row.result.family.value,
                    _estimate(row),
                    _number(estimate.p_value if estimate else None),
                    _number(row.p_adjusted),
                    f"{row.verdict} ({row.reason})",
                    ", ".join(row.flags),
                ]
            )
            + " |"
        )
    if run.gaps:
        lines += ["", "## Gaps", "", *[f"- {gap}" for gap in run.gaps]]
    return "\n".join(lines) + "\n"
