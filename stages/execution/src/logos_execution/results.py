"""``results.md``: one table row per analysis, rendered by code from the judged rows."""

from __future__ import annotations

from logos_contract import Grade
from logos_contract.artifacts.dataset import SurveyDesign
from logos_contract.artifacts.execution import ExecutionRun, JudgedRow


def _number(value: float | None) -> str:
    return "" if value is None else f"{value:.4g}"


def _estimate(row: JudgedRow) -> str:
    estimate = row.result.estimate
    if estimate is None:
        return ""
    interval = f"[{_number(estimate.ci_low)}, {_number(estimate.ci_high)}]"
    return f"{_number(estimate.value)} {interval}"


def _verdict(row: JudgedRow) -> str:
    """The verdict and its code; a row the runner could not compute also names the runner's
    reason."""
    why = row.reason
    if row.result.status == "not_computed" and row.result.reason is not None:
        why = f"{why}: {row.result.reason}"
    return f"{row.verdict} ({why})"


def _sampling(run: ExecutionRun, design: SurveyDesign | None) -> str:
    if run.sampling != "survey" or design is None:
        return "Sampling: simple random sample assumed; the data card records no survey design."
    named = [
        f"{label} {name}"
        for label, name in (
            ("weight", design.weight),
            ("cluster", design.cluster),
            ("strata", design.strata),
        )
        if name is not None
    ]
    return (
        f"Sampling: survey design ({', '.join(named)}); estimates and intervals follow the design."
    )


def render(
    run: ExecutionRun, design: SurveyDesign | None = None, grades: dict[str, Grade] | None = None
) -> str:
    """The results table; ``design`` is the survey design of the data card, if it records one and
    ``grades`` maps an experiment id to the grade of its evidence record."""
    grades = grades or {}
    lines = [
        "# Results",
        "",
        f"Seal: {run.seal_id or 'none'}. Rule: {run.rule}. "
        f"{'Confirmatory' if run.confirmatory else 'Not confirmatory'}. "
        f"Job attempts: {run.attempts}.",
        "",
        _sampling(run, design),
        "",
        "| Analysis | Role | Family | Estimate [CI] | p | p adjusted | Verdict | Flags | Grade |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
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
                    _verdict(row),
                    ", ".join(row.flags),
                    grades.get(row.experiment_id, ""),
                ]
            )
            + " |"
        )
    if run.gaps:
        lines += ["", "## Gaps", "", *[f"- {gap}" for gap in run.gaps]]
    return "\n".join(lines) + "\n"
