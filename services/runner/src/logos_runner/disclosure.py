"""The disclosure level of a local dataset, applied to a result after the firewall and before it
is posted. A file the Platform holds is never changed: the runner calls this only for a local one.

``standard`` shows the first and 99th percentile in place of the minimum and the maximum, because
one row alone is the extreme. ``strict`` rounds every count to 10, rounds mean and sd to two
significant figures and shows no minimum, quantile or maximum.

A ``table`` job's answers lose the earliest and latest year at both levels; at ``strict`` every
count is rounded to 10 and every share to two decimals. A count between 1 and ``min_cell - 1``
still shows at ``standard``."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from logos_contract import Disclosure, JobRequest, JobResult
from logos_contract.artifacts import Summary, Variable
from logos_contract.jobs import Estimate, ProfileResult, Recomputed, RowResult

if TYPE_CHECKING:
    from logos_runner.profile import Tails

TOP_CODED = "top_coded"
_ROUND_TO = 10
STRICT_GAPS = (
    "Strict disclosure: counts are rounded to 10, so minimum detectable effects and group sizes "
    "are approximate.",
    "Strict disclosure: no minimum, maximum or quantile is shared; a synthetic copy of the data "
    "draws from a normal distribution with the mean and sd.",
    "Strict disclosure: quantile thresholds are not available to hypotheses.",
)


def round_count(n: int) -> int:
    """The nearest multiple of 10, halves up, so a count of 5 or more never shows as 0."""
    return (n + _ROUND_TO // 2) // _ROUND_TO * _ROUND_TO


def _two_figures(value: float | None) -> float | None:
    return None if value is None else float(f"{value:.2g}")


def _optional_count(n: int | None) -> int | None:
    return None if n is None else round_count(n)


def _summary(summary: Summary, tail: tuple[float, float] | None, level: Disclosure) -> Summary:
    if level == "strict":
        return Summary(
            n_valid=round_count(summary.n_valid),
            n_missing=round_count(summary.n_missing),
            n_distinct=_optional_count(summary.n_distinct),
            mean=_two_figures(summary.mean),
            sd=_two_figures(summary.sd),
        )
    if tail is None or summary.min is None:
        return summary
    return summary.model_copy(update={"min": tail[0], "max": tail[1]})


def _variable(v: Variable, tails: Tails, level: Disclosure) -> Variable:
    tail = tails.get(v.name)
    summary = _summary(v.summary, tail, level)
    update: dict = {"summary": summary}
    if level == "strict":
        update["values"] = [
            x.model_copy(update={"count": _optional_count(x.count)}) for x in v.values
        ]
    elif tail is not None and v.summary.min is not None:
        update["flags"] = [*v.flags, TOP_CODED]
    return v.model_copy(update=update)


def profile_result(profile: ProfileResult, tails: Tails, level: Disclosure) -> ProfileResult:
    variables = [_variable(v, tails, level) for v in profile.variables]
    update: dict = {"variables": variables}
    if level == "strict":
        split = profile.split
        update["n_rows"] = round_count(profile.n_rows)
        update["split"] = split.model_copy(
            update={
                "n_exploration": round_count(split.n_exploration),
                "n_confirmation": round_count(split.n_confirmation),
            }
        )
        update["report"] = profile.report.model_copy(
            update={"gaps": [*profile.report.gaps, *STRICT_GAPS]}
        )
    return profile.model_copy(update=update)


def recomputed(items: list[Recomputed], tails: Tails, level: Disclosure) -> list[Recomputed]:
    return [
        r.model_copy(update={"summary": _summary(r.summary, tails.get(r.name), level)})
        for r in items
    ]


def counts(values: list[int], level: Disclosure) -> list[int]:
    return [round_count(n) for n in values] if level == "strict" else values


def _estimate(estimate: Estimate | None) -> Estimate | None:
    if estimate is None:
        return None
    return estimate.model_copy(
        update={
            "n_used": round_count(estimate.n_used),
            "min_cell": _optional_count(estimate.min_cell),
            "residual_df": _optional_count(estimate.residual_df),  # n_used less a known number
        }
    )


def _row(row: RowResult) -> RowResult:
    variants = [v.model_copy(update={"estimate": _estimate(v.estimate)}) for v in row.variants]
    return row.model_copy(update={"estimate": _estimate(row.estimate), "variants": variants})


def estimates(rows: list[RowResult], level: Disclosure) -> list[RowResult]:
    return [_row(r) for r in rows] if level == "strict" else rows


_HIDDEN = {"value": None, "reason": "not shown at this disclosure level"}


def _table(node: Any, strict: bool) -> Any:
    if isinstance(node, dict):
        if "min_year" in node:  # one row alone is the earliest or the latest year
            return dict(_HIDDEN)
        return {k: _table(v, strict) for k, v in node.items()}
    if isinstance(node, list):
        return [_table(v, strict) for v in node]
    if strict and isinstance(node, int) and not isinstance(node, bool):
        return round_count(node)
    if strict and isinstance(node, float):
        return round(node, 2)
    return node


def table_answers(answers: list[dict], level: Disclosure) -> list[dict]:
    return [_table(a, level == "strict") for a in answers]


def disclose(result: JobResult, request: JobRequest, tails: Tails) -> JobResult:
    """``result`` as the dataset's disclosure level lets it leave the machine."""
    level = request.disclosure
    update: dict = {}
    if request.kind == "profile" and result.profile is not None:
        update["profile"] = profile_result(result.profile, tails, level)
    elif request.kind == "profile" and result.recomputed is not None:
        update["recomputed"] = recomputed(result.recomputed, tails, level)
    elif request.kind == "count" and result.counts is not None:
        update["counts"] = counts(result.counts, level)
    elif request.kind == "execute":
        update["rows"] = estimates(result.rows, level)
    elif request.kind == "table" and result.table is not None:
        update["table"] = table_answers(result.table, level)
    elif request.kind == "explore" and result.patterns is not None and level == "strict":
        update["patterns"] = [
            p.model_copy(update={"estimate": _estimate(p.estimate)}) for p in result.patterns
        ]
    return result.model_copy(update=update)
