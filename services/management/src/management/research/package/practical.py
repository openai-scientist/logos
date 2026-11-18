"""The estimate on a practical scale: the change in the outcome between two levels of the exposure
that the rows show, as the execution stage computed it from the main estimate. The words here
only read the object; the numbers are its own."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from management.research.package.common import as_dict, as_list, interval, is_number, num

_METRIC_WORDS = {
    "linear_coefficient": "the outcome",
    "log_odds_ratio": "the log odds of the outcome",
}


def _sentence(scale: Mapping[str, Any], contrast: Mapping[str, Any], outcome: str) -> str:
    metric = str(scale.get("metric"))
    what = _METRIC_WORDS.get(metric, "the outcome")
    named = f" ({outcome})" if outcome else ""
    first = (
        f"Between two levels of {scale.get('exposure')}, {contrast.get('label')} "
        f"({num(contrast.get('from'))} to {num(contrast.get('to'))}), {what}{named} is estimated "
        f"to differ by {num(contrast.get('value'))} (95% interval "
        f"{num(contrast.get('ci_low'))} to {num(contrast.get('ci_high'))})"
    )
    odds = as_dict(contrast.get("odds_ratio"))
    if is_number(odds.get("value")):
        first += (
            f", an odds ratio of {num(odds['value'])} "
            f"{interval(odds.get('ci_low'), odds.get('ci_high'))}"
        )
    return first + "."


def contrasts(result: Mapping[str, Any]) -> list[dict[str, Any]]:
    scale = as_dict(result.get("practical_scale"))
    return [c for c in as_list(scale.get("contrasts")) if is_number(as_dict(c).get("value"))]


def cover_sentence(result: Mapping[str, Any], outcome: str) -> str | None:
    """The change between the first and the third quartile of the exposure, with its interval;
    the first contrast the stage gave when it gave no quartile one; ``None`` when the result has
    no practical scale."""
    found = contrasts(result)
    if not found:
        return None
    pick = next((c for c in found if c.get("id") == "interquartile"), found[0])
    return _sentence(as_dict(result.get("practical_scale")), pick, outcome)


def result_lines(result: Mapping[str, Any], outcome: str) -> list[str]:
    """Every contrast of the practical scale as a sentence, then what the numbers are, or the
    reason the stage gave for having none."""
    scale = as_dict(result.get("practical_scale"))
    if not scale:
        return []
    if scale.get("gap"):
        return [f"The change between two exposure levels was not given: {scale['gap']}."]
    lines = [_sentence(scale, c, outcome) for c in contrasts(result)]
    if lines and scale.get("derived_from"):
        lines.append(f"These are the main estimate rescaled: {scale['derived_from']}.")
    return lines
