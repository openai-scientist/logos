"""How the rows were drawn, as the data stage hands it on (``weights``, ``survey_design``), and
which computations follow it. A comparison of groups and a description of the platform's own do: the
estimate is weighted and its interval follows the strata and the clusters. A model's score and an
estimator written for the study do not, and the plan and the first page say so."""

from __future__ import annotations

from typing import Any

from logos_design import own
from logos_design.model import DataFacts, Decisions, Protocol

METHODS = ("describe", "compare_groups")
#: how the model of a weighted run says it was weighted (``sandbox/harness.py``)
WEIGHTED = "each row weighted by "


def drawing(data: DataFacts) -> dict[str, Any] | None:
    """The weight column, the strata and the clusters; None when the data name none of them."""
    weights = [c for r in data.constrained("weights") for c in r.columns]
    found: dict[str, Any] = {"weight": next(iter(weights), None), "strata": [], "clusters": []}
    for rule in data.constrained("survey_design"):
        said = rule.value if isinstance(rule.value, dict) else {}
        found["strata"] += said.get("stratum") or []
        found["clusters"] += said.get("cluster") or []
    return found if any(found.values()) else None


def columns(data: DataFacts) -> list[str]:
    drawn = drawing(data) or {}
    return [c for c in (drawn.get("weight"), *drawn.get("strata", []), *drawn.get("clusters", []))
            if c]  # fmt: skip


def said(data: DataFacts) -> str:
    """The drawing in words: "the weight w, the strata region and the clusters school"."""
    drawn = drawing(data) or {}
    parts = [f"the weight {drawn['weight']}"] if drawn.get("weight") else []
    for key in ("strata", "clusters"):
        if drawn.get(key):
            parts.append(f"the {key} {', '.join(drawn[key])}")
    return " and ".join([", ".join(parts[:-1]), parts[-1]] if parts[1:] else parts)


def followed(question_type: str, d: Decisions) -> bool:
    """Whether the main computation of this plan follows the drawing."""
    return question_type in METHODS and own.estimator(d) is None


def unfollowed(question_type: str, data: DataFacts, d: Decisions) -> str | None:
    """What a plan whose method does not follow the drawing says of it; None when it does, or
    when there is none to follow."""
    if drawing(data) is None or followed(question_type, d):
        return None
    what = (
        "the estimator written for this study is given none of them"
        if question_type in METHODS
        else "a model's score counts every row alike"
    )
    return (
        f"The data say how the rows were drawn ({said(data)}), and {what}: the result speaks for "
        "these rows, not for the population they were drawn from."
    )


def extra_weights(data: DataFacts) -> str | None:
    """Which of several weights is used."""
    more = [c for r in data.constrained("weights") for c in r.columns]
    if len(more) < 2:
        return None
    return (
        f"The data name {len(more)} weights; {more[0]} is used, and {', '.join(more[1:])} "
        "is not."
    )


def not_done(p: Protocol, method: str | None) -> str | None:
    """Why a result cannot stand for its plan: the plan weighs the rows and this run did not."""
    drawn = drawing(p.data)
    if not drawn or not drawn["weight"] or not followed(p.question_type, p.decisions):
        return None
    if WEIGHTED in (method or ""):
        return None
    return (
        f"The plan weighs each row by {drawn['weight']}, and this number was computed without "
        "weights: run the analysis again to confirm it."
    )
