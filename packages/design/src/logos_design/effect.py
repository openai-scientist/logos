"""What each declared decision changes in the plan, found by filling the plan again without it: a
decision can be written down where nothing reads it, and then nobody is told."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from functools import lru_cache
from typing import Any, NamedTuple

from logos_design import own
from logos_design.brief import label
from logos_design.model import DataFacts, Decisions, Deviation, Protocol, QuestionFacts
from logos_design.problems import DesignError
from logos_design.reviewed import NOT_READ, main_part

#: what a person tells: it is read as it is, and need not change the plan
_TOLD = (
    "assignment", "drawn_share", "forecast", "missing_mechanism", "missing_reason",
    "own_method_confirmations",
)  # fmt: skip


class Effect(NamedTuple):
    """``no_effect``: the decisions that change nothing, in words; ``only_beside``: the columns
    that reach a comparison beside the main one and not the main number."""

    no_effect: tuple[str, ...] = ()
    only_beside: tuple[str, ...] = ()


def _declared(d: Decisions) -> Iterator[tuple[str, Any, Decisions]]:
    """Each decision that was made, each item of a list with its equal copies, and the rest
    without it."""
    for name, spec in Decisions.model_fields.items():
        value = getattr(d, name)
        if name in _TOLD or spec.is_required() or value == spec.default:
            continue
        if isinstance(value, list):
            for i, item in enumerate(value):
                if item not in value[:i]:
                    rest = [x for x in value if x != item]
                    yield name, item, d.model_copy(update={name: rest})
        else:
            yield name, value, d.model_copy(update={name: spec.default})


def _columns(body: Any) -> Iterator[str]:
    """The columns a decision names, at any depth."""
    if isinstance(body, dict):
        yield from [body["column"]] if body.get("column") else body.get("columns") or []
        body = list(body.values())
    for x in body if isinstance(body, list) else ():
        yield from _columns(x)


def _beside(p: Protocol) -> list[Any]:
    """What runs beside the main analysis and reads columns of its own."""
    return [p.decisions.subgroups, *(
        (f.name, f.check) for f in p.forks if f.kept and (f.check or f.id.startswith(own.PREFIX))
    )]  # fmt: skip


def _words(name: str, item: Any) -> str:
    body = item.model_dump() if hasattr(item, "model_dump") else {"id": item}
    said = next((body[k] for k in ("label", "column", "rival", "id") if body.get(k)), None)
    return label(name) if said is None or said is True else f"{label(name)}: {said}"


@lru_cache(maxsize=256)
def effect_of(
    fill: Callable, question: str, data: str, decisions: str, deviations: tuple[str, ...]
) -> Effect:
    """The inputs as JSON, so that a plan read again is not worked out again. The plans compared
    are filled without the counts: whether a decision is read does not hang on them."""
    q, facts = QuestionFacts.model_validate_json(question), DataFacts.model_validate_json(data)
    d = Decisions.model_validate_json(decisions)
    changes = [Deviation.model_validate_json(x) for x in deviations]

    def reading(d: Decisions) -> tuple[Protocol, dict[str, Any], list[str]]:
        made = fill(q, facts, d, deviations=changes, effect=Effect())
        rest = made.protocol.model_dump(exclude={"decisions"})
        return made.protocol, rest, sorted(p.message for p in made.problems)

    plan, *whole = reading(d)
    main, written = main_part(plan), own.estimator(d)
    aside = {v.column for v in plan.variables if v.use in NOT_READ}
    aside -= set(written.columns if written else ())
    # an arm the standard compares anyway is there, though naming it changed nothing
    there = {x for c in plan.matrix for x in (c.model, c.arm, f"model:{c.model}")}
    # the sets of columns come first, and may well hold a column named on its own
    sets = " (the sets of columns decide this)" if d.feature_sets and plan.features else ""
    nothing, beside = [], []
    for name, item, without in _declared(d):
        try:
            other, *rest = reading(without)
        except DesignError:
            continue
        if rest == whole:
            if name != "arms" or item not in there:
                nothing.append(_words(name, item) + (sets if name == "features" else ""))
        elif hasattr(item, "model_dump"):
            named = [c for c in _columns(item.model_dump()) if c in aside]
            if named and _beside(other) != _beside(plan) and main_part(other) == main:
                beside += named
    return Effect(tuple(dict.fromkeys(nothing)), tuple(dict.fromkeys(beside)))
