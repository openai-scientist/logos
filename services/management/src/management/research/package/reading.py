"""The reading a model wrote of each main result, as the execution stage published it with the
bundle (``interpretation``) and the result package. Code checked each part against the records of
the run; here the parts are put in the order a reader follows, and every mark ``{{key}}`` of a
sentence is replaced by the value of its fact. Nothing here decides a verdict, a grade or a
claim."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from management.research.package.common import (
    BUNDLE,
    RESULT,
    as_dict,
    as_list,
    get,
    plain,
    with_unit,
)

#: A mark in a published sentence; its value is in ``interpretation.facts``.
MARK = re.compile(r"\{\{([A-Za-z0-9_.:-]+)\}\}")
NO_READING = "This run holds no model reading of the result."
_MADE_BY = {
    "researcher": "the researcher",
    "code": "code",
    "agent": "the agent",
    "no_one": "nobody: it was never stated",
}
#: Who can settle an assumption, by who made it: what nobody stated, or the agent chose, is the
#: researcher's to state or confirm; what code chose is settled by a next study's observation.
_SETTLED_BY = {"researcher": "researcher", "agent": "researcher", "no_one": "researcher"}
_EXPECTED = ("rests_on", "size", "against_known", "would_change")
_PARTS = {
    "size": "size",
    "against_known": "against what was known",
    "would_change": "what would change it",
    "rests_on": "what it rests on",
    "explanations": "explanations",
    "ruled_out": "explanations ruled out",
}


def interpretation_of(objects: Mapping[str, Any]) -> dict[str, Any]:
    """The interpretation of the bundle, else that of the result package; empty when a run
    has none."""
    found = as_dict(get(objects, BUNDLE).get("interpretation"))
    return found or as_dict(as_dict(get(objects, RESULT).get("results")).get("interpretation"))


def reading_of(objects: Mapping[str, Any], hid: Any) -> dict[str, Any]:
    return next(
        (
            r
            for r in as_list(interpretation_of(objects).get("readings"))
            if isinstance(r, dict) and r.get("hypothesis_id") == hid
        ),
        {},
    )


def _filler(facts: list[Any]) -> Any:
    held = {str(f.get("key")): f for f in facts if isinstance(f, dict)}

    def value(found: re.Match[str]) -> str:
        fact = held.get(found.group(1))
        if fact is None or fact.get("value") is None:
            return "[value not recorded]"
        return with_unit(fact["value"], fact.get("unit"))

    return lambda text: MARK.sub(value, str(text))


def _assumption(item: Mapping[str, Any], fill: Any) -> str:
    cases = " ".join(
        f"If {fill(a.get('case'))}: {fill(a.get('reading'))}"
        + ("" if str(a.get("reading", "")).endswith(".") else ".")
        for a in as_list(item.get("alternatives"))
        if isinstance(a, dict)
    )
    who = _MADE_BY.get(str(item.get("made_by")), plain(item.get("made_by")))
    return (
        f"{fill(item.get('assumption'))} Made by {who}. {cases} "
        f"What would settle it: {fill(item.get('settles'))}"
    ).strip()


def _explanation(item: Mapping[str, Any], fill: Any) -> str:
    said = [f"{plain(item.get('kind'))}: {fill(item.get('statement'))}"]
    if item.get("support"):
        said.append(f"For it: {fill(item['support'])}")
    if item.get("against"):
        said.append(f"Against it: {fill(item['against'])}")
    said.append(f"What tells it from the others: {fill(item.get('test'))}")
    return " ".join(said)


def settling_questions(objects: Mapping[str, Any], hid: Any) -> list[dict[str, str]]:
    """What the reading of ``hid`` says would settle each assumption it rests on, with the owner
    that follows from who made the assumption."""
    reading = reading_of(objects, hid)
    fill = _filler(as_list(interpretation_of(objects).get("facts")))
    found = []
    for item in as_list(reading.get("rests_on")):
        if not isinstance(item, dict) or not item.get("settles"):
            continue
        found.append(
            {
                "text": f"{hid}: {fill(item['settles'])}",
                "owner": _SETTLED_BY.get(str(item.get("made_by")), "next study"),
            }
        )
    return found


def reading_blocks(objects: Mapping[str, Any], hid: Any) -> list[tuple[str, Any]]:
    """The labelled parts of the reading of ``hid``, in the order rests on, live explanations,
    explanations ruled out, size, against what was known, what would change it; then one line for
    the parts that were not published and one for the parts left out. Empty when the run has no
    reading of ``hid``."""
    reading = reading_of(objects, hid)
    if not reading:
        return []
    interpretation = interpretation_of(objects)
    fill = _filler(as_list(interpretation.get("facts")))
    parts: list[tuple[str, Any]] = []
    rests = [_assumption(a, fill) for a in as_list(reading.get("rests_on")) if isinstance(a, dict)]
    if rests:
        parts.append(("What it rests on", rests))
    live = [
        _explanation(e, fill) for e in as_list(reading.get("explanations")) if isinstance(e, dict)
    ]
    if live:
        parts.append(("Explanations still open, strongest first", live))
    out = [
        f"{plain(r.get('kind'))}: {fill(r.get('why'))}"
        for r in as_list(reading.get("ruled_out"))
        if isinstance(r, dict)
    ]
    if out:
        parts.append(("Explanations the records rule out", out))
    for key, label in (
        ("size", "Size"),
        ("against_known", "Against what was known"),
        ("would_change", "What would change it"),
    ):
        item = as_dict(reading.get(key))
        if item.get("text"):
            text = fill(item["text"])
            if item.get("next_study"):
                text += f" The next study: {fill(item['next_study'])}"
            parts.append((label, text))
    withheld = [
        f"{_PARTS.get(str(n.get('part')), plain(n.get('part')))} ({fill(n.get('reason'))})"
        for n in as_list(reading.get("not_published"))
        if isinstance(n, dict)
    ]
    if withheld:
        parts.append(("Not published, because it failed code's checks", "; ".join(withheld) + "."))
    skipped = [
        f"{_PARTS.get(str(k), plain(k))} ({fill(v)})"
        for k, v in as_dict(reading.get("left_out")).items()
    ]
    if skipped:
        parts.append(("Left out by the model, with its reason", "; ".join(skipped) + "."))
    accounted = {str(n.get("part")) for n in as_list(reading.get("not_published"))} | {
        str(k) for k in as_dict(reading.get("left_out"))
    }
    absent = [
        label
        for key, label in _PARTS.items()
        if key in _EXPECTED and not reading.get(key) and key not in accounted
    ]
    if absent:
        parts.append(("Not in this reading", "; ".join(absent) + "."))
    failed = [str(x) for x in as_list(interpretation.get("findings"))]
    if failed:
        parts.append(("Checks the final answer still failed", failed))
    return parts
