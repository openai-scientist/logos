"""The findings of the bundle as the report renders them: one per hypothesis, written by the
execution stage, with the researcher's selection of a locked answer marked when one is stored.
Nothing here words the answer: ``logos_contract.handoff_finding`` holds the one wording."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from logos_contract.handoff_decisions import ANSWER_SELECTED, Decision
from logos_contract.handoff_finding import ResearchFinding, with_selection

from management.research.package.common import (
    BUNDLE,
    as_dict,
    as_list,
    get,
    plain,
    with_unit,
)

#: Said in place of the first screen when the bundle holds no finding.
NO_FINDING = (
    "The bundle of this run holds no finding: it was published before findings existed, or the "
    "run ended before the unseal."
)


MARK = re.compile(r"\{\{([A-Za-z0-9_.:-]+)\}\}")
#: The parts of a model reading, in the order a reader takes them, with their labels.
_PARTS = (
    ("size", "Size"),
    ("against_known", "Against what was known"),
    ("would_change", "What would change it"),
)


#: Who can settle an assumption of a reading, by who made it: what nobody stated, or the agent
#: chose, is the researcher's to state or confirm; what code chose is settled by a next study.
_SETTLED_BY = {"researcher": "researcher", "agent": "researcher", "no_one": "researcher"}


def _filler(bundle: Mapping[str, Any]) -> Callable[[Any], str]:
    """Fills each ``{{mark}}`` of a reading from the computed facts the reading was given."""
    held = {
        str(f.get("key")): f
        for f in as_list(as_dict(bundle.get("interpretation")).get("facts"))
        if isinstance(f, dict)
    }

    def value(found: re.Match[str]) -> str:
        fact = held.get(found.group(1))
        if fact is None or fact.get("value") is None:
            return "[value not recorded]"
        return with_unit(fact["value"], fact.get("unit"))

    return lambda text: MARK.sub(value, str(text or ""))


def settling_questions(finding: ResearchFinding, bundle: Mapping[str, Any]) -> list[dict[str, str]]:
    """What the model's reading says would settle each assumption it rests on, with the owner
    that follows from who made the assumption."""
    fill = _filler(bundle)
    return [
        {
            "text": f"{finding.hypothesis_id}: {fill(item['settles'])}",
            "owner": _SETTLED_BY.get(str(item.get("made_by")), "next study"),
        }
        for item in as_list((finding.reading or {}).get("rests_on"))
        if isinstance(item, dict) and item.get("settles")
    ]


def reading_lines(reading: Mapping[str, Any], bundle: Mapping[str, Any]) -> list[str]:
    """The model's reading of one result, one line per part, with each ``{{mark}}`` filled from
    the computed facts the reading was given. The model's own claims about who made an
    assumption are not repeated: the premises of the finding say who did, from the records."""
    fill = _filler(bundle)
    lines = [
        f"It rests on: {fill(a.get('assumption'))} What would settle it: {fill(a.get('settles'))}"
        for a in as_list(reading.get("rests_on"))
        if isinstance(a, dict)
    ]
    lines += [
        f"Explanation ({plain(e.get('kind'))}): {fill(e.get('statement'))} For it: "
        f"{fill(e.get('support'))} Against it: {fill(e.get('against'))} What tells it apart: "
        f"{fill(e.get('test'))}"
        for e in as_list(reading.get("explanations"))
        if isinstance(e, dict)
    ]
    for key, label in _PARTS:
        if text := as_dict(reading.get(key)).get("text"):
            lines.append(f"{label}: {fill(text)}")
    left = [f"{plain(k)} ({fill(v)})" for k, v in as_dict(reading.get("left_out")).items()]
    if left:
        lines.append("Left out by the model, with its reason: " + "; ".join(left) + ".")
    return lines


def selections(answers: Sequence[Mapping[str, Any]]) -> dict[str, Decision]:
    """The researcher's selections among the run's stored answers, by hypothesis."""
    found: dict[str, Decision] = {}
    for answer in answers:
        raw = answer.get("selection")
        if isinstance(raw, dict) and raw.get("kind") == ANSWER_SELECTED:
            decision = Decision.model_validate(raw)
            found[decision.subject] = decision
    return found


def findings_of(
    objects: Mapping[str, Any], answers: Sequence[Mapping[str, Any]] = ()
) -> dict[str, ResearchFinding]:
    """The bundle's findings by hypothesis, each with the stored selection applied."""
    chosen = selections(answers)
    found: dict[str, ResearchFinding] = {}
    for raw in as_list(get(objects, BUNDLE).get("findings")):
        finding = ResearchFinding.model_validate(raw)
        if (selection := chosen.get(finding.hypothesis_id)) is not None:
            finding = with_selection(finding, selection)
        found[finding.hypothesis_id] = finding
    return found
