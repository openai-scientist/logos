"""Where a proposal comes from: the sources a question names, each one code finds on the record.

A source is a short reference: ``purpose`` (the purpose of the study, as the handoff form or the
researcher stated it), ``pattern:<id>`` (a finding of the data stage carried over),
``column:<name>`` (a column of the data version), ``card:<id>`` (a kept study with a checked
quote) or ``gap:<id>`` (a gap of the literature). An agent's question names at least one, and
every one must exist: an agent cannot cite what is not on the record. ``resolve`` turns each into
what the screen shows, so a person can open the source a proposal rests on.
"""

from __future__ import annotations

from typing import Any

from logos_data.record import StudyRecord
from logos_question import cards, framing
from logos_question.data_view import DataView
from logos_question.objects import Gap

KINDS = ("purpose", "pattern", "column", "card", "gap")
AGENT = "agent"


def _split(ref: str) -> tuple[str, str]:
    kind, _, key = ref.partition(":")
    return kind.strip(), key.strip()


def problems(refs: list[str], record: StudyRecord, data: DataView | None) -> list[str]:
    """The refs of ``refs`` that name nothing on the record, each with why."""
    out = []
    for ref in refs:
        kind, key = _split(ref)
        if kind not in KINDS:
            out.append(f"{ref!r}: a source is one of {', '.join(KINDS)}")
        elif kind != "purpose" and not key:
            out.append(f"{ref!r}: name the {kind}, as {kind}:<id>")
        elif resolve_one(ref, record, data) is None:
            out.append(f"{ref!r}: no such {kind} on the record")
    return out


#: The fields of each kind whose words are the writer's own reasoning, not a fact of the record:
#: the screen labels them "the agent's inference" when an agent wrote them.
INFERRED: dict[str, tuple[str, ...]] = {
    "question": ("why_it_matters", "done_when"),
    "hypothesis": ("reasoning", "chain.mechanism", "chain.secondary", "rival_prediction"),
    "gap": ("text",),
    "appraisal": ("why",),
    "decision": ("reason",),
    "questioninteraction": ("asked", "explanation"),
}


def check(refs: list[str], record: StudyRecord, data: DataView | None, by: str) -> None:
    """Refuse an agent's proposal that names no source, and any source that is not on the record."""
    if by.startswith(AGENT) and not refs:
        raise ValueError(
            "an agent names the sources it comes from: purpose, pattern:<id>, "
            "column:<name>, card:<id> or gap:<id>"
        )
    if bad := problems(refs, record, data):
        raise ValueError("these sources are not on the record: " + "; ".join(bad))


def resolve_one(ref: str, record: StudyRecord, data: DataView | None) -> dict[str, Any] | None:
    """What the screen shows of one source, or None when it names nothing on the record."""
    kind, key = _split(ref)
    if kind == "purpose":
        found = framing.purpose(record)
        if found is None:
            return None
        return {
            "ref": ref,
            "kind": kind,
            "id": found.id,
            "label": found.use,
            "detail": {
                "users": found.users,
                "if_a": found.if_a,
                "if_b": found.if_b,
                "by": found.by,
            },
        }
    if kind == "pattern":
        for c in data.candidates if data else ():
            if c.pattern == key:
                return {
                    "ref": ref,
                    "kind": kind,
                    "id": key,
                    "label": c.text,
                    "detail": {
                        "columns": list(c.columns),
                        "looks": c.looks,
                        "data_version": data.version,
                    },
                }  # type: ignore[union-attr]
        return None
    if kind == "column":
        if data is None or key not in data.columns:
            return None
        return {
            "ref": ref,
            "kind": kind,
            "id": key,
            "label": key,
            "detail": {"role": data.roles.get(key), "data_version": data.version},
        }
    if kind == "card":
        for c in cards.citable(record):
            if c.id == key:
                return {
                    "ref": ref,
                    "kind": kind,
                    "id": key,
                    "label": c.title,
                    "detail": {"doi": c.doi, "quote": c.quote, "quote_checked": c.quote_checked},
                }
        return None
    if kind == "gap":
        for g in record.items(Gap):
            if g.id == key:
                return {
                    "ref": ref,
                    "kind": kind,
                    "id": key,
                    "label": g.text,  # type: ignore[attr-defined]
                    "detail": {"gap_kind": g.kind, "cards": list(g.based_on)},
                }  # type: ignore[attr-defined]
        return None
    return None


def resolve(refs: list[str], record: StudyRecord, data: DataView | None) -> list[dict[str, Any]]:
    """Every source of ``refs`` as the screen shows it; one no longer on the record (a study set
    aside since) is shown as missing rather than dropped."""
    return [
        resolve_one(r, record, data) or {"ref": r, "kind": _split(r)[0], "missing": True}
        for r in refs
    ]


def available(record: StudyRecord, data: DataView | None) -> dict[str, list[str]]:
    """The sources a question may name now, by kind, for the agent to pick from."""
    purpose = framing.purpose(record)
    return {
        "purpose": ["purpose"] if purpose else [],
        "pattern": [f"pattern:{c.pattern}" for c in (data.candidates if data else ())],
        "column": [f"column:{c}" for c in sorted(data.columns)] if data else [],
        "card": [f"card:{c.id}" for c in cards.citable(record)],
        "gap": [f"gap:{g.id}" for g in record.items(Gap)],
    }


#: The stops where the agent asks the researcher to choose among what the literature or the data
#: offers (``phases``: gap, refine, theory, rivals): the question names where its options come from.
SOURCED_STOPS = frozenset({"gap", "refine", "theory", "rivals"})


def check_ask(stop: str, refs: list[str], record: StudyRecord, data: DataView | None) -> None:
    """Refuse a question to the researcher at a sourced stop that names no source, and any source
    of any question that is not on the record."""
    if stop in SOURCED_STOPS and not refs:
        raise ValueError(
            f"a question at the {stop} stop names where its options come from: the gaps, "
            "studies (card:<id>) or findings it offers"
        )
    if bad := problems(refs, record, data):
        raise ValueError("these sources are not on the record: " + "; ".join(bad))
