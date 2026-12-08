"""The review protocol: the question, the criteria and the search strings.

The agent names the concepts (a label and up to three English terms the field uses for it); code
composes the search strings from the terms alone: every exposure term with every outcome term of
each cell, in a fixed order. The label is for the researcher and is never searched; the terms come
from the concept and its mechanism, not from a column name. The sources are the
ones the settings enable, never the agent's pick. A brief adds, for each cell, the shortest term of
each concept with each of ``AIMS`` (the confounding, the mechanism and the size of the effect), so
its rounds find what the design needs of the pair.

Each edit is a new version. Locking is the acceptance of the protocol; search and screening read
only a locked version. An edit after screening is an amendment, and every version stays in the
record. The records are screened again only when the amendment changes the eligibility criteria;
new sources or search strings keep the screening done so far."""

from __future__ import annotations

import json
import logging
from typing import Any

from logos_contract.actions import ActionGroup, ActionType
from logos_engine import Finish, RunInterrupted, Tool, run_call_blocking
from logos_engine.agent import Trace
from logos_engine.ask_text import AGENT_TEXT_ROOM, ASK_MAX_CHARS
from logos_engine.context import RunContext
from logos_engine.harness import (
    Actor,
    CheckResult,
    HarnessTool,
    Workspace,
    current_workspace,
)
from pydantic import BaseModel, Field

from logos_hypothesis import live_events, snapshot_view
from logos_hypothesis.evidence.models import Concept, Lens, Peco, Protocol, StopRule

logger = logging.getLogger(__name__)

DRAFT_PROTOCOL = ActionType(name="hypothesis.draft_protocol", group=ActionGroup.object_drafting)
ACCEPT_PROTOCOL = "hypothesis.accept_protocol"
#: What the one call for the first protocol answered, before the action pipeline writes it.
PROTOCOL_DRAFT = "protocol_draft"


def _named(text: str, concept: Concept) -> bool:
    return any(
        " ".join(word.lower().split()) in text
        for word in (concept.label, *concept.terms)
        if word.strip()
    )


def names_cell(query: str, exposure: Concept, outcome: Concept) -> bool:
    """Whether a search string names the cell: it holds the label or a term of the exposure and
    the label or a term of the outcome, in any case."""
    text = " ".join(query.lower().split())
    return _named(text, exposure) and _named(text, outcome)


def cells_to_search(
    exposures: list[Concept], outcomes: list[Concept], with_dataset: bool
) -> list[tuple[Concept, Concept]]:
    """The cells that need a search string of their own: every exposure x outcome pair, and with a
    dataset only the pairs whose concepts both list a column (the testable ones)."""
    return [
        (e, o) for e in exposures for o in outcomes if not with_dataset or (e.columns and o.columns)
    ]


def _terms(concept: Concept) -> list[str]:
    """The words the literature is searched with for a concept: its English terms, without repeats
    (case and spacing ignored). The label is for the researcher and never enters a query: it
    carries caveats and column wording that find nothing."""
    seen: set[str] = set()
    terms: list[str] = []
    for raw in concept.terms:
        term = " ".join(raw.split())
        if term and term.isascii() and term.lower() not in seen:
            seen.add(term.lower())
            terms.append(term)
    return terms


def compose_queries(
    exposures: list[Concept], outcomes: list[Concept], with_dataset: bool
) -> list[str]:
    """The search strings of a protocol, composed from its concepts: for each cell, in the order
    of the concepts, every exposure term followed by every outcome term. A dataset whose concepts
    list no testable cell searches every pair instead. The same concepts give the same list."""
    cells = cells_to_search(exposures, outcomes, with_dataset) or cells_to_search(
        exposures, outcomes, False
    )
    queries: list[str] = []
    seen: set[str] = set()
    for exposure, outcome in cells:
        for e_term in _terms(exposure):
            for o_term in _terms(outcome):
                query = f"{e_term} {o_term}"
                if query.lower() not in seen:
                    seen.add(query.lower())
                    queries.append(query)
    return queries


#: What a brief asks of each pair besides the pair itself: what the field holds as common causes,
#: mediators and colliders, how the exposure acts, and the size of the effect, which a review of
#: many studies reports.
AIMS = ("confounding", "mechanism", "meta-analysis")


def _shortest(concept: Concept) -> str:
    """The term of a concept with the fewest words, the first on a tie: a label that describes the
    column ("Tutoring received (approximate measure of weekly tutoring amount)") finds little, and
    two runs that word the label differently often share a short term."""
    return min(_terms(concept), key=lambda term: len(term.split()))


def aimed(exposure: Concept, outcome: Concept) -> list[str]:
    """The strings a brief adds for one cell: the shortest term of each concept with each aim, in
    a fixed order."""
    pair = f"{_shortest(exposure)} {_shortest(outcome)}"
    return [f"{pair} {aim}" for aim in AIMS]


def brief_queries(
    exposures: list[Concept], outcomes: list[Concept], with_dataset: bool
) -> list[str]:
    """The search strings of a brief: those of ``compose_queries``, then for each cell the strings
    aimed at its confounding, mechanism and size. The same concepts give the same list."""
    cells = cells_to_search(exposures, outcomes, with_dataset) or cells_to_search(
        exposures, outcomes, False
    )
    queries = compose_queries(exposures, outcomes, with_dataset)
    seen = {q.lower() for q in queries}
    for exposure, outcome in cells:
        for query in aimed(exposure, outcome):
            if query.lower() not in seen:
                seen.add(query.lower())
                queries.append(query)
    return queries


#: The fields of the eligibility criteria that an amendment may leave out to keep them as they are.
_KEPT_WHEN_LEFT_OUT = ("question", "peco", "inclusion", "exclusion", "year_min")


class WriteProtocolArgs(BaseModel):
    #: The eligibility criteria (question, peco, inclusion, exclusion, year_min): the first
    #: version states them; an amendment that leaves one out keeps the earlier version's, so the
    #: records screened against it stay screened.
    question: str | None = None
    peco: Peco | None = None
    exposures: list[Concept] = Field(min_length=1)
    outcomes: list[Concept] = Field(min_length=1)
    inclusion: list[str] | None = Field(None, min_length=1)
    exclusion: list[str] | None = Field(None, min_length=1)
    year_min: int | None = None
    lenses: list[Lens] | None = Field(
        None,
        description="Search strings of your own, each with the cell it serves and why: a look at "
        "the cell that its terms do not give. Use them where topical papers cannot fill a cell, "
        "such as a column that records a decision or a process: search the mechanism that "
        "produces it and the bias that follows (selection into the record, reverse causation), "
        "not the column's name; or a rival explanation or a method the pair needs. They are "
        "searched in the rounds beside the composed strings and kept in later versions; leave "
        "the field out to keep the earlier ones, give an empty list to drop them.",
    )
    amendment_reason: str = Field(
        "",
        description="Why this version differs from the one before, in a plain sentence. Required "
        "for any edit made after screening began; leave empty for the first version.",
    )


class NoArgs(BaseModel):
    pass


def _lost_concepts(previous: dict[str, Any], concepts: list[Concept]) -> list[str]:
    """The concepts of the earlier version that the new one drops, or whose columns it removes."""
    now = {c.key: set(c.columns) for c in concepts}
    lost = []
    for old in [*previous.get("exposures", []), *previous.get("outcomes", [])]:
        key, columns = old["key"], old.get("columns") or []
        if key not in now:
            lost.append(f"{key} is gone")
        elif missing := [c for c in columns if c not in now[key]]:
            lost.append(f"{key} lost the columns {', '.join(missing)}")
    return lost


def completed(args: WriteProtocolArgs, previous: dict[str, Any] | None) -> WriteProtocolArgs:
    """``args`` with each eligibility field it leaves out taken from ``previous``, the version
    before; a first version keeps its gaps, which ``_refusal`` names (``year_min`` is then 0)."""
    if previous is None:
        return args if args.year_min is not None else args.model_copy(update={"year_min": 0})
    kept = {name: previous.get(name) for name in _KEPT_WHEN_LEFT_OUT if getattr(args, name) is None}
    return WriteProtocolArgs.model_validate({**args.model_dump(mode="json"), **kept})


def _criteria_changed(previous: dict[str, Any], args: WriteProtocolArgs) -> list[str]:
    """The eligibility fields of ``args`` that differ from ``previous``."""
    now = args.model_dump(mode="json")
    return [name for name in _KEPT_WHEN_LEFT_OUT if now.get(name) != previous.get(name)]


def _refusal(ws: Workspace, args: WriteProtocolArgs) -> str | None:
    missing = [
        name for name in ("question", "peco", "inclusion", "exclusion") if not getattr(args, name)
    ]
    if missing:
        return (
            "the first version of the protocol states the eligibility criteria: "
            + ", ".join(missing)
            + " are missing; an amendment may leave them out to keep them"
        )
    assert args.peco is not None
    empty = [
        name
        for name, text in args.peco.model_dump().items()
        if name not in ("stratum", "population") and not text.strip()
    ]
    if empty:
        return (
            "these PECO elements are empty: "
            + ", ".join(empty)
            + "; write a phrase for each (kind_of_person is the kind of person studied, with no "
            "place or course; exposure is what exposes them; comparator is what they are "
            "compared with; outcome is what is measured)"
        )
    if ws.get("screening") and not args.amendment_reason.strip():
        return (
            "screening has begun, so this edit is an amendment: say in amendment_reason why the "
            "protocol changes (what the screening showed and what the change fixes)"
        )
    concepts = [*args.exposures, *args.outcomes]
    previous = ws.get("protocol")
    if previous is not None and ws.get("screening"):
        lost = _lost_concepts(previous, concepts)
        if lost:
            return (
                "an amendment keeps every concept of the earlier version with its key and its "
                "columns, because the screening, the cards and the map rest on them; add terms or "
                "a new concept instead. Dropped or changed: " + "; ".join(lost)
            )
    keys = [c.key for c in concepts]
    repeated = sorted({k for k in keys if keys.count(k) > 1})
    if repeated:
        return "concept keys must be unique across exposures and outcomes; repeated: " + ", ".join(
            repeated
        )
    columns = [column for c in concepts for column in dict.fromkeys(c.columns)]
    if twice := sorted({column for column in columns if columns.count(column) > 1}):
        return (
            "a column belongs to at most one concept, so that a gap reads one pair of columns; "
            "these are in several: " + ", ".join(twice)
        )
    snapshot = ws.get("snapshot")
    if snapshot is None:
        with_columns = [c.key for c in concepts if c.columns]
        if with_columns:
            return (
                "there is no dataset, so a concept cannot list columns; empty the columns of: "
                + ", ".join(with_columns)
            )
    else:
        known = set(snapshot_view.dictionary(snapshot))
        unknown = sorted({col for c in concepts for col in c.columns if col not in known})
        if unknown:
            return "these columns are not in the dataset dictionary: " + ", ".join(unknown)
    for lens in args.lenses or []:
        if not lens.string.isascii():
            return (
                f"the lens {lens.string!r} must be English: the literature is searched in English"
            )
    for concept in concepts:
        if not _terms(concept):
            return (
                f"the concept {concept.key} has no English search term: the label is never "
                "searched, so list English terms the field uses for it in terms"
            )
        if foreign := [t for t in concept.terms if not t.isascii()]:
            return (
                f"the terms of {concept.key} must be English, because the literature is searched "
                f"in English whatever language the run speaks; not English: {', '.join(foreign)}"
            )
    return None


def draft_first_protocol(ctx: RunContext, ws: Workspace, system: str) -> None:
    """One model call for the first version of the protocol, stored as a draft that the protocol
    item's task shows (``protocol_draft``); the agent edits it, writes it and locks it. It changes
    nothing once a draft or a protocol exists, so a resumed run makes no second call. A call that
    fails or is refused leaves no draft, and the agent writes the protocol itself."""
    if ws.get(PROTOCOL_DRAFT) is not None or ws.get("protocol") is not None:
        return

    def check(answer: WriteProtocolArgs, trace: Trace) -> list[str]:
        reason = _refusal(ws, answer)
        return [reason] if reason else []

    snapshot = ws.get("snapshot")
    task = {
        "instruction": "Write the first version of the review protocol. Call finish with the "
        "arguments of write_protocol, and leave amendment_reason empty. The terms of each concept "
        "are English words with synonyms that papers use, whatever language the run speaks. The "
        "kind_of_person of the PECO is the field's (the kind of people the question is about, "
        "with no country, school or course); the table's own stratum goes in stratum, which is "
        "a comment and never excludes a paper. Word the inclusion and exclusion criteria with "
        "the kind of person alone.",
        "question": ws.get("question"),
        "student_claim": ws.get("student_claim"),
        "snapshot": snapshot_view.agent_view(ws, snapshot) if snapshot is not None else None,
    }
    try:
        result = run_call_blocking(
            ctx,
            "draft-protocol",
            role="stage",
            system=system,
            task=task,
            finish=Finish(WriteProtocolArgs, check),
            repairs=1,
        )
    except RunInterrupted:
        raise
    except Exception as exc:  # noqa: BLE001 - the protocol item stays red and its agent task follows
        logger.warning("the one call for the protocol failed: %r", exc)
        return
    if result.output is not None:
        ws.put(PROTOCOL_DRAFT, result.output.model_dump(mode="json"), Actor.agent)


def protocol_draft(ws: Workspace) -> str:
    """The first protocol the one model call drafted, as the arguments of ``write_protocol``, for
    the agent to edit and write; empty once a protocol exists or when the call gave no draft."""
    draft = ws.get(PROTOCOL_DRAFT)
    if draft is None or ws.get("protocol") is not None:
        return ""
    return "write_protocol arguments:\n" + json.dumps(draft, ensure_ascii=False, indent=1)


def _write_protocol(ctx: RunContext, args: WriteProtocolArgs) -> dict[str, Any]:
    ws = current_workspace()
    previous = ws.get("protocol")
    args = completed(args, previous)
    reason = _refusal(ws, args)
    if reason:
        return {"error": reason}
    version = (previous["version"] if previous else 0) + 1
    depth = (ws.get("limits") or {}).get("review_depth", ctx.settings.review_depth)
    compose = brief_queries if depth == "brief" else compose_queries
    queries = compose(args.exposures, args.outcomes, ws.get("snapshot") is not None)
    lenses = (
        args.lenses
        if args.lenses is not None
        else [Lens.model_validate(x) for x in (previous or {}).get("lenses") or []]
    )
    queries = list(
        dict.fromkeys([*queries, *(" ".join(lens.string.split()) for lens in lenses)]).keys()
    )
    protocol = Protocol(
        **{**dict(args), "lenses": lenses},
        sources=list(ctx.settings.literature_sources),
        search_strings=queries,
        version=version,
        locked=False,
        stop_rule=(
            StopRule(
                min_studies_per_cell=ctx.settings.min_studies_per_cell,
                max_rounds=ctx.settings.search_rounds(),
            )
            if depth == "brief"
            else None
        ),
    )
    stored = protocol.model_dump(mode="json")
    ws.put("protocol", stored, Actor.agent)
    live_events.emit_protocol(ctx, stored)
    result: dict[str, Any] = {
        "ok": True,
        "version": version,
        "locked": False,
        "search_strings": queries,
    }
    if screened := ws.get("screening"):
        changed = _criteria_changed(previous or {}, args)
        result["note"] = (
            f"an amendment that changes the eligibility criteria ({', '.join(changed)}): once it "
            f"is locked, the {len(screened)} screened records are screened again, and their "
            "cards wait for that screening; leave these fields out to keep the criteria and the "
            "screening"
            if changed
            else "an amendment that keeps the eligibility criteria: lock it, then call "
            "review_round; the records screened so far stay screened"
        )
    return result


def _lock_protocol(ctx: RunContext, args: NoArgs) -> dict[str, Any]:
    ws = current_workspace()
    previous = ws.get("protocol")
    if previous is None:
        return {"error": "there is no protocol to lock; write it first"}
    locked = {**previous, "locked": True}
    ws.put("protocol", locked, Actor.agent)
    live_events.emit_protocol(ctx, locked)
    return {"ok": True, "version": previous["version"], "locked": True}


def _clip(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1].rsplit(" ", 1)[0].rstrip(",;:") + "…"


def _criteria(rules: list[str], limit: int) -> str:
    return _clip(rules[0], limit) + (f" (and {len(rules) - 1} more)" if len(rules) > 1 else "")


#: The room the plan takes in the lock question: what the question holds beside the decision line,
#: so the plan shows whole and no line of it is cut to fit.
_LOCK_ROOM = ASK_MAX_CHARS - AGENT_TEXT_ROOM
#: How much of the plan the lock question names, from the fullest to the shortest: the search
#: terms shown of each concept and the length of the first criterion of each kind.
_LOCK_DETAIL = ((5, 140), (3, 140), (3, 100), (2, 100), (2, 80), (1, 80), (1, 60))


def _term_list(terms: list[str], shown: int) -> str:
    if not terms:
        return "no search terms"
    more = len(terms) - shown
    return ", ".join(terms[:shown]) + (f" (and {more} more)" if more > 0 else "")


def _concepts(protocol: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    return [
        (name, concept)
        for key, name in (("exposures", "Exposure"), ("outcomes", "Outcome"))
        for concept in protocol.get(key) or []
    ]


def _where(protocol: dict[str, Any]) -> str:
    sources = protocol.get("sources") or []
    return f" in {', '.join(sources)}" if sources else ""


def _plan_lines(protocol: dict[str, Any], shown: int, criterion: int) -> list[str]:
    """The first version: the question, the kind of person a paper must study, the search terms
    of each concept, the first criteria and how many strings are searched where."""
    peco = protocol.get("peco") or {}
    lines = []
    if question := protocol.get("question"):
        lines.append(f"Question: {_clip(question, 160)}")
    if who := peco.get("kind_of_person") or peco.get("population"):
        lines.append(f"Papers must study: {who}")
    for name, concept in _concepts(protocol):
        terms = _term_list(concept.get("terms") or [], shown)
        lines.append(f"{name} {concept.get('label', '')}, searched as: {terms}")
    if inclusion := protocol.get("inclusion"):
        lines.append(f"Kept when: {_criteria(inclusion, criterion)}")
    if exclusion := protocol.get("exclusion"):
        lines.append(f"Left out when: {_criteria(exclusion, criterion)}")
    strings = protocol.get("search_strings") or []
    noun = "string" if len(strings) == 1 else "strings"
    lines.append(f"{len(strings)} search {noun}{_where(protocol)}.")
    return lines


def _amendment_lines(protocol: dict[str, Any], earlier: dict[str, Any]) -> list[str]:
    """An amendment: why the plan changes, what changed against the version locked before it
    (the terms each concept gains or loses, a new concept, new search strings and sources), and
    whether the eligibility criteria and so the screening done so far stay."""
    lines = []
    reason = " ".join(str(protocol.get("amendment_reason") or "").split())
    head = f"Amendment to version {earlier.get('version')}"
    lines.append(f"{head}: {_clip(reason, 320)}" if reason else f"{head}.")
    before = {c.get("key"): c for _, c in _concepts(earlier)}
    for name, concept in _concepts(protocol):
        label, terms = concept.get("label", ""), concept.get("terms") or []
        old = before.get(concept.get("key"))
        if old is None:
            lines.append(f"New {name.lower()} {label}, searched as: {_term_list(terms, 5)}")
            continue
        added = [t for t in terms if t not in (old.get("terms") or [])]
        dropped = [t for t in old.get("terms") or [] if t not in terms]
        change = [
            f"now also searched as {', '.join(added)}" if added else "",
            f"no longer as {', '.join(dropped)}" if dropped else "",
        ]
        if added or dropped:
            lines.append(f"{name} {label}: " + "; ".join(filter(None, change)))
    strings = protocol.get("search_strings") or []
    new = [s for s in strings if s not in set(earlier.get("search_strings") or [])]
    noun = "string" if len(strings) == 1 else "strings"
    lines.append(f"{len(strings)} search {noun} ({len(new)} new){_where(protocol)}.")
    changed = [n for n in _KEPT_WHEN_LEFT_OUT if protocol.get(n) != earlier.get(n)]
    lines.append(
        "Changed: "
        + ", ".join(n.replace("_", " ") for n in changed)
        + ". Every record screened so far is screened again."
        if changed
        else "The question and the eligibility criteria stay; the records screened so far stay "
        "screened."
    )
    return lines


def describe_lock(_args: NoArgs) -> str:
    """The version the researcher is asked to lock, in plain words from its stored fields. A first
    version shows the plan; an amendment shows why and what changed against the version before it,
    the rest of the plan having been locked already. Fit to the question, so no line is cut."""
    ws = current_workspace()
    protocol = ws.get("protocol")
    if protocol is None:
        return ""
    # an amendment changes a plan locked before; a draft rewritten before any lock is still the
    # first plan
    version = protocol.get("version") or 1
    earlier = [
        p for p in ws.versions("protocol") if p.get("locked") and (p.get("version") or 0) < version
    ]
    if earlier:
        return "\n".join(_amendment_lines(protocol, earlier[-1]))
    for shown, criterion in _LOCK_DETAIL:
        text = "\n".join(_plan_lines(protocol, shown, criterion))
        if len(text) <= _LOCK_ROOM:
            break
    return text


def check_protocol(ws: Workspace) -> CheckResult:
    protocol = ws.get("protocol")
    if protocol is None:
        return CheckResult(False, "the protocol is not written yet")
    if not protocol.get("locked"):
        return CheckResult(False, "the protocol is written but not locked")
    return CheckResult(True)


def protocol_tools() -> list[HarnessTool]:
    write = Tool(
        "write_protocol",
        "Write the review protocol as a new version: question, PECO, exposure and outcome "
        "concepts (a label for the researcher, up to five English terms the field uses for "
        "it, and dataset columns when a dataset is given) and the inclusion and exclusion "
        "criteria. The literature is searched in English whatever language the run speaks, and "
        "only the terms are searched, never the label. Write the terms from the concept and its "
        "mechanism, never from a column name: synonyms (tutoring, private lessons, extra "
        "classes), the mechanism, an indirect relation, a neighbouring field. "
        "The PECO names the people twice: kind_of_person is the kind of person the "
        "field studies (for example secondary school students), with no country, school or "
        "course, and it is the only part of the population that excludes a paper; stratum "
        "(optional) is where the table at hand sits (for example learning Portuguese in "
        "Portugal) and is only a comment, never a reason to exclude. Word the inclusion and "
        "exclusion criteria with the kind of person alone, never the stratum. The screeners "
        "apply the criteria as "
        "written: a study design the inclusion criteria do not name is excluded, so name every "
        "design whose result bears on the relation (a trial of the exposure is evidence about "
        "it even when the table at hand is observational). "
        "Code composes the search strings from the English "
        "labels and terms of the concepts, asks every enabled source, and returns the strings; "
        "lenses add strings of your own, for a cell the terms do not reach. "
        "After screening it is an amendment: "
        "leave out question, peco, inclusion, exclusion and year_min to keep them as they are; "
        "once it is locked, new terms or sources keep the screening done so far, and a change of "
        "the eligibility criteria (even a reworded phrase) screens every record again.",
        WriteProtocolArgs,
        _write_protocol,
        mutates=True,
    )
    lock = Tool(
        "lock_protocol",
        "Lock the latest protocol version. A review round starts only on a locked protocol.",
        NoArgs,
        _lock_protocol,
        mutates=True,
    )
    return [
        HarnessTool(write, DRAFT_PROTOCOL.name),
        # the researcher who locks the plan reads it in the question, not only its name
        HarnessTool(lock, ACCEPT_PROTOCOL, describe=describe_lock),
    ]


#: The workspace object of the selection; it exists only once the select action ran, that is
#: once the researcher approved it (or its level let it run without a question).
SELECTED_SET = "selected_set"
#: The refusal of a protocol edit after the selection, with what to do instead.
FROZEN = (
    "a set of hypotheses is selected, so the protocol and the review it rests on are frozen: "
    "a new version, a new lock or another round would leave the screening, the cards and the "
    "evidence map that the set relies on stale. Leave an unmet review item as a gap of the "
    "review (call cannot_repair on it); to study a column that is in no concept, propose a "
    "hypothesis with basis question or theory, which needs no cell of the map"
)


def frozen_after_selection(action: ActionType, args: dict[str, Any]) -> str | None:
    """Refuse a new protocol version and a new lock once a selection is stored. A protocol edit
    can change the eligibility criteria, which screens every record again and drops the cards of
    records it no longer includes, and can rename the cells that the selection's not-studied
    targets name: either way the approved set would rest on evidence that is gone."""
    if action.name not in (DRAFT_PROTOCOL.name, ACCEPT_PROTOCOL, "hypothesis.review_round"):
        return None
    return FROZEN if current_workspace().get(SELECTED_SET) is not None else None
