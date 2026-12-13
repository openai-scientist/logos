"""What the question core reads of the data Workspace: the facts of its handoff package
(``logos_data.facts``), never its record; with the question Workspace's own decisions on top.

Nothing here is asked again of the researcher: a domain a person corrected, a role a person
confirmed and every look of the ledger come as the data core recorded them. What is missing is
said, so the ceiling can be lowered for it instead of guessed around.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from logos_data.facts import FACTS_VERSION
from logos_data.facts import facts as facts_of
from logos_data.objects import Look, Run
from logos_data.record import StudyRecord
from logos_question.objects import Decision

#: The stop where the researcher gives the domain (``phases.DOMAIN``).
DOMAIN = "domain"
#: The stop where the researcher marks a column as an attribute nobody can change.
ATTRIBUTE = "attribute"
#: The stop where a person says the order of the rows was verified (a date, a documented sort).
ROW_ORDER = "row_order"
#: The versions of the data facts this stage reads: a package frozen at version 1 is still read,
#: its candidates by the key of their kind, its seal with no word on whether it came late.
READS = (1, FACTS_VERSION)


#: The topics of the data handoff whose items a candidate or a hypothesis may rest on.
EVIDENCE = ("analyses", "findings", "patterns")


def _looks(record: StudyRecord, facts: Mapping[str, Any]) -> tuple[Look, ...]:
    """The look ledger the question stands on: the data stage's looks in its handoff, and the
    looks this stage took itself on the exploration rows of the pinned version."""
    ledger = {x["id"]: Look.model_validate(x) for x in facts.get("looks", [])}
    for look in record.items(Look):
        ledger.setdefault(look.id, look)  # type: ignore[arg-type]
    return tuple(ledger.values())


#: The stop where the agent notes why a lead of the data handoff is not pursued.
LEAD = "lead"


def _where(where: Mapping[str, Any]) -> str:
    return " & ".join(f"{column}={value}" for column, value in where.items())


def _found(run_id: str, output: Mapping[str, Any]) -> dict[str, str]:
    """What a mining run found that its own test kept (``subgroups``, ``rules``), each as
    ``<run>#<condition>`` with its numbers."""
    out = {}
    for g in output.get("subgroups") or []:
        if isinstance(g, Mapping) and isinstance(g.get("where"), Mapping):
            rate = g.get("rate", g.get("mean"))
            out[f"{run_id}#{_where(g['where'])}"] = (
                f"subgroup {_where(g['where'])}: {g.get('rows')} rows, outcome {rate}, "
                f"p adjusted {g.get('p_adjusted')}"
            )
    for r in output.get("rules") or []:
        if isinstance(r, Mapping) and isinstance(r.get("if"), Mapping):
            rule = f"{_where(r['if'])} -> {_where(r.get('then') or {})}"
            out[f"{run_id}#{rule}"] = (
                f"rule {rule}: lift {r.get('lift')}, p adjusted {r.get('p_adjusted')}"
            )
    return out


#: a mining run of the data core, as its command names it, and the columns it searched
_MINED = re.compile(r"mining\.(subgroups|rules)\(columns=(\[[^\]]*\])")


def searched(facts: Mapping[str, Any]) -> set[str] | None:
    """The columns some subgroup or rule search of the data stage took in, read from the commands
    of its runs; None when it ran no such search. A column outside every search has no kept
    group because nobody looked for one, not because none was found."""
    found: set[str] | None = None
    for a in facts.get("analyses") or []:
        if m := _MINED.search(str(a.get("command") or "")):
            try:
                columns = ast.literal_eval(m.group(2))
            except (ValueError, SyntaxError):
                continue
            found = (found or set()) | {str(c) for c in columns}
    return found


def unsearched(record: StudyRecord) -> list[str]:
    """The columns a finding of the data handoff ties to the outcome that no subgroup or rule
    search took in, neither the data stage's nor one this study ran (``question_analyse_data``):
    what the handoff leaves unexamined, for the question stage to search or to say why not."""
    from logos_data.objects import Run

    facts = getattr(record, "facts", None) or facts_of(record)
    scope = searched(facts)
    if scope is None:
        return []
    outcome = {c for c, role in (facts.get("roles") or {}).items() if role == "outcome"}
    mine = searched({"analyses": [{"command": r.command} for r in record.items(Run)]}) or set()
    tied: set[str] = set()
    for f in facts.get("findings") or []:
        p_value = (f.get("statistics") or {}).get("p_value")
        level = (f.get("params") or {}).get("level")
        if f.get("reads_outcome") and p_value is not None and (level is None or p_value <= level):
            tied |= set(f.get("columns") or [])
    return sorted(tied - outcome - scope - mine)


def leads(record: StudyRecord) -> dict[str, str]:
    """What the data handoff found, each item a lead the question stage answers for (id ->
    what it is): every pattern the data stage wrote, every finding whose test passed its own
    level (or that gives no level, in a package older than the level), and every subgroup or
    rule its mining runs kept. The thresholds are the engines' own; none is set here."""
    facts = getattr(record, "facts", None)
    if facts is None:
        facts = facts_of(record)
    out: dict[str, str] = {}
    scope = searched(facts)
    outcome = {c for c, role in (facts.get("roles") or {}).items() if role == "outcome"}
    for p in facts.get("patterns") or []:
        out[p["id"]] = f"pattern on {', '.join(p.get('columns') or [])}: {p.get('description')}"
    for f in facts.get("findings") or []:
        p_value = (f.get("statistics") or {}).get("p_value")
        level = (f.get("params") or {}).get("level")
        if not f.get("reads_outcome") or p_value is None:
            continue
        # a package written before findings carried their level still hands each one over
        if level is None or p_value <= level:
            at = "" if level is not None else " (the package gives no test level)"
            out[f["id"]] = (
                f"{f.get('kind')} on {', '.join(f.get('columns') or [])}: p {p_value}{at}"
            )
            unsearched = sorted(set(f.get("columns") or []) - outcome - (scope or set()))
            if scope is not None and unsearched:
                out[f["id"]] += (
                    "; no subgroup or rule search of the data stage took in "
                    f"{', '.join(unsearched)}: having no kept group says nothing about it"
                )
    for a in facts.get("analyses") or []:
        out |= _found(a["id"], a.get("output") or {})
    return out


def evidence_ids(record: StudyRecord) -> dict[str, str]:
    """The items of the data handoff a claim may rest on (id -> topic): what the data stage
    computed (``analyses``), found and wrote up, read from the pinned package."""
    facts = getattr(record, "facts", None)
    if facts is None:
        facts = facts_of(record)
    found = {
        item["id"]: topic
        for topic in EVIDENCE
        for item in facts.get(topic) or []
        if isinstance(item, Mapping) and item.get("id")
    }
    found |= {lead: "leads" for lead in leads(record) if lead not in found}
    # what this stage computed itself on the pinned version (question_analyse_data)
    for run in record.items(Run):
        found.setdefault(run.id, "analyses")
        found |= {
            k: "leads"
            for k in _found(run.id, run.output or {})  # type: ignore[attr-defined]
            if k not in found
        }
    return found


def evidence_of(record: StudyRecord, ids: list[str]) -> dict[str, Any]:
    """The items of the data handoff named by ``ids``, whole, so a reader checks a claim on
    them: a pattern, a finding with its numbers, an analysis with its command and output, a
    subgroup or rule of a mining run by its line. An id the handoff does not hold is left out."""
    facts = getattr(record, "facts", None)
    if facts is None:
        facts = facts_of(record)
    items = {
        item["id"]: item
        for topic in EVIDENCE
        for item in facts.get(topic) or []
        if isinstance(item, Mapping) and item.get("id")
    }
    for run in record.items(Run):
        items.setdefault(
            run.id,
            {"id": run.id, "command": run.command, "output": run.output},  # type: ignore[attr-defined]
        )
    found = leads(record)
    for run in record.items(Run):
        found |= _found(run.id, run.output or {})  # type: ignore[attr-defined]
    return {
        ref: items[ref] if ref in items else found[ref]
        for ref in dict.fromkeys(ids)
        if ref in items or ref in found
    }


def _source(candidate: Mapping[str, Any]) -> str:
    """The pattern or look a candidate question came from, in any version of the facts."""
    return candidate.get("source") or candidate.get("pattern") or candidate["look"]


@dataclass(frozen=True)
class Issue:
    """A finding of the data stage's checks that a question built on the data must carry."""

    id: str
    kind: str
    check: str
    columns: tuple[str, ...]
    counts: dict


#: Finding kinds that are suggestions to the data stage, not problems of the data.
NOT_ISSUES = ("skipped",)
SUGGESTION = "_candidate"


def issues_of(facts: Mapping[str, Any]) -> tuple[tuple[Issue, ...], frozenset[str]]:
    """The data stage's current findings that are problems of the data, and the checks it
    skipped."""
    found = facts.get("findings", [])
    skipped = frozenset(f["check"] for f in found if f["kind"] == "skipped")
    issues = tuple(
        Issue(f["id"], f["kind"], f["check"], tuple(f["columns"]), dict(f["counts"]))
        for f in found
        if f["kind"] not in NOT_ISSUES and not f["kind"].endswith(SUGGESTION)
    )
    return issues, skipped


@dataclass(frozen=True)
class CandidateQuestion:
    """An open question a pattern of the exploration or a chart of the outcome raised, generated
    after looking: ``source`` is the pattern or the look it comes from."""

    text: str
    source: str
    columns: tuple[str, ...]
    looks: int


@dataclass(frozen=True)
class DataView:
    """The data a question can stand on. ``domain_known``: a person corrected the context, or the
    agent settled it (``certainty`` ``settled``); an uncertain domain only the agent read is not
    known, so the stage asks the researcher before any question that needs its meaning."""

    version: str | None
    columns: frozenset[str]
    roles: dict[str, str]
    confirmed: dict[str, str]
    domain: str | None
    certainty: str | None
    domain_by_person: bool
    looks: tuple[Look, ...] = ()
    candidates: tuple[CandidateQuestion, ...] = field(default=())
    #: The level the data stage's clean version reaches (exploration, analysis, confirmation),
    #: None while it has no clean version: the platform reads it from the data stage's handoff.
    readiness: str | None = None
    #: The researcher's latest answer per column to "is it known before the outcome?".
    known_before: dict[str, bool] = field(default_factory=dict)
    #: The distinct values the data stage counted per column (none for the outcome before the seal).
    distinct: dict[str, int] = field(default_factory=dict)
    #: The rows of the data, and those set aside for confirmation; None with no seal.
    rows: int | None = None
    confirmation_rows: int | None = None
    #: Whether the outcome was looked at before the seal, and the most rows a look read then:
    #: a late seal's part is set aside but no longer unseen. None when the package does not say
    #: (version 1).
    late_seal: bool | None = None
    rows_seen: int | None = None
    #: The columns the researcher marked as attributes nobody can change (sex, ethnicity, age).
    attributes: frozenset[str] = frozenset()
    #: What the data stage's checks found, and the checks it skipped (by check name).
    issues: tuple[Issue, ...] = ()
    skipped: frozenset[str] = frozenset()
    order_verified: bool = False
    constraints: tuple[dict[str, Any], ...] = ()

    @property
    def domain_known(self) -> bool:
        return self.domain is not None and (self.domain_by_person or self.certainty == "settled")

    def looks_of(self, columns: set[str]) -> list[str]:
        """The looks of the ledger that read any of ``columns``, by id."""
        return [look.id for look in self.looks if columns & set(look.columns)]


def read(
    record: StudyRecord,
    readiness: str | None = None,
    facts: Mapping[str, Any] | None = None,
) -> DataView:
    """The data view: the data Workspace's ``facts`` (from its handoff package; by default read
    from ``record`` itself, where a test keeps both cores in one record) with this stage's own
    decisions on ``record``. A domain the researcher gave at this stage's own stop (``Decision``
    ``domain``, known) stands as a domain a person confirmed: the data stage is not asked again."""
    if facts is None:
        facts = facts_of(record)
    if facts.get("facts_version") not in READS:
        raise ValueError(
            f"the data facts are of version {facts.get('facts_version')!r}, not one of {READS}"
        )
    context = facts.get("context") or {}
    decisions = list(record.items(Decision))
    given = [d for d in decisions if d.stop == DOMAIN and d.known and d.choice.strip()]  # type: ignore[attr-defined]
    domain, by_person = context.get("domain"), bool(context.get("by_person"))
    if given:
        domain, by_person = given[-1].choice, True  # type: ignore[attr-defined]
    seal = facts.get("seal")
    issues, skipped = issues_of(facts)
    return DataView(
        issues=issues,
        order_verified=any(d.stop == ROW_ORDER and d.known for d in decisions),  # type: ignore[attr-defined]
        skipped=skipped,
        version=facts.get("version"),
        columns=frozenset(facts.get("columns", [])),
        roles=dict(facts.get("roles", {})),
        confirmed=dict(facts.get("confirmed", {})),
        domain=domain,
        certainty=context.get("certainty"),
        domain_by_person=by_person,
        looks=_looks(record, facts),
        candidates=tuple(
            CandidateQuestion(c["text"], _source(c), tuple(c["columns"]), c["looks"])
            for c in facts.get("candidates", [])
        ),
        readiness=facts.get("readiness", readiness),
        constraints=tuple(facts.get("data_constraints", [])),
        known_before=dict(facts.get("known_before", {})),
        distinct=dict(facts.get("distinct", {})),
        rows=None if seal is None else seal["rows"],
        confirmation_rows=None if seal is None else seal["confirmation_rows"],
        late_seal=None if seal is None else seal.get("late"),
        rows_seen=None if seal is None else seal.get("rows_seen"),
        attributes=frozenset(
            d.subject
            for d in decisions
            if d.stop == ATTRIBUTE and d.known  # type: ignore[attr-defined]
        ),
    )
