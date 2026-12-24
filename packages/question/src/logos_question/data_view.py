"""What the question core reads of the data Workspace: the facts of its handoff package
(``logos_data.facts``), never its record; with the question Workspace's own decisions on top.

Nothing here is asked again of the researcher: a domain a person corrected, a role a person
confirmed and every look of the ledger come as the data core recorded them. What is missing is
said, so the ceiling can be lowered for it instead of guessed around.
"""

from __future__ import annotations

import ast
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from logos_data.facts import FACTS_VERSION
from logos_data.facts import facts as facts_of
from logos_data.kinds import NOT_PROBLEMS
from logos_data.objects import Look, Run
from logos_data.record import StudyRecord
from logos_question.objects import Decision

#: The stop where the researcher gives the domain (``phases.DOMAIN``).
DOMAIN = "domain"
#: The stop where the researcher marks a column as an attribute nobody can change.
ATTRIBUTE = "attribute"
#: The stop where a person says the order of the rows was verified (a date, a documented sort).
ROW_ORDER = "row_order"
#: The stop where it is settled whether a column is known before the outcome, for a column the data
#: stage left open and a question of this stage uses.
TIMING = "timing"
KNOWN_BEFORE, KNOWN_AFTER = "before", "after"
#: The stop where the researcher says what recorded values mean or how they were entered, when
#: they look wrong and the answer turns on them.
VALUES = "values"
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


#: The stop where the agent may note why a lead of the data handoff is not pursued.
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


#: a search for groups the outcome differs in, as its command names it, and the columns it took in;
#: co-occurrence rules never read the outcome, so a column only they took in was not searched
_MINED = re.compile(r"mining\.(subgroups)\(columns=(\[[^\]]*\])")


def searched(facts: Mapping[str, Any]) -> set[str] | None:
    """The columns some subgroup search of the data stage took in, read from the commands of its
    runs; None when it ran no such search. A column outside every search has no kept group
    because nobody looked for one, not because none was found."""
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
    """The columns a finding of the data handoff ties to the outcome that no subgroup search
    took in, neither the data stage's nor one this study ran (``question_analyse_data``):
    what the handoff leaves unexamined, for the question stage to search or to say why not."""
    from logos_data.objects import Run

    facts = getattr(record, "facts", None) or facts_of(record)
    scope = searched(facts) or set()
    mine = searched({"analyses": [{"command": r.command} for r in record.items(Run)]}) or set()
    return sorted(_tied(facts) - scope - mine)


def _tied(facts: Mapping[str, Any]) -> set[str]:
    """The columns a finding of the data handoff ties to the outcome, at the finding's own level."""
    outcome = {c for c, role in (facts.get("roles") or {}).items() if role == "outcome"}
    tied: set[str] = set()
    for f in facts.get("findings") or []:
        p_value = (f.get("statistics") or {}).get("p_value")
        level = (f.get("params") or {}).get("level")
        if f.get("reads_outcome") and p_value is not None and (level is None or p_value <= level):
            tied |= set(f.get("columns") or [])
    return tied - outcome


def left_out(record: StudyRecord, data: DataView) -> dict[str, bool | None]:
    """The columns the data handoff ties to the outcome that the main question, or before it is
    chosen every open one, predicts without, each with whether it is known before the outcome
    (None: nobody settled it). One known only after is rightly out. Empty unless one predicts."""
    from logos_question import proposals

    still = proposals.questions(record)
    chosen = [q for q in still if q.main and q.chosen_by]
    on = [q for q in chosen[-1:] or still if q.family == "predict"]
    if not on:
        return {}
    used = {c for q in on for columns in q.targets.values() for c in columns}
    facts = getattr(record, "facts", None) or facts_of(record)
    return {
        c: data.known_before.get(c)
        for c in sorted(_tied(facts) - used)
        if data.known_before.get(c) is not False
    }


#: The findings that say how the columns move with time or with each other, not with the outcome:
#: they open questions of when, how stable and through what.
_MOVES = ("drift", "change_point", "linear_combination", "co_missing")


def leads(record: StudyRecord) -> dict[str, str]:
    """What the data handoff found, each item a lead a question may rest on (id -> what it is):
    every pattern the data stage wrote, every finding whose test passed its own level (or that
    gives no level, in a package older than the level), every signal of how the columns move
    with time or together, and every subgroup or rule its mining runs kept, a rule found in both
    directions once. The thresholds are the engines' own; none is set here."""
    found = _leads(record)
    pairs: set[frozenset[str]] = set()
    out = {}
    for key, what in found.items():
        head, arrow, then = key.partition(" -> ")
        run, _, first = head.partition("#")
        if arrow:
            pair = frozenset((run, first, then))
            if pair in pairs:
                continue
            pairs.add(pair)
        out[key] = what
    return out


def _reversed(lead: str) -> str:
    """The other direction of a rule, the lead itself for anything else."""
    head, arrow, then = lead.partition(" -> ")
    run, _, first = head.partition("#")
    return f"{run}#{then} -> {first}" if arrow else lead


def unused_leads(record: StudyRecord) -> list[str]:
    """The leads no question, candidate answer or hypothesis of this study rests on: what is left
    of the package to open, said by code so nobody has to account for each."""
    from logos_question import hypothesis_candidates, proposals

    used = {r for q in proposals.questions(record) for r in q.refs}
    used |= {r for c in hypothesis_candidates.view(record) if c["current"] for r in c["refs"]}
    used |= {r for h in proposals.hypotheses(record) for r in h.grounds}
    return [k for k in leads(record) if not {k, _reversed(k)} & used]


def unused_by_part(record: StudyRecord) -> dict[str, dict[str, Any]]:
    """``unused_leads`` by the part of the package each is (``parts``), each part with how many
    and one of them in words: what is left to open, at a glance rather than as a list of ids."""
    words, held = leads(record), parts(record)
    out: dict[str, dict[str, Any]] = {}
    for lead in unused_leads(record):
        part = out.setdefault(held.get(lead, "pattern"), {"leads": 0, "ids": [], "one": ""})
        part["leads"] += 1
        part["ids"].append(lead)
        part["one"] = part["one"] or f"{lead}: {words.get(lead, '')}"
    return out


def on_columns(record: StudyRecord, columns: Any, cited: Any) -> dict[str, str]:
    """The leads of the data handoff (findings and patterns its own tests kept) on any column of
    ``columns`` (the outcome aside, which every finding on it shares) that ``cited`` does not
    name: what the data stage already found there, to cite or contrast rather than compute
    again. Said, never owed."""
    facts = getattr(record, "facts", None) or facts_of(record)
    outcome = {c for c, role in (facts.get("roles") or {}).items() if role == "outcome"}
    flat = columns.values() if isinstance(columns, Mapping) else [columns]
    wanted = {str(c) for group in flat for c in (group or [])} - outcome
    named = {str(r) for r in cited or []}
    named |= {_reversed(r) for r in named}
    words = leads(record)
    out: dict[str, str] = {}
    for item in [*(facts.get("findings") or []), *(facts.get("patterns") or [])]:
        key = str(item.get("id") or "")
        if key in words and key not in named and wanted & set(item.get("columns") or []):
            out[key] = words[key]
    return out


def package_ids(record: StudyRecord) -> set[str]:
    """Every item of the data handoff that has an id (a look, a limitation, an answer about
    timing as well as a finding): what a question may say it rests on."""
    facts = getattr(record, "facts", None) or facts_of(record)
    return {
        str(item["id"])
        for items in facts.values()
        if isinstance(items, list)
        for item in items
        if isinstance(item, Mapping) and item.get("id")
    }


def _leads(record: StudyRecord) -> dict[str, str]:
    """``leads``, each rule in the directions its run gives."""
    facts = getattr(record, "facts", None)
    if facts is None:
        facts = facts_of(record)
    out: dict[str, str] = {}
    scope = searched(facts) or set()
    outcome = {c for c, role in (facts.get("roles") or {}).items() if role == "outcome"}
    for p in facts.get("patterns") or []:
        out[p["id"]] = f"pattern on {', '.join(p.get('columns') or [])}: {p.get('description')}"
    for f in facts.get("findings") or []:
        if f.get("kind") in _MOVES and f.get("status") == "signal":
            out[f["id"]] = f"{f['kind']} on {', '.join(f.get('columns') or [])}"
            continue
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
            unsearched = sorted(set(f.get("columns") or []) - outcome - scope)
            if unsearched:
                out[f["id"]] += (
                    "; no subgroup search of the data stage took in "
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
    found |= {lead: "leads" for lead in _leads(record) if lead not in found}
    # what this stage computed itself on the pinned version (question_analyse_data)
    for run in record.items(Run):
        found.setdefault(run.id, "analyses")
        found |= {
            k: "leads"
            for k in _found(run.id, run.output or {})  # type: ignore[attr-defined]
            if k not in found
        }
    return found


def _scalars(values: Any) -> dict[str, Any]:
    """The numbers and words of a finding's statistics or counts, without the nested tables."""
    if not isinstance(values, Mapping):
        return {}
    return {k: v for k, v in values.items() if isinstance(v, (int, float, str, bool)) or v is None}


def package_map(record: StudyRecord) -> dict[str, Any]:
    """The whole data handoff at once, each item with its id, columns and numbers, so the study
    starts from all of it: the dictionary, every finding by kind (the outcome's relations, how
    columns move with time, change and with each other, their codes and limits), the patterns,
    the subgroups and rules the mining kept, the looks, the limitations and constraints, the
    timing settled and the directions the data stage left. ``read_input`` gives an item whole."""
    facts = getattr(record, "facts", None) or facts_of(record)
    by_kind: dict[str, list[dict[str, Any]]] = {}
    for f in facts.get("findings") or []:
        by_kind.setdefault(str(f.get("kind")), []).append({
            "id": f.get("id"), "columns": f.get("columns"), "status": f.get("status"),
            "part": f.get("part"), "reads_outcome": f.get("reads_outcome"),
            "counts": _scalars(f.get("counts")), "statistics": _scalars(f.get("statistics")),
        })  # fmt: skip
    mined = {}
    for a in facts.get("analyses") or []:
        mined |= _found(a["id"], a.get("output") or {})
    return {
        "dictionary": facts.get("dictionary") or [],
        "outcome": facts.get("outcome"),
        "roles": facts.get("roles") or {},
        "findings_by_kind": by_kind,
        "patterns": facts.get("patterns") or [],
        "mined": {k: v for k, v in mined.items() if k in leads(record) or " -> " not in k},
        "analyses": [
            {"id": a.get("id"), "command": str(a.get("command") or "").splitlines()[0][:200]}
            for a in facts.get("analyses") or []
        ],
        "looks": [
            {"id": x.get("id"), "check": x.get("check"), "columns": x.get("columns")}
            for x in facts.get("looks") or []
        ],
        "limitations": facts.get("limitations") or [],
        "constraints": facts.get("data_constraints") or [],
        "transformations": facts.get("transformations") or [],
        "timing": facts.get("timing") or [],
        "directions_left": facts.get("candidates") or [],
    }


def parts(record: StudyRecord) -> dict[str, str]:
    """Each lead of the data handoff (what its own tests kept) and each limitation, by the part
    of the package it is (a kind of finding, pattern, subgroup, rule), so what no question uses
    is seen."""
    facts = getattr(record, "facts", None) or facts_of(record)
    kind = {str(f["id"]): str(f.get("kind")) for f in facts.get("findings") or [] if f.get("id")}
    out = {
        k: "rule" if " -> " in k else "subgroup" if "#" in k else kind.get(k, "pattern")
        for k in leads(record)
    }
    out |= {str(x["id"]): "limitation" for x in facts.get("limitations") or [] if x.get("id")}
    return out


def unopened_parts(record: StudyRecord) -> list[str]:
    """The parts of the data handoff no open question rests on (a kind of finding, patterns,
    subgroups, rules, limitations): shown beside the questions, never owed."""
    from logos_question import proposals

    used = {r for q in proposals.questions(record) for r in q.refs}
    used |= {_reversed(r) for r in used}
    held = parts(record)
    opened = {held[r] for r in used if r in held}
    return sorted(set(held.values()) - opened)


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
    found = _leads(record)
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
SUGGESTION = "_candidate"


def issues_of(facts: Mapping[str, Any]) -> tuple[tuple[Issue, ...], frozenset[str]]:
    """The data stage's current findings that are problems of the data, and the checks it
    skipped."""
    found = facts.get("findings", [])
    skipped = frozenset(f["check"] for f in found if f["kind"] == "skipped")
    issues = tuple(
        Issue(f["id"], f["kind"], f["check"], tuple(f["columns"]), dict(f["counts"]))
        for f in found
        if f["kind"] not in NOT_PROBLEMS and not f["kind"].endswith(SUGGESTION)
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
    domain_by_person: bool  # given by the researcher, or by the assistant when they do not know
    looks: tuple[Look, ...] = ()
    candidates: tuple[CandidateQuestion, ...] = field(default=())
    #: The level the data stage's clean version reaches (exploration, analysis, confirmation),
    #: None while it has no clean version: the platform reads it from the data stage's handoff.
    readiness: str | None = None
    #: The researcher's latest answer per column to "is it known before the outcome?".
    known_before: dict[str, bool] = field(default_factory=dict)
    #: The columns of ``known_before`` the assistant settled by its own judgement, the researcher
    #: not knowing and no source saying, each with its reason.
    timing_judged: dict[str, str] = field(default_factory=dict)
    #: The columns whose timing the researcher does not know and the assistant has not decided.
    timing_unknown: frozenset[str] = frozenset()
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
    #: What the assistant decided on the row order, and why, when the researcher does not know.
    order_judged: str = ""
    #: The researcher's answer that the rows are not in time order.
    order_refused: str = ""
    #: Where the data stage read that the rows are in time order, with the passage it quotes;
    #: empty when it settled no order from a source.
    order_source: str = ""
    constraints: tuple[dict[str, Any], ...] = ()
    #: What the source says of each column, word for word, as the data stage checked it.
    quotes: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    #: How the data stage drew the part set aside (``facts["seal"]``), None with no seal.
    seal: Mapping[str, Any] | None = None

    @property
    def domain_known(self) -> bool:
        return self.domain is not None and (self.domain_by_person or self.certainty == "settled")

    def looks_of(self, columns: set[str]) -> list[str]:
        """The looks of the ledger that read any of ``columns``, by id."""
        return [look.id for look in self.looks if columns & set(look.columns)]


#: The latest analyses of the outcome this stage ran that the settled lines show, and how much
#: of each one's output: the rest is read with read_input.
PILOTS_SHOWN = 4
PILOT_CHARS = 500


#: how a line of a step of the data stage opens
CLEANED = "already applied to the rows by the data stage"


def cleaned(step: Mapping[str, Any]) -> str:
    """A step the data stage already applied to the rows, in one line."""
    params = ", ".join(f"{k} {v}" for k, v in (step.get("params") or {}).items())
    return (
        f"{CLEANED}: {step.get('kind')} on "
        f"{', '.join(step.get('columns') or [])}" + (f" ({params})" if params else "")
    )


def settled(record: StudyRecord, data: DataView) -> list[str]:
    """What is settled of the study's data, one line each, read by code from the record: the
    order of the rows, the part set aside and how it was drawn, every binding rule of the data
    stage, which columns are known before the outcome, what this stage's latest analyses of the
    outcome returned, and what each stop of this stage decided, "does not know" included. Read
    before each model call, so it holds however long the turn."""
    lines = [
        f"rows in time order: {data.order_source}"
        if data.order_source
        else "rows in time order: settled by a person"
        if data.order_verified
        else f"rows in time order, as you decided: {data.order_judged}"
        if data.order_judged
        else f"the rows are not in time order: {data.order_refused}"
        if data.order_refused
        else "rows in time order: no source settles it"
    ]
    if data.seal is not None:
        seal = data.seal
        lines.append(
            f"set aside, never opened here: {seal.get('confirmation_rows')} of {seal.get('rows')} "
            f"rows ({seal.get('label')}), drawn by {seal.get('method')}"
            + (f" on {', '.join(seal['columns'])}" if seal.get("columns") else "")
            + f"; the exploration rows are {seal.get('exploration_rows')}"
            + ("; the outcome was looked at before the seal" if seal.get("late") else "")
        )
        later = seal.get("method") == "by_time" or (
            seal.get("method") == "tail_by_order" and (data.order_source or data.order_verified)
        )
        if later:
            lines.append(
                "the set-aside rows come after every exploration row in time: a model fit on "
                "the exploration rows and tested on them is tested on a later period"
            )
    for c in data.constraints:
        if not c.get("binding"):
            continue
        value = c.get("value")
        why = value.get("reason") if isinstance(value, Mapping) else value
        lines.append(
            f"binding: {c.get('rule')}"
            + (f" ({', '.join(c['columns'])})" if c.get("columns") else "")
            + (f": {why}" if why else "")
        )
    if data.known_before:
        before = sorted(c for c, known in data.known_before.items() if known)
        after = sorted(c for c, known in data.known_before.items() if not known)
        lines.append(
            f"known before the outcome: {', '.join(before) or 'none settled'}; known only "
            f"after: {', '.join(after) or 'none settled'}"
        )
    if data.timing_unknown:
        lines.append(
            f"the researcher does not know whether these are known before the outcome: "
            f"{', '.join(sorted(data.timing_unknown))}. Decide it yourself, with your reason "
            "(question_record_answer, known false): not knowing is not a no"
        )
    if out := left_out(record, data):
        unsettled = [c for c, known in out.items() if known is None]
        lines.append(
            f"the data stage ties these to the outcome, but no question you predict with takes "
            f"them in: {', '.join(out)}. A result on a model without them may not hold for the "
            "model the researcher would use: take them in, or compare with and without them "
            "and say what changes"
            + (
                f". Nobody settled whether {', '.join(unsettled)} are known when the prediction "
                "is made: judge it at that moment (question_settle_timing, or ask); unsettled is "
                "not a reason to leave one out"
                if unsettled
                else ""
            )
        )
    pilots = [r for r in record.items(Run) if r.reads_outcome and r.output is not None]  # type: ignore[attr-defined]
    for r in pilots[-PILOTS_SHOWN:]:
        shown = json.dumps(r.output, ensure_ascii=False, separators=(",", ":"))  # type: ignore[attr-defined]
        lines.append(
            f"your analysis {r.id} on the exploration rows returned: "
            + (shown if len(shown) <= PILOT_CHARS else shown[:PILOT_CHARS] + "… (read_input)")
        )
    if pilots:
        lines.append(
            "a hypothesis predicts what these results show, or says why it departs from them"
        )
        if data.confirmation_rows:
            lines.append(
                f"the test has at most {data.confirmation_rows} rows set aside, read once: before "
                "you fix it, resample your analysis at that size to see how wide its interval "
                "would be and how often it would settle the size that matters. If it mostly ends "
                "undecided, say so with the number and choose a test that can decide, or tell the "
                "researcher what the rows can settle"
            )
    from logos_question import proposals, rules

    lines += [
        f"hypothesis {h.id}: {said}"
        for h in proposals.hypotheses(record)
        for said in rules.against_pilot(h)
    ]
    for step in (getattr(record, "facts", None) or {}).get("cleaning") or []:
        lines.append(cleaned(step))
    decided: dict[tuple[str, str], Decision] = {}
    for d in record.items(Decision):
        if d.stop != LEAD:  # type: ignore[attr-defined]
            decided[(d.stop, d.subject)] = d  # type: ignore[attr-defined,assignment]
    lines += [
        f"decided at {d.stop} on {d.subject}: "
        + (
            d.choice
            if d.known
            else f"the researcher does not know; you decided: {d.choice} (your reason: {d.reason})"
        )
        for d in decided.values()
    ]
    return lines


def _order_source(facts: Mapping[str, Any]) -> str:
    """Why the data stage says the rows are in time order, in its words and its source's: from
    the constraint it settled with a quoted passage, never from a seal that only kept the order."""
    for c in facts.get("data_constraints") or []:
        value = c.get("value")
        if c.get("kind") != "keep_row_order" or not isinstance(value, Mapping):
            continue
        quotes = [str(e["quote"]) for e in value.get("evidence") or [] if e.get("quote")]
        if quotes:
            return f"{value.get('reason')} (the source: {'; '.join(quotes)})"
    return ""


def _quotes(facts: Mapping[str, Any]) -> dict[str, tuple[str, ...]]:
    """The passages the data stage quoted for the meaning of each column."""
    out: dict[str, tuple[str, ...]] = {}
    for item in facts.get("dictionary") or []:
        if item.get("sourced") and item.get("quote"):
            out[item["column"]] = (*out.get(item["column"], ()), str(item["quote"]))
    return out


#: the first word of an answer that says no; the last two are answers stored before the core was
#: English only: a stored "no" about sensitive data must not turn into a yes
_REFUSAL_WORDS = frozenset({"no", "not", "none", "không", "khong"})
#: after "no" or "not", these say the matter is open, not that the answer is no
_OPEN_WORDS = frozenset(
    {"sure", "certain", "clear", "known", "documented", "stated", "recorded", "idea", "reason",
     "doubt", "source", "information"}
)  # fmt: skip


def says_no(choice: str) -> bool:
    """Whether an answer to a yes-or-no stop says no: "no", "No, it does not". Anything else, "not
    sure" or an empty answer, counts as yes."""
    words = choice.strip().lower().replace(",", " ").replace(".", " ").split()
    return bool(words) and words[0] in _REFUSAL_WORDS and not _OPEN_WORDS & set(words[1:2])


def left_open(choice: str) -> bool:
    """Whether an answer to a yes-or-no stop settles nothing: empty, "not sure", "I do not
    know"."""
    words = choice.strip().lower().replace(",", " ").replace(".", " ").split()
    return (
        not words
        or (words[0] in _REFUSAL_WORDS and bool(_OPEN_WORDS & set(words[1:2])))
        or words[0] in ("unsure", "unknown")
        or words[:3] in (["i", "do", "not"], ["i", "am", "not"])
        or words[:2] in (["i", "don't"], ["i'm", "not"], ["don't", "know"])
    )


def timing_columns(subject: str) -> list[str]:
    """The columns one timing answer is about: columns recorded together are asked once, their
    names separated by commas in the subject."""
    return [c.strip() for c in subject.split(",") if c.strip()]


def _known_before(facts: Mapping[str, Any], decisions: list[Any]) -> dict[str, bool]:
    """The data stage's timing answers, with what this stage settled for the columns it left
    open; its answer is never replaced here, and what is known replaces what was judged."""
    settled = {
        column: d.choice == KNOWN_BEFORE
        for known in (False, True)
        for d in decisions
        if d.stop == TIMING and d.known is known and d.choice in (KNOWN_BEFORE, KNOWN_AFTER)
        for column in timing_columns(d.subject)
    }
    return {**settled, **facts.get("known_before", {})}


def _timing_judged(facts: Mapping[str, Any], decisions: list[Any]) -> dict[str, str]:
    """The columns whose timing is the assistant's judgement, each with its reason."""
    timed = [
        (column, d)
        for d in decisions
        if d.stop == TIMING and d.choice in (KNOWN_BEFORE, KNOWN_AFTER)
        for column in timing_columns(d.subject)
    ]
    known = {column for column, d in timed if d.known} | set(facts.get("known_before", {}))
    return {column: d.reason for column, d in timed if column not in known}


def read(
    record: StudyRecord,
    readiness: str | None = None,
    facts: Mapping[str, Any] | None = None,
) -> DataView:
    """The data view: the data Workspace's ``facts`` (from its handoff package; by default read
    from ``record`` itself, where a test keeps both cores in one record) with this stage's own
    decisions on ``record``. A domain the researcher gave at this stage's own stop (``Decision``
    ``domain``), or the assistant gave because they do not know, stands: the data stage is not
    asked again."""
    if facts is None:
        facts = facts_of(record)
    if facts.get("facts_version") not in READS:
        raise ValueError(
            f"the data facts are of version {facts.get('facts_version')!r}, not one of {READS}"
        )
    context = facts.get("context") or {}
    decisions = list(record.items(Decision))
    given = [d for d in decisions if d.stop == DOMAIN and d.choice.strip()]  # type: ignore[attr-defined]
    domain, by_person = context.get("domain"), bool(context.get("by_person"))
    if given:
        domain, by_person = given[-1].choice, True  # type: ignore[attr-defined]
    ordered = next((d for d in reversed(decisions) if d.stop == ROW_ORDER), None)  # type: ignore[attr-defined]
    denied = ordered is not None and says_no(ordered.choice)  # type: ignore[attr-defined]
    said = f"{ordered.choice} ({ordered.reason})" if ordered else ""  # type: ignore[attr-defined]
    unsettled = ordered is not None and left_open(ordered.choice)  # type: ignore[attr-defined]
    seal = facts.get("seal")
    issues, skipped = issues_of(facts)
    return DataView(
        issues=issues,
        order_verified=bool(ordered and ordered.known and not denied and not unsettled),  # type: ignore[attr-defined]
        order_judged="" if denied or unsettled else said,
        order_refused=said if denied and ordered.known else "",  # type: ignore[union-attr]
        order_source=_order_source(facts),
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
        known_before=(known := _known_before(facts, decisions)),
        timing_judged=_timing_judged(facts, decisions),
        timing_unknown=frozenset(
            column
            for d in decisions
            if d.stop == TIMING and not d.known  # type: ignore[attr-defined]
            for column in timing_columns(d.subject)  # type: ignore[attr-defined]
            if column not in known
        ),
        distinct=dict(facts.get("distinct", {})),
        quotes=_quotes(facts),
        seal=seal,
        rows=None if seal is None else seal["rows"],
        confirmation_rows=None if seal is None else seal["confirmation_rows"],
        late_seal=None if seal is None else seal.get("late"),
        rows_seen=None if seal is None else seal.get("rows_seen"),
        attributes=frozenset(
            subject
            for subject, d in {
                d.subject: d for d in decisions if d.stop == ATTRIBUTE and d.known  # type: ignore[attr-defined]
            }.items()
            if not says_no(d.choice)  # type: ignore[attr-defined]
        ),
    )
