"""Which of the threats to validity the Writing Bank ties to this study apply to it, read against
the record, and which the record checks, and how fully.

The bank ties threats to the design the researcher chose and to the steps of the paper. A threat
of the design is knowledge of where a claim of such a study can be wrong, not a finding about
this one: whether it applies is read from the record. A reader goes through each threat and says
whether it applies (``yes``, ``no``, ``unclear``), on a ground of the record it names by id (a
ledger key, a check, a field of the study), which way the result would move if the threat holds,
and which checks of the record test it. For a draft entry it says too whether the entry's own
reasoning stands for a study of this kind. It may name a threat the list lacks, with the same
ground; that is a proposal for the bank. The facts code computed from the record that the bank's
signals of a threat name (``threat_signals``) are given with the threat: a threat whose signal
holds is not read "no" on a ground that leaves the fact out.

Code keeps only what the record holds: a ``yes`` or ``no`` that cites nothing the record holds is
``unclear``, and a check is kept only when it is one the record holds. A second reader, who did
not write the reading, says whether the cited record gives the answer (a ``no`` the record does
not rule out, or an answer that mistakes whether an analysis addressed the threat for whether it
applies, it does not bear out), and whether each check tests the threat's mechanism as its
mitigation says (``tests``), tests a part of it (``partly``, with what stays untested), or does
not. A check that bounds a threat without ruling it out (a sensitivity analysis) tests it in
part. A reading the second reader does not bear out is ``unclear``; a check
it does not find testing the mechanism is dropped.

What each answer does, by the entry's status:

- applies, and no check tests it fully: a limitation the paper states, with the direction and
  what the checks left untested; a bank-approved one is also a matter the researcher must
  decide at the lock when the plan states it nowhere;
- does not apply: set aside, with the ground;
- unclear: an item of the checklist the paper ships with, as a suggestion; a bank-approved one
  is put to the researcher at the lock.

A draft entry never applies because it is listed, and the paper never cites the bank's entry as
its authority: a limitation is worded as the study's own reasoning on the record's ground.
"""

from __future__ import annotations

import re
from typing import Any, ClassVar, Literal

from pydantic import BaseModel, Field

from logos_writing.parallel import side_by_side
from logos_writing.threat_signals import RECORD_KEY, holding, study_facts

#: How many threats one reader reads.
THREATS_A_CALL = 5

THREAT_READ = """\
You read the threats to validity a Writing Bank ties to a study's design and to the steps of its
paper, against the study's record, as a methodologist reviewing the study would.

For each threat, say whether it applies to this study:
- "yes" when the record shows the conditions its mechanism needs;
- "no" when the record rules those conditions out. A record that says nothing of them does not
  rule them out: that is "unclear";
- "unclear" when the record does not say.
Whether a threat applies is a question about the study (how its data were gathered, who its rows
are, when each column was recorded, how its claim will be used), not about whether an analysis
addressed it: a threat an analysis checks still applies. The design the study chose
("bank_design": how the exposure was assigned, what the design supports and cannot support) is
part of the record.

"ground": what of the record the answer rests on, in the record's own words; never what you know
of other studies. "refs": the ids the ground cites, each one the record holds: a ledger key, the
id of one of "checks", or a field of "study" or "bank_design" by its dotted path
("protocol.population", "assurance.conditions.1", "case.intent", "bank_design.0.assignment"). A
"yes" or "no" that cites nothing the record holds is read as "unclear".

"checks": the ids of "checks" whose result tests this threat's mechanism, the way its mitigation
says, fully or in part; empty when none does. A check rules a threat out only when its result
shows the mechanism cannot change the claim; one that bounds it (a sensitivity analysis says how
strong the mechanism would have to be to change the claim, not that it is absent) tests it in
part, and the threat stays a limitation. An analysis is no check of a threat just because it exists:
adjusting for measured covariates does not test confounding by unmeasured ones, and the main
analysis does not test its own power. A check that tests part of the mechanism counts; say in
"why" which part.

"direction": if the threat holds, which way it moves the result (toward no effect, away from it,
either way) and why, in one sentence; "unknown" when the record cannot say. "bears_on": the ids
of the hypotheses of "study" whose result the threat could change if it holds (a threat of how
one exposure was measured bears on that exposure's hypothesis only); empty when it bears on
every one.

A threat's "signals", when given, are conditions on facts of the study that code computed from
the record and that hold for it ("value": the fact's value; "means": what it shows). They show
the threat may apply, never that it does. "facts" holds every fact code computed; cite one by
"signals.<fact>". A threat whose signal holds is "no" only on a ground that says why that fact
does not bring its mechanism about in this study, with the fact in refs.

A threat whose status is "draft" is a suggestion of where to look: read it as any other; it never
applies because it is listed. For a draft entry, say also in "entry_holds" whether its own
reasoning stands for a study of this kind (false when its mechanism cannot occur in a study of
this design), and why in "entry_note".

"researcher_comments", when given, are what the researcher said at the claims lock: a reading
they change, with their reason, is read again on that reason, which you cite by the ref
"researcher"; the record still decides, so a reason the record contradicts does not stand.

"added": a threat the list lacks that the record shows applies to this study, with its name, its
mechanism, the check that would test it ("mitigation"), and ground, refs, checks and direction as
above. Only a threat the record bears out; an empty list is a good answer. The threats of
"listed_elsewhere" are read beside you: never add one of them. When "adds" is false, another reader
looks for what the list lacks: leave "added" and "added_standards" empty.

"added_standards": a reporting guideline that a study of this kind is asked to follow (by its
name) which the design's entries ("bank_design") do not name, with "why" it applies and its
ground and refs as above. Only one the record bears out; an empty list is a good answer."""

SECOND_READ = """\
You check another reader's reading of threats to validity against the same record, as a second
methodologist who did not write it. Give one verdict for every item of "verdict_on" (threats of
the list by id; the threats and the reporting guidelines the reader added, by name; checked by
code). For each reading:
- "reading": "agree" when the record its refs cite gives its answer; "disagree" when it does
  not, when a "no" rests on the record saying nothing of the threat's conditions, or when the
  answer mistakes whether an analysis addressed the threat for whether the threat applies, or
  when a "no" on a threat whose signal holds does not show why that fact leaves its mechanism
  out;
- "checks": for each check the reading names, "tests" when the check's result rules the threat's
  mechanism out for the claims it bears on (or shows it cannot change them); "partly" when the
  check bounds the mechanism without ruling it out, tests only part of it, or covers only some of
  the claims (say in "untested" what stays open). A sensitivity analysis that says how strong the
  mechanism would have to be to change a result bounds it: "partly".
  A check done the way the mitigation says is not by that alone a check that rules the threat
  out. "not" when it does not test the mechanism;
- "entry_holds": for a draft entry, whether its own reasoning stands for a study of this kind;
- a reporting guideline the reader added (kind "reporting guideline"): "agree" when the record
  shows the study is of the kind the guideline covers, and the design's entries do not name it.
Say why, from the record."""

Applies = Literal["yes", "no", "unclear"]
Coverage = Literal["full", "partial", "none"]


class ThreatReading(BaseModel):
    threat: str = Field(description="The threat's id")
    applies: Applies
    ground: str = Field(default="", max_length=500)
    refs: list[str] = Field(default_factory=list, description="Ids of the record the ground cites")
    checks: list[str] = Field(default_factory=list, description="Ids of checks that test it")
    direction: str = Field(default="", max_length=300)
    bears_on: list[str] = Field(default_factory=list, description="Hypothesis ids")
    entry_holds: bool = True
    entry_note: str = Field(default="", max_length=300)
    why: str = Field(default="", max_length=400)


class AddedThreat(BaseModel):
    name: str = Field(min_length=3, max_length=120)
    mechanism: str = Field(min_length=10, max_length=500)
    mitigation: str = Field(min_length=5, max_length=400)
    ground: str = Field(min_length=5, max_length=500)
    refs: list[str] = Field(default_factory=list)
    checks: list[str] = Field(default_factory=list)
    direction: str = Field(default="", max_length=300)
    bears_on: list[str] = Field(default_factory=list, description="Hypothesis ids")


class AddedStandard(BaseModel):
    name: str = Field(min_length=3, max_length=120)
    why: str = Field(min_length=10, max_length=400)
    ground: str = Field(min_length=5, max_length=500)
    refs: list[str] = Field(default_factory=list)


class ThreatRead(BaseModel):
    readings: list[ThreatReading]
    added: list[AddedThreat] = Field(default_factory=list)
    added_standards: list[AddedStandard] = Field(default_factory=list)


class CheckVerdict(BaseModel):
    check: str
    tests: Literal["tests", "partly", "not"]
    untested: str = Field(default="", max_length=300)


class SecondVerdict(BaseModel):
    threat: str = Field(description="The threat's id, or an added threat's name")
    reading: Literal["agree", "disagree"]
    checks: list[CheckVerdict] = Field(default_factory=list)
    entry_holds: bool = True
    why: str = Field(default="", max_length=400)


class SecondRead(BaseModel):
    ENTRIES: ClassVar = ("verdicts", "threat")

    verdicts: list[SecondVerdict]


def evalue_id(comparison_id: str) -> str:
    """The id of the E-value check of one comparison."""
    return f"evalue:{comparison_id}"


def check_catalogue(pkg: Any) -> list[dict[str, Any]]:
    """Every check of the record a reading may name, with what it is and what it changes: the
    analyses (planned, or added after the lock), the comparisons (each robustness fork with what
    it changes), the assumption checks of the analyses, and the sensitivity of each comparison to
    unmeasured confounding (E-value). No result number: those reach the reader by the ledger."""
    spec = pkg.protocol.specification
    res = pkg.results
    out: list[dict[str, Any]] = [
        {
            "id": a.analysis_id,
            "kind": f"analysis, {'planned secondary' if a.secondary else a.analysis_class}",
            "estimand": a.estimand,
            "method": a.method,
            "multiplicity": getattr(a, "multiplicity", None),
        }
        for a in spec.analyses
    ]
    out += [
        {
            "id": a.analysis_id,
            "kind": f"analysis, {a.analysis_class}, added after the lock",
            "estimand": a.estimand,
            "method": a.method,
            "reason": getattr(a, "reason", None),
        }
        for a in res.added_analyses
    ]
    out += [
        {
            "id": c.comparison_id,
            "kind": f"comparison, {c.role}",
            "of": c.analysis_id,
            "label": c.label,
            "method": c.method,
            "changes": getattr(c, "note", None),
        }
        for c in res.comparisons
    ]
    out += [
        {
            "id": c.check_id,
            "kind": "assumption check",
            "of": c.analysis_id,
            "assumption": c.assumption,
            "status": c.status,
        }
        for c in res.checks
    ]
    out += [
        {
            "id": evalue_id(s.comparison_id),
            "kind": "sensitivity to unmeasured confounding (E-value)",
            "of": s.comparison_id,
            "status": s.status,
            "contrast": s.contrast,
            "reason": s.reason,
            "ledger": [k for k in evalue_keys(s.comparison_id) if s.status == "computed"],
        }
        for s in getattr(res, "confounding_sensitivity", [])
    ]
    return out


def evalue_keys(comparison_id: str) -> tuple[str, str]:
    """The ledger keys of one comparison's E-values: for the estimate, and for the interval's
    limit nearest the null."""
    return (f"{comparison_id}.evalue", f"{comparison_id}.evalue-limit")


#: The names the record and its ledger go under in a reader's task.
STUDY = "study"
LEDGER = "ledger"


def _walks(parts: list[str], record: dict[str, Any]) -> bool:
    node: Any = record
    for part in parts:
        if isinstance(node, dict) and part in node:
            node = node[part]
        elif isinstance(node, list) and part.isdigit() and int(part) < len(node):
            node = node[int(part)]
        else:
            return False
    return node not in (None, "", [], {})


def resolves(path: str, record: dict[str, Any]) -> bool:
    """Whether a dotted path names a field the record holds (a list item by its index). A path
    names the same field with the task's name for the record before it, or under a parent the
    field does not have: ``study.case.intent`` is ``case.intent``, and ``protocol.deviations``
    is the study's ``deviations``."""
    parts = path.split(".")
    if parts[0] == STUDY and STUDY not in record:
        parts = parts[1:]
    return any(_walks(parts[n:], record) for n in range(len(parts)))


def ledger_key(ref: str) -> str:
    """The ledger key a ref names when it copies the ledger's line (``key = value (label)``) or
    sets the task's name for the ledger before the key."""
    key = ref.split(" = ")[0].strip()
    for lead in (f"{STUDY}.", f"{LEDGER}:", f"{LEDGER}."):
        if key.startswith(lead):
            key = key[len(lead) :].strip()
    return key


def held_refs(refs: list[str], record: dict[str, Any], ledger: Any, ids: set[str]) -> list[str]:
    """The refs of a reading the record holds: ledger keys, check ids and fields of the study;
    the ledger itself, by the name the task gives it, when it holds a value."""
    whole = (LEDGER, f"{STUDY}.{LEDGER}")
    return [
        r
        for r in refs
        if r in ledger
        or r in ids
        or ledger_key(r) in ledger
        or (r in whole and bool(ledger))
        or resolves(r, record)
    ]


def read_problems(
    out: ThreatRead,
    threats: list[dict[str, Any]],
    ids: set[str],
    record: dict[str, Any],
    ledger: Any,
    hypotheses: set[str] | None = None,
    signs: dict[str, list[dict[str, Any]]] | None = None,
    named: frozenset[str] = frozenset(),
) -> list[str]:
    """What code checks of a reading: each threat read once, a ground and refs the record holds
    for every answer that is not "unclear", a "no" on a threat whose signal holds that cites the
    fact (``signs``: the holding signals by threat), and checks that are checks of the record.
    ``named``: the other ids the record gives (its flags, deviations and hypotheses), which a
    ground may cite as it cites a check."""
    wanted = [t["id"] for t in threats]
    said = [r.threat for r in out.readings]
    hypotheses = hypotheses if hypotheses is not None else set()
    problems = [f"read threat {t}" for t in wanted if t not in said]
    problems += [f"{t} is not one of the threats given" for t in said if t not in wanted]
    problems += [f"{t} is read twice" for t in dict.fromkeys(said) if said.count(t) > 1]
    for r in [*out.readings, *out.added]:
        name = getattr(r, "threat", None) or r.name
        answer = getattr(r, "applies", "yes")
        if answer != "unclear" and not r.ground.strip():
            problems.append(f"{name}: give the ground in the record for '{answer}'")
        if answer != "unclear":
            gone = [x for x in r.refs if x not in held_refs([x], record, ledger, ids | named)]
            if not r.refs:
                problems.append(
                    f"{name}: name in refs what of the record the ground cites, or answer 'unclear'"
                )
            elif gone:
                problems.append(
                    f"{name}: the record holds no {', '.join(gone)}; cite a ledger key, the id "
                    "of a check, flag, deviation or hypothesis, or a field of the study by its "
                    "dotted path"
                )
        held = (signs or {}).get(name) or []
        if answer == "no" and held and not {x["ref"] for x in held} & set(r.refs):
            problems.append(
                f"{name}: the record shows {held[0]['means'].rstrip('.').lower()} "
                f"({held[0]['ref']} = {held[0]['value']}); say in the ground why that does not "
                f"bring the threat about here, citing {held[0]['ref']}, or answer 'yes' or "
                "'unclear'"
            )
        foreign = [h for h in getattr(r, "bears_on", []) if hypotheses and h not in hypotheses]
        if foreign:
            problems.append(
                f"{name}: {', '.join(foreign)} is no hypothesis of the study; name hypothesis ids "
                "in bears_on, or leave it empty"
            )
        wrong = [c for c in r.checks if c not in ids]
        if wrong:
            problems.append(
                f"{name}: {', '.join(wrong)} is no check of the record; name one of 'checks', or "
                "leave checks empty"
            )
    return problems


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def read_threats(
    ask,
    ctx,
    threats: list[dict[str, Any]],
    study: dict[str, Any],
    evidence: Any,
    designs: list[dict[str, Any]] = (),
    ledger_lines: list[str] = (),
    comments: list[Any] = (),
    standards: list[dict] | None = None,
) -> list[dict]:
    """The table of the threats: each threat (and each the reader added), whether it applies and
    on what ground, the checks of the record that test it and how fully, which way it would move
    the result, whether a second reader agreed, and the bank's status of the entry. ``ask``: the
    stage's structured call; ``evidence``: the package and its ledger; ``designs``: the bank's
    entries of the study's design; ``comments``: the researcher's comments at the claims lock.
    Empty with no threat to read."""
    if not threats:
        return []
    pkg, ledger = evidence.pkg, evidence.ledger
    catalogue = check_catalogue(pkg)
    ids = {c["id"] for c in catalogue}
    hypotheses = {h.hypothesis_id for h in pkg.protocol.specification.hypotheses}
    named = frozenset(
        {f.flag_id for f in pkg.results.flags}
        | {d.deviation_id for d in pkg.protocol.deviations}
        | hypotheses
    )
    facts = study_facts(pkg)
    signs = {t["id"]: holding(t, facts) for t in threats}
    record = {
        **study,
        "bank_design": list(designs),
        "researcher": list(comments),
        RECORD_KEY: facts,
    }
    # The reader is given the signals that hold, with the fact's value, not the bank's conditions.
    given = [{k: v for k, v in t.items() if k != "signals"} for t in threats]
    for t in given:
        if signs[t["id"]]:
            t["signals"] = signs[t["id"]]
    task = {
        "kind": "threat_read",
        "facts": facts,
        STUDY: study,
        "bank_design": list(designs),
        "checks": catalogue,
        LEDGER: list(ledger_lines),
        **({"researcher_comments": list(comments)} if comments else {}),
    }
    # Each threat is read against the record, never against another threat: they are read in
    # parts, at once, each by its reader and then its second reader; the first part's reader also
    # looks for what the whole list lacks.
    parts = [
        list(range(n, min(n + THREATS_A_CALL, len(threats))))
        for n in range(0, len(threats), THREATS_A_CALL)
    ]

    def read(k: int, places: list[int]):
        mine = [threats[i] for i in places]
        elsewhere = [t.get("name") or t["id"] for i, t in enumerate(threats) if i not in places]

        def job() -> tuple[ThreatRead, list[SecondVerdict]]:
            part = {
                **task,
                "threats": [given[i] for i in places],
                "listed_elsewhere": elsewhere,
                "adds": k == 0,
            }
            first, _ = ask(
                ctx,
                f"threat-read-{k + 1}",
                role="stage",
                system=THREAT_READ,
                task=part,
                schema=ThreatRead,
                check=lambda o, final: read_problems(
                    o, mine, ids, record, ledger, hypotheses, signs, named
                ),
            )
            wanted = {t["id"] for t in mine}
            first = first.model_copy(
                update={
                    "readings": [r for r in first.readings if r.threat in wanted],
                    **({} if k == 0 else {"added": [], "added_standards": []}),
                }
            )
            shown = [
                *(r.model_dump(mode="json") for r in first.readings),
                *({"threat": a.name, **a.model_dump(mode="json")} for a in first.added),
                *(
                    {"threat": s.name, "kind": "reporting guideline", **s.model_dump(mode="json")}
                    for s in first.added_standards
                ),
            ]
            second, _ = ask(
                ctx,
                f"threat-read-check-{k + 1}",
                role=ctx.settings.verify_model_role,
                system=SECOND_READ,
                task={
                    **part,
                    "kind": "threat_read_check",
                    "readings": shown,
                    "verdict_on": [r["threat"] for r in shown],
                },
                schema=SecondRead,
                check=lambda o, final: [
                    f"give a verdict on {r['threat']}"
                    for r in shown
                    if r["threat"] not in {v.threat for v in o.verdicts}
                ],
            )
            return first, list(second.verdicts)

        return job

    answers = side_by_side(ctx, [read(k, x) for k, x in enumerate(parts)])
    readings = {r.threat: r for first, _ in answers for r in first.readings}
    added = {f"new.{_slug(a.name)}": a for first, _ in answers for a in first.added}
    proposed = {s.name: s for first, _ in answers for s in first.added_standards}
    verdicts = {v.threat: v for _, got in answers for v in got}
    table = [
        _row(t, readings.get(t["id"]), verdicts.get(t["id"]), record, ledger, ids, hypotheses)
        | {"signals": signs[t["id"]]}
        for t in threats
    ]
    for tid, a in added.items():
        entry = {
            "id": tid,
            "name": a.name,
            "status": "proposed",
            "verification": "unverified",
            "tied_to": [],
            "mechanism": a.mechanism,
            "mitigation": a.mitigation,
        }
        reading = ThreatReading(
            threat=tid,
            applies="yes",
            ground=a.ground,
            refs=a.refs,
            checks=a.checks,
            direction=a.direction,
            bears_on=a.bears_on,
        )
        table.append(_row(entry, reading, verdicts.get(a.name), record, ledger, ids, hypotheses))
    if standards is not None:
        for name, s in proposed.items():
            v = verdicts.get(name)
            if v and v.reading == "agree" and held_refs(s.refs, record, ledger, ids):
                standards.append({"name": name, "why": s.why, "ground": s.ground, "refs": s.refs})
    return table


def standard_items(standards: list[dict]) -> list[str]:
    """The reporting guidelines a reader found apply that the bank does not tie to the design:
    checklist suggestions, and proposals to the bank."""
    return [
        f"A reporting guideline the bank does not tie to this design may apply ({s['ground']}): "
        f"{s['name']}. {s['why']} Proposed to the bank."
        for s in standards
    ]


def _row(
    t: dict[str, Any],
    r: ThreatReading | None,
    v: SecondVerdict | None,
    record: dict[str, Any],
    ledger: Any,
    ids: set[str],
    hypotheses: set[str] = frozenset(),
) -> dict[str, Any]:
    """One threat's line of the table, from the first reading and the second reader's verdict.
    ``hypotheses``: the study's hypothesis ids, the only ones a threat may bear on."""
    agreed = bool(v and v.reading == "agree")
    refs = held_refs(r.refs, record, ledger, ids) if r is not None else []
    applies: str = "unclear"
    why = ""
    if r is None:
        why = "not read"
    elif r.applies != "unclear" and not refs:
        why = "the ground cites nothing the record holds"
    elif not agreed:
        why = (v.why if v else "") or "no second reader bore the reading out"
    else:
        applies = r.applies
        why = r.why
    draft = t.get("status") != "approved"
    holds = r is None or not draft or (r.entry_holds and (v is None or v.entry_holds))
    if agreed and not holds:
        applies = "no"
        why = r.entry_note or (v.why if v else "") or "the entry's reasoning does not stand here"
    judged = {c.check: c for c in (v.checks if v else [])}
    kept = [
        c
        for c in dict.fromkeys(r.checks if r is not None else [])
        if c in ids and c in judged and judged[c].tests != "not"
    ]
    full = [c for c in kept if judged[c].tests == "tests"]
    coverage: Coverage = "full" if full else "partial" if kept else "none"
    untested = "; ".join(
        judged[c].untested for c in kept if judged[c].tests == "partly" and judged[c].untested
    )
    return {
        "threat": t["id"],
        "name": t.get("name"),
        "status": t.get("status"),
        "verification": t.get("verification"),
        "tied_to": t.get("tied_to", []),
        "mechanism": t.get("mechanism"),
        "mitigation": t.get("mitigation"),
        "applies": applies,
        "read": r.applies if r is not None else None,
        "ground": r.ground if r is not None else "",
        "refs": refs,
        "checks": kept,
        "coverage": coverage,
        "untested": untested,
        "direction": r.direction if r is not None else "",
        "bears_on": [h for h in (r.bears_on if r is not None else []) if h in hypotheses],
        "second_reader": "agree" if agreed else "disagree" if v else "none",
        "entry_holds": holds,
        "why": why or "",
    }


def unchecked(table: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The threats that apply and that no check of the record tests fully: the limitations the
    paper states."""
    return [t for t in table if t["applies"] == "yes" and t["coverage"] != "full"]


def bearing(table: list[dict[str, Any]], hypotheses: set[str]) -> list[dict[str, Any]]:
    """The threats that apply, with no check testing them fully, that bear on any of these
    hypotheses (a threat whose reading names none bears on every one), gravest first: none of
    them checked before one checked in part, a bank-approved entry before a draft."""
    found = [
        t for t in unchecked(table) if not t.get("bears_on") or set(t["bears_on"]) & hypotheses
    ]
    return sorted(
        found,
        key=lambda t: (t["coverage"] != "none", t.get("status") != "approved"),
    )


def strongest(table: list[dict[str, Any]], hypothesis: str) -> dict[str, Any] | None:
    """The other explanation a finding of this hypothesis must meet first: the gravest threat
    that bears on it."""
    found = bearing(table, {hypothesis})
    return found[0] if found else None


def undecided(table: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The threats the record cannot say apply or not: checklist items, put to the researcher at
    the lock when the bank approved the entry."""
    return [t for t in table if t["applies"] == "unclear"]


def statement_id(threat_id: str) -> str:
    """The limitation statement of an unchecked threat: ``LIM-threat-<name of its id>``."""
    return "LIM-threat-" + re.sub(r"[^A-Za-z0-9]+", "-", threat_id.split(".", 1)[-1]).strip("-")


#: A field of the study whose limit the record states itself, with the statement that states it.
FIELD_LIMITS = {"protocol.exclusion_rule": "LIM-exclusion"}
_CONDITION = re.compile(r"assurance\.conditions\.(\d+)(?:\.|$)")


def stating(refs: list[str], limits: set[str], carrying: dict[str, str] | None = None) -> list[str]:
    """The record's own limitation statements a reading cites (``limits``: the limitation
    statements the record gives): a condition of the evidence by its place in the assurance, a
    violated check, a deviation or a flag by its id, the exclusion rule by its field. A threat
    whose ground is one of them is that limitation read as a threat: the paper states it once.
    ``carrying``: the statement of each obligation, for a condition a flag's statement says."""
    out: list[str] = []
    for ref in refs:
        ref = ref.removeprefix(f"{STUDY}.")
        found = _CONDITION.match(ref)
        if found:
            place = str(int(found.group(1)) + 1)  # the record numbers its conditions from one
            lead = "LIM-condition-"
            out += [
                x
                for x in sorted(limits)
                if x.startswith(lead) and place in x.removeprefix(lead).split("-")
            ]
            out += [
                sid
                for o, sid in (carrying or {}).items()
                if o.startswith("condition-")
                and place in o.removeprefix("condition-").split("-")
                and sid in limits
            ]
        elif FIELD_LIMITS.get(ref) in limits:
            out.append(FIELD_LIMITS[ref])
        elif f"LIM-{ref}" in limits:
            out.append(f"LIM-{ref}")
    return list(dict.fromkeys(out))


def stated_in(t: dict[str, Any]) -> str:
    """The limitation statement that states an unchecked threat: the record's own limitation
    its reading cites (``stated_by``), else the threat's own (``statement_id``)."""
    return (t.get("stated_by") or [statement_id(t["threat"])])[0]


#: What opens the check that would test a threat, at the end of what its limitation says.
WOULD_TEST = "What would test it:"
#: The ids of hypotheses and analyses a judge names, which tell apart answers that say one thing.
ANY_ID = re.compile(r"\b[A-Z]{1,3}\d+(?:-[A-Za-z0-9]+)*\b")


def left_open(untested: str) -> str:
    """What the checks leave open, each point once: a judge answers for each check, so one point
    comes back for H1, H2 and H3 in turn."""
    points: dict[str, str] = {}
    for point in re.split(r"\.?\s*;\s*", untested.strip().rstrip(".")):
        if point:
            words = " ".join(sorted(set(re.findall(r"[a-z]{4,}", ANY_ID.sub("", point).lower()))))
            points.setdefault(words, point)
    return "; ".join(points.values())


def limitation_text(t: dict[str, Any], ledger: Any = ()) -> str:
    """The limitation a threat that applies states, for the statement writer to word: what can be
    wrong and why, on the ground the record gives, which way it would move the result, and what
    the record's checks leave of it, with the check that would test it as further work. The
    figures of a check that tests it in part are printed by their marks."""
    ground = f" ({t['ground']})" if t["ground"] else ""
    text = f"The threat '{t['name']}' applies to this study{ground}: {t['mechanism']}"
    direction = (t.get("direction") or "").strip()
    if direction and direction.lower() != "unknown":
        text += f" Its direction if it holds: {direction[0].lower()}{direction[1:]}"
        text += "" if text.endswith(".") else "."
    if t["coverage"] == "partial":
        marks = [
            f"{{{{{k}}}}}"
            for c in t["checks"]
            if c.startswith("evalue:")
            for k in evalue_keys(c.removeprefix("evalue:"))
            if k in ledger
        ]
        text += f" The study checks it in part ({', '.join(t['checks'])}"
        text += f": {' and '.join(marks)})" if marks else ")"
        text += f", which leaves open: {left_open(t['untested'])}." if t["untested"] else "."
    else:
        text += " The study holds no analysis that checks it."
    return f"{text} {WOULD_TEST} {t['mitigation']}"


def checklist_items(table: list[dict[str, Any]]) -> list[str]:
    """What the paper's checklist lists of the threats: each the record cannot say applies, as a
    suggestion of what to check, and each the reader proposed that the bank lacks."""
    out = [
        f"Whether the threat '{t['name']}' applies is not settled by the record "
        f"({t['why'] or 'the record does not say'}): {t['mitigation']}"
        for t in undecided(table)
    ]
    out += [
        f"A threat the bank lacks applies ({t['ground']}): {t['name']}. Proposed to the bank."
        for t in table
        if t["status"] == "proposed" and t["applies"] == "yes"
    ]
    return out


def bank_feedback(table: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """What the reading tells the bank's admin, the entries to review first: draft entries read
    as applying on a ground the record holds and a second reader bore out, entries whose own
    reasoning did not stand for this study, and threats the bank lacks."""
    out = []
    for t in table:
        if t["status"] == "proposed" and t["applies"] == "yes":
            kind = "proposed"
        elif t["status"] == "draft" and not t["entry_holds"]:
            kind = "entry_does_not_hold"
        elif t["status"] == "draft" and t["applies"] == "yes":
            kind = "applies_on_checked_ground"
        else:
            continue
        out.append({"threat": t["threat"], "name": t["name"], "kind": kind, "ground": t["ground"]})
    return out
