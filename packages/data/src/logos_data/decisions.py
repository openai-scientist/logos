"""Who decides, who does it and when it is done: every item of work of the nine phases that asks
for a decision, declared once in ``DECISIONS``.

Each kind says its phase, when an item of it arises, who proposes, who decides, who does it, the
evidence it needs, what the system does when the researcher hands it over (``default``; None: it
cannot be handed over) and when it does not arise. The approval of the tools, the list of work,
the agent's questions, the researcher's cards and whether a phase is done all read this table.

An item is ``open``, ``proposed`` (waiting for its decider) or ``deferred`` (left for later), or it
has an outcome (``OUTCOMES``): ``decided`` (who, the value, the evidence), ``provisional`` (the
agent applied the recommended choice of an item the researcher decides; they have not confirmed
it), ``delegated`` (the system applied the kind's default) or ``not_applicable``. The state is
computed from the objects of the record each time (a ``ColumnMeaning``, a ``TimingAnswer``, a
``Finding``'s status, a ``Step``'s state, the ``Seal``, a ``Prediction``, a ``Feature``...); what
only the platform knows comes in as ``Known``. One new object keeps what no other one does:
``DecisionNote`` (handed over, or said not to arise).

A phase is done when every item of it has an outcome. What a phase left without one, once the
study moved past it, is a limitation derived from the items as they are now (``limits``): it
goes away once the item has an outcome, and is never stored."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from logos_data.cleaning import NO_OUTCOME, Cleaning
from logos_data.context import context_of
from logos_data.dictionary import (
    ONE_ROW_PER_CASE,
    extracts,
    one_row_per_case,
    role_meanings,
)
from logos_data.objects import (
    Constraint,
    DecisionNote,
    Finding,
    Look,
    ParamsChange,
    Step,
    Verification,
)

#: The phases in their order (``handoff.PHASES`` holds their names).
ORDER = (
    "choose",
    "intake",
    "understand",
    "survey",
    "diagnose",
    "treat",
    "explore",
    "verify",
    "handoff",
)
OUTCOMES = ("decided", "provisional", "delegated", "not_applicable")
STATES = ("open", "proposed", "deferred", *OUTCOMES)
RESEARCHER, AGENT, SYSTEM, CRITIC = "researcher", "agent", "system", "critic"
#: Who the record names when the agent applied an item of the researcher provisionally, and when
#: the system applied a kind's default after the researcher handed it over.
PROVISIONAL_BY = "agent:provisional"
DELEGATED_BY = "system:delegated"
#: The roles a column may hold that set how the rows are split and checked.
STRUCTURAL = ("unit", "time", "stratum", "cluster", "weight", "measure")
#: The kinds of limitation a decision leaves: an item still open in a phase moved past, one the
#: researcher has not confirmed, one handed to the system, a meaning with no source.
UNMET, UNCONFIRMED, DELEGATED, UNSOURCED = (
    "decision_open",
    "decision_unconfirmed",
    "decision_delegated",
    "meaning_unsourced",
)


@dataclass(frozen=True)
class Kind:
    """One kind of item of work. ``phase``: where it belongs (None: no phase's own work);
    ``provisional``: the safe choice the agent applies when the researcher has not chosen, None
    when the agent may not apply one; ``click``: it waits for the researcher's click, never applied
    by the agent; ``binding``: it binds the whole study (a provisional one lowers the readiness);
    ``asked``: an agent's question may serve it (the others have their own card or are no
    question)."""

    phase: str | None
    arises: str
    proposer: tuple[str, ...]
    decider: str
    executor: str
    evidence: str
    default: str | None
    not_applicable: str | None
    proposes: tuple[str, ...]
    decides: tuple[str, ...]
    text: str
    provisional: str | None = None
    click: bool = False
    binding: bool = False
    asked: bool = False


DECISIONS: dict[str, Kind] = {
    "data_version": Kind(
        "choose", "the Workspace has no data version", (AGENT, RESEARCHER), RESEARCHER, SYSTEM,
        "", None, None, ("data_choose",), ("data_intake", "open from a dataset version"),
        "the data version this Workspace studies", asked=True,
    ),
    "seal": Kind(
        "intake", "a data version, no seal", (AGENT,), RESEARCHER, SYSTEM,
        "the structural roles and unit findings there are when it is decided",
        "the method from the roles settled then: by_group with a unit, by_time with a time, "
        "else random; never none",
        "the Workspace was opened from a version allowed without a seal",
        ("data_seal",), ("POST data/seal", "POST data/decisions/seal"),
        "which rows stay aside for confirmation", click=True,
    ),
    "meaning": Kind(
        "understand", "each column of the data version", (AGENT,), AGENT, AGENT,
        "a quote of a document, or a run or a finding; without one it is unsourced",
        None, None, ("data_propose_meaning",), ("data_propose_meaning", "PUT data/dictionary"),
        "what the column means",
    ),
    "role": Kind(
        "understand", "a column with a meaning", (AGENT,), AGENT, AGENT,
        "as for the meaning; a change runs the checks again", None, None,
        ("data_propose_meaning",), ("data_confirm_role", "POST data/roles"),
        "the structural role of the column",
    ),
    "one_row_per_case": Kind(
        "understand", "no column is the unit", (AGENT,), AGENT, AGENT,
        "a finding on the keys or the repeated rows", None, "a column is the unit",
        ("data_declare_one_row_per_case",), ("data_declare_one_row_per_case",),
        "whether each row is one case",
    ),
    "context": Kind(
        "understand", "a data version", (AGENT,), AGENT, AGENT,
        "as the data context asks (columns, findings, quotes, the researcher's words)",
        None, None, ("data_settle_context",), ("data_settle_context", "PUT data/context"),
        "where the data come from",
    ),
    "outcome": Kind(
        "understand", "no outcome declared, nor that there is none", (AGENT,), RESEARCHER,
        SYSTEM, "the meaning of the column, or the researcher's words", None,
        "the researcher declared there is no outcome",
        ("data_confirm_role", "data_declare_no_outcome"),
        ("POST data/decisions/outcome",),
        "the outcome: the column to explain or predict, or none",
        provisional="the column the agent recommends", binding=True, asked=True,
    ),
    "timing": Kind(
        "understand", "a document says when the column is known (understand), or a finding "
        "relates it to the outcome once its chart is open (explore)", (AGENT,), RESEARCHER,
        SYSTEM, "a quote of a document, or the researcher's words",
        "known only after the outcome, for this column alone: it is forbidden",
        "no outcome; the column is the outcome; no signal on the column",
        ("data_settle_timing",), ("POST data/timing", "POST data/decisions/timing:<column>"),
        "whether the column is known before the outcome",
        provisional="known only after the outcome (the column is forbidden)",
        binding=True, asked=True,
    ),
    "params": Kind(
        "survey", "the agent proposed a change of a threshold", (AGENT, RESEARCHER), RESEARCHER,
        SYSTEM, "", "keep the threshold before", None,
        ("data_propose_params",), ("POST data/params",),
        "a threshold of the checks", provisional="the threshold the agent proposed",
    ),
    "classify": Kind(
        "diagnose", "a problem finding that reads no outcome and is not rejected",
        (SYSTEM, AGENT), AGENT, AGENT,
        "a run, a finding or an Evidence (as for a finding of the agent), or a quote of a "
        "document", None, "the finding reads the outcome, or it was rejected",
        ("data_classify_finding",), ("data_classify_finding", "POST data/findings/<id>/classify"),
        "whether the finding is an error, a signal or unknown",
    ),
    "answer": Kind(
        "treat", "a finding classified an error", (AGENT,), AGENT, AGENT, "", None,
        "an approved step answers it; its step was handed to the system; the agent said why "
        "no step is needed",
        ("data_propose_step", "data_propose_code_step"), ("data_no_step",),
        "a step that answers the error, or why none",
    ),
    "step": Kind(
        "treat", "a step is proposed", (AGENT, CRITIC), RESEARCHER, SYSTEM,
        "the findings the step answers",
        "the step is rejected by the system as delegated: not applied, its findings answered",
        None, ("data_propose_step",), ("data_approve_step", "POST data/steps/<id>/approve"),
        "whether to apply the cleaning step", provisional="the step applied", binding=True,
    ),
    "feature": Kind(
        "explore", "a feature is proposed", (AGENT,), RESEARCHER, SYSTEM, "",
        "the feature is not applied", None,
        ("data_propose_feature",), ("data_approve_feature", "POST data/features/<id>/approve"),
        "whether to add the feature", provisional="the feature applied", binding=True,
    ),
    "prediction": Kind(
        "explore", "an outcome, no prediction with content", (RESEARCHER,), RESEARCHER,
        RESEARCHER, "the researcher's words", None, "no outcome",
        ("ask_researcher",), ("data_outcome_chart", "POST data/eda/outcome"),
        "what the researcher expects of the outcome",
        provisional="no prediction: the outcome is not looked at", asked=True,
    ),
    "outcome_look": Kind(
        "explore", "a prediction with content", (SYSTEM,), SYSTEM, AGENT, "after the prediction",
        None, "no outcome; no prediction", ("data_outcome_chart",), ("data_outcome_chart",),
        "the chart of the outcome, after the prediction",
    ),
    "verify": Kind(
        "verify", "a clean version not verified, or stale", (SYSTEM,), SYSTEM, SYSTEM, "", None,
        None, (), ("data_verify",), "the verification of the clean version",
    ),
    "critique": Kind(
        "verify", "a clean verification, its critique not run or stale", (SYSTEM,), SYSTEM,
        SYSTEM, "", None, "no independent model is set", (), ("data_verify",),
        "the independent critique",
    ),
    "disagreement": Kind(
        "verify", "the critique raised a disagreement still open", (CRITIC,), RESEARCHER,
        SYSTEM, "the evidence of both sides", "kept as an open limitation",
        "code refuted the disagreement, or it could not be reproduced",
        (), ("POST data/critique/<i>",), "a disagreement of the critique",
        provisional="kept as an open limitation",
    ),
    "entry": Kind(
        None, "the work code does on entering a phase failed", (SYSTEM,), SYSTEM, AGENT,
        "why it failed", None, None, (), (), "the work of entering the phase failed",
    ),
    "phase": Kind(
        None, "the list of work of the phase is empty, or someone wants to move", (SYSTEM, AGENT),
        RESEARCHER, SYSTEM, "the counts of the phase", None, None,
        ("propose_phase_change",), ("POST data/phase",), "the move to the next phase",
    ),
    "publish": Kind(
        "handoff", "a data version (published once its verification is clean)", (RESEARCHER,),
        RESEARCHER, SYSTEM,
        "the integrity checks", None, None, (), ("POST data/revisions/<id>/publish",),
        "the publication of the clean version", click=True,
    ),
}  # fmt: skip
#: The kinds an agent's question may serve.
ASKED = tuple(k for k, v in DECISIONS.items() if v.asked)


@dataclass(frozen=True)
class Known:
    """What the platform knows and the core record does not: whether a version published from
    the recipe is active, the state of the independent critique, the items left for later, the
    items whose decision waits on a call of the agent (item id -> call id), the disagreements of
    the critique still open (each with ``index`` and ``text``), the seal proposed and waiting for
    the researcher's click, the work of entering a phase that failed (phase -> why), whether the
    Workspace was opened from a version allowed without a seal, and whether it chose its data."""

    published: bool = False
    critique: str | None = None
    deferred: frozenset[str] = frozenset()
    waiting: Mapping[str, str] = field(default_factory=dict)
    disagreements: tuple[dict[str, Any], ...] = ()
    seal_proposed: dict[str, Any] | None = None
    failed: Mapping[str, str] = field(default_factory=dict)
    unsealed: bool = False
    chosen: bool = False


def kind_of(item_id: str) -> str:
    """The kind of an item, from its id (``timing:<column>`` is of kind ``timing``)."""
    head = item_id.split(":", 1)[0]
    return head if head in DECISIONS else item_id


def _item(
    kind: str,
    id_: str,
    state: str,
    *,
    phase: str | None = None,
    by: str | None = None,
    value: Any = None,
    evidence: list[str] | None = None,
    text: str | None = None,
    **more: Any,
) -> dict[str, Any]:
    spec = DECISIONS[kind]
    return {
        "id": id_,
        "kind": kind,
        "phase": phase if phase is not None else spec.phase,
        "state": state,
        "decider": spec.decider,
        "executor": spec.executor,
        # who acts next on an item without an outcome: its decider
        "doer": spec.decider,
        "by": by,
        "value": value,
        "evidence": list(evidence or []),
        "default": spec.default,
        "text": text or spec.text,
        **more,
    }


def notes(cleaning: Cleaning) -> dict[str, DecisionNote]:
    """The latest ``DecisionNote`` of each item of this data version."""
    out: dict[str, DecisionNote] = {}
    for n in cleaning.record.items(DecisionNote):
        if cleaning.version.id in n.based_on:
            out[n.item] = n  # type: ignore[attr-defined,assignment]
    return out


def note(
    cleaning: Cleaning,
    item: str,
    response: str,
    reason: str,
    by: str,
    applied: str | None = None,
) -> DecisionNote:
    """Record that ``item`` was handed to the system (``delegated``, ``applied`` saying what the
    default did) or does not arise (``not_applicable``)."""
    before = notes(cleaning).get(item)
    made = DecisionNote(
        item=item, response=response, reason=reason.strip() or response, by=by, applied=applied,  # type: ignore[arg-type]
        version=1 if before is None else before.version + 1,
        based_on=[cleaning.version.id, *([before.id] if before else [])],
    )  # fmt: skip
    cleaning.record.append(made)
    return made


def _reviewed(by: str | None) -> str:
    """The outcome of a review by ``by``."""
    if by == PROVISIONAL_BY:
        return "provisional"
    if by == DELEGATED_BY:
        return "delegated"
    return "decided"


def seal_default(cleaning: Cleaning) -> dict[str, Any]:
    """The seal the system applies when the researcher hands it over: by the groups of a unit,
    else by a time, else random; never none. ``roles``: the roles it rests on."""
    roles = {c: m.role for c, m in role_meanings(cleaning.record, cleaning.version.id).items()}
    order = [str(c) for c in cleaning.frame.columns]
    units = [c for c in order if roles.get(c) == "unit"]
    times = [c for c in order if roles.get(c) == "time"]
    if units:
        method, columns = "by_group", units
    elif times:
        method, columns = "by_time", times[:1]
    else:
        method, columns = "random", []
    return {
        "method": method,
        "fraction": 0.2,
        "columns": columns,
        "roles": {c: roles[c] for c in columns},
    }


def _timing_columns(cleaning: Cleaning, opened: bool) -> dict[str, str]:
    """The columns a timing item arises for, each with its phase: one a document says when it is
    known (understand); one a finding relates to the outcome, once the chart of the outcome is
    open (explore); one the agent settled anyway (understand)."""
    from logos_data.handoff import RELATED, answers

    outcome = cleaning.outcome
    columns = [str(c) for c in cleaning.frame.columns if c != outcome]
    out: dict[str, str] = {}
    documented = {c for e in extracts(cleaning.record) if e.kind == "timing" for c in e.columns}
    doubted = (
        {f.columns[0] for f in cleaning.findings() if f.kind in RELATED and f.columns}
        if opened
        else set()
    )
    given = answers(cleaning)
    for c in columns:
        if c in documented or c in given:
            out[c] = "understand"
        elif c in doubted:
            out[c] = "explore"
    return out


def _problems(cleaning: Cleaning) -> list[Finding]:
    return [
        f for f in cleaning.findings() if f.kind not in ("clear", "skipped") and not f.reads_outcome
    ]


def _classified_by(cleaning: Cleaning, finding: Finding) -> str | None:
    """Who classified a finding (the prefix of its reason), None when nobody did."""
    for v in reversed(cleaning.history(finding.id)):
        if v.reason and v.source != "rejected":
            return v.reason.split(":", 1)[0]
    return None


def items(cleaning: Cleaning | None, known: Known | None = None) -> list[dict[str, Any]]:
    """Every item of work of the study now, each with its state (``STATES``), in the order of the
    phases and, within one, the order the items depend on each other."""
    from logos_data.handoff import answers, outcome_open, stated

    known = known or Known()
    if cleaning is None:
        state = "decided" if known.chosen else "open"
        return [
            _item("data_version", "data_version", state, by=RESEARCHER if known.chosen else None)
        ]
    record = cleaning.record
    noted = notes(cleaning)
    out = [
        _item("data_version", "data_version", "decided", by=RESEARCHER, value=cleaning.version.id)
    ]

    # intake: the seal
    if cleaning.seal is not None:
        n = noted.get("seal")
        state = "delegated" if n is not None and n.response == "delegated" else "decided"
        out.append(_item("seal", "seal", state, by=n.by if state == "delegated" else RESEARCHER,
                         value=cleaning.seal.method))  # fmt: skip
    elif known.seal_proposed is not None:  # proposed, it waits for the click even when optional
        out.append(_item("seal", "seal", "proposed", value=known.seal_proposed,
                         by=known.seal_proposed.get("by")))  # fmt: skip
    elif known.unsealed:
        out.append(_item("seal", "seal", "not_applicable", by=SYSTEM))
    else:
        out.append(_item("seal", "seal", "open"))

    # understand: the meaning and the role of each column, the unit, the context
    meant = role_meanings(record, cleaning.version.id)
    order = [str(c) for c in cleaning.frame.columns]
    for c in order:
        m = meant.get(c)
        if m is None:
            out.append(_item("meaning", f"meaning:{c}", "open", column=c,
                             text=f"what column {c} means, with its role"))  # fmt: skip
            continue
        out.append(_item(
            "meaning", f"meaning:{c}", "decided", by=m.confirmed_by or m.proposed_by,
            value=m.meaning, evidence=[m.document] if m.document else [], column=c,
            sourced=m.sourced, text=f"what column {c} means",
        ))  # fmt: skip
        if m.role in STRUCTURAL:
            out.append(_item("role", f"role:{c}", "decided", by=m.confirmed_by or m.proposed_by,
                             value=m.role, column=c, text=f"the role of column {c}"))  # fmt: skip
    units = [c for c, m in meant.items() if m.role == "unit"]
    if units:
        out.append(_item("one_row_per_case", "one_row_per_case", "not_applicable", by=SYSTEM))
    elif one_row_per_case(record, cleaning.version.id):
        said = next(
            c.value for c in record.items(Constraint)
            if c.kind == ONE_ROW_PER_CASE and cleaning.version.id in c.based_on  # type: ignore[attr-defined]
        )  # fmt: skip
        out.append(
            _item("one_row_per_case", "one_row_per_case", "decided", by=str(said), value=True)
        )
    else:
        out.append(_item("one_row_per_case", "one_row_per_case", "open"))
    settled = context_of(record)
    if settled is not None:
        out.append(_item("context", "context", "decided", by=settled.by, value=settled.domain))
    else:
        out.append(_item("context", "context", "open"))

    # understand: the outcome
    declared = cleaning.declaration()
    if declared is None:
        state = "proposed" if "outcome" in known.waiting else "open"
        out.append(_item("outcome", "outcome", state))
    else:
        said = declared.value if isinstance(declared.value, dict) else {}
        none = declared.kind == NO_OUTCOME
        provisional = bool(said.get("provisional"))
        if provisional:
            state = "provisional"
        elif none:
            state = "not_applicable"
        else:
            state = "decided"
        out.append(_item("outcome", "outcome", state, by=said.get("by") or SYSTEM,
                         value=None if none else declared.columns[0]))  # fmt: skip

    # understand or explore: the timing of the columns
    opened = outcome_open(cleaning)
    if cleaning.outcome is not None:
        given = answers(cleaning)
        for c, phase in _timing_columns(cleaning, opened).items():
            a = given.get(c)
            if a is None:
                state = "proposed" if f"timing:{c}" in known.waiting else "open"
                out.append(_item("timing", f"timing:{c}", state, phase=phase, column=c,
                                 text=f"whether {c} is known before the outcome"))  # fmt: skip
            else:
                out.append(_item(
                    "timing", f"timing:{c}", _reviewed(a.by), phase=phase, by=a.by,
                    value=a.known_before, column=c, reason=a.reason,
                    text=f"whether {c} is known before the outcome",
                ))  # fmt: skip

    # survey: the thresholds changed
    latest: dict[str, ParamsChange] = {}
    for p in record.items(ParamsChange):
        latest[p.field] = p  # type: ignore[attr-defined,assignment]
    for name, p in latest.items():
        out.append(_item("params", f"params:{name}", _reviewed(p.by), by=p.by, value=p.new))

    # diagnose: classify each problem; treat: answer each error
    problems = _problems(cleaning)
    for f in problems:
        where = ", ".join(f.columns) or "the table"
        text = f"classify finding {f.id} ({f.kind} on {where}): an error, a signal or unknown"
        if f.source == "rejected":
            out.append(_item("classify", f"classify:{f.id}", "not_applicable", by=SYSTEM,
                             finding=f.id, text=text))  # fmt: skip
            continue
        who = _classified_by(cleaning, f)
        if who is None:
            out.append(_item("classify", f"classify:{f.id}", "open", finding=f.id, text=text,
                             finding_kind=f.kind, columns=list(f.columns)))  # fmt: skip
        else:
            out.append(_item("classify", f"classify:{f.id}", "decided", by=who, value=f.status,
                             finding=f.id, text=text, columns=list(f.columns)))  # fmt: skip
    steps: list[Step] = cleaning.steps()
    for f in problems:
        if f.status != "error" or f.source == "rejected":
            continue
        ids = {f.id, *f.based_on}
        mine = [s for s in steps if ids & set(s.findings)]
        where = ", ".join(f.columns) or "the table"
        text = f"a step that answers the error {f.id} ({f.kind} on {where}), or why none"
        applied = [s for s in mine if s.state in ("approved", "in_fold")]
        n = noted.get(f"answer:{f.id}")
        if applied:
            state, by = "decided", applied[-1].proposed_by
        elif any(s.state == "proposed" for s in mine):
            state, by = "proposed", None
        elif any(s.state == "rejected" and s.reviewer == DELEGATED_BY for s in mine):
            state, by = "not_applicable", DELEGATED_BY
        elif n is not None and n.response == "not_applicable":
            state, by = "not_applicable", n.by
        else:
            state, by = "open", None
        out.append(_item("answer", f"answer:{f.id}", state, by=by, finding=f.id, text=text,
                         finding_kind=f.kind, columns=list(f.columns)))  # fmt: skip
    for s in steps:
        text = f"step {s.id} ({s.kind} on {', '.join(s.columns) or 'no column'})"
        state = "proposed" if s.state == "proposed" else _reviewed(s.reviewer)
        out.append(_item("step", f"step:{s.id}", state, by=s.reviewer, value=s.state, step=s.id,
                         step_kind=s.kind, columns=list(s.columns), text=text))  # fmt: skip

    # explore: the features, the prediction, the look at the outcome
    from logos_data.explore import Exploration

    for feature in Exploration(cleaning).features():
        state = "proposed" if feature.state == "proposed" else _reviewed(feature.reviewer)
        out.append(_item("feature", f"feature:{feature.id}", state, by=feature.reviewer,
                         value=feature.state, columns=list(feature.columns),
                         text=f"feature {feature.name} ({feature.kind})"))  # fmt: skip
    if cleaning.outcome is not None:
        n = noted.get("prediction")
        if stated(record):
            out.append(_item("prediction", "prediction", "decided", by=RESEARCHER))
            looked = opened
            out.append(_item("outcome_look", "outcome_look", "decided" if looked else "open",
                             by=SYSTEM if looked else None))  # fmt: skip
        elif n is not None and n.response == "not_applicable":
            out.append(_item("prediction", "prediction", "not_applicable", by=n.by))
        elif any(k.check.startswith("eda_") for k in record.items(Look)):  # type: ignore[attr-defined]
            # the outcome was looked at with no prediction of content: one is owed
            out.append(_item("prediction", "prediction", "open"))
        else:
            out.append(_item("prediction", "prediction", "provisional", by=PROVISIONAL_BY,
                             value=None))  # fmt: skip

    # verify: the verification, the critique, the disagreements
    from logos_data.handoff import _verification

    head = cleaning.head()
    checked: Verification | None = _verification(cleaning, head)
    clean = bool(checked and checked.clean)
    out.append(_item("verify", "verify", "decided" if clean else "open",
                     by=SYSTEM if clean else None))  # fmt: skip
    if clean:
        if known.critique == "done":
            out.append(_item("critique", "critique", "decided", by=SYSTEM))
        elif known.critique == "not_independent":
            out.append(_item("critique", "critique", "not_applicable", by=SYSTEM))
        else:
            out.append(_item("critique", "critique", "open", value=known.critique))
    for d in known.disagreements:
        key = f"disagreement:{d['index']}"
        n = noted.get(key)
        state = "delegated" if n is not None and n.response == "delegated" else "provisional"
        out.append(_item("disagreement", key, state, by=n.by if n else PROVISIONAL_BY,
                         value=d.get("text"), text=f"a disagreement of the critique: "
                         f"{d.get('text')}"))  # fmt: skip

    # handoff: the publication (it waits for a clean verification, then for the click)
    out.append(_item("publish", "publish", "decided" if known.published else "open",
                     by=RESEARCHER if known.published else None))  # fmt: skip

    for phase, why in known.failed.items():
        text = f"the work code does on entering this phase failed: {why}"
        out.append(_item("entry", f"entry:{phase}", "open", phase=phase, reason=why, text=text))
    for i in out:
        n = noted.get(i["id"])
        if (
            i["state"] == "provisional"
            and n is not None
            and n.response == "confirmed"
            and n.applied == shown(i["value"])
        ):
            i["state"], i["by"] = "decided", n.by
        if i["state"] in ("open", "proposed") and i["id"] in known.deferred:
            i["state"] = "deferred"
    out.sort(key=lambda i: ORDER.index(i["phase"]) if i["phase"] in ORDER else len(ORDER))
    return out


def shown(value: Any) -> str:
    """A value as a note keeps it, to compare with the value an item holds later."""
    return "" if value is None else str(value)


def has_outcome(item: dict[str, Any]) -> bool:
    return item["state"] in OUTCOMES


def done(found: list[dict[str, Any]], phase: str) -> bool:
    """Whether every item of ``phase`` has an outcome."""
    return all(has_outcome(i) for i in found if i["phase"] == phase)


def limits(
    found: list[dict[str, Any]], current: str, names: Mapping[str, str] | None = None
) -> list[dict[str, Any]]:
    """The limitations the items leave now, derived, never stored: an item still without an
    outcome in a phase the study moved past; one the agent applied for the researcher who has
    not confirmed it; one handed to the system; a meaning with no source. ``lowers``: it lowers
    the readiness (a kind that binds the whole study, or an item left open)."""
    names = names or {}
    now = ORDER.index(current) if current in ORDER else 0
    out = []
    for i in found:
        spec = DECISIONS[i["kind"]]
        where = names.get(i["phase"], i["phase"])
        columns = [i["column"]] if i.get("column") else list(i.get("columns") or [])
        if not has_outcome(i) and i["phase"] in ORDER and ORDER.index(i["phase"]) < now:
            kind, text, lowers = UNMET, f"{where}: {i['text']} (still open)", spec.binding
        elif i["state"] == "provisional" and spec.decider == RESEARCHER:
            kind = UNCONFIRMED
            text = f"{where}: {i['text']} (not confirmed by the researcher)"
            lowers = spec.binding
        elif i["state"] == "delegated":
            kind = DELEGATED
            text = f"{where}: {i['text']} (handed to the system: {spec.default})"
            lowers = spec.binding
        elif i["kind"] == "meaning" and i["state"] == "decided" and not i.get("sourced"):
            kind, text, lowers = UNSOURCED, f"{where}: {i['text']} (no source)", False
        else:
            continue
        out.append({"item": i["id"], "kind": kind, "phase": i["phase"], "text": text,
                    "columns": columns, "lowers": lowers})  # fmt: skip
    return out


def record_of(item: dict[str, Any], limitations: list[dict[str, Any]]) -> dict[str, Any]:
    """An item as the handoff document lists it: its outcome, who decided, the evidence and the
    limitation it leaves."""
    own = next((x["text"] for x in limitations if x["item"] == item["id"]), None)
    return {
        "id": item["id"],
        "kind": item["kind"],
        "phase": item["phase"],
        "state": item["state"],
        "by": item["by"],
        "value": item["value"],
        "evidence": item["evidence"],
        "limitation": own,
    }
