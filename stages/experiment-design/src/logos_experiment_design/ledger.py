"""The decision records of the design stage (``logos_contract.handoff_decisions``): the records of
the hypothesis set it was built on, then its own, each with who decided and why.

The prelude seeds them from the set. A tool writes a record when it decides (the order an agent
states for a column, the researcher's answer on an order). ``sync`` writes the parts of a design
as its program holds them (the adjustment set, the exposure form, the rows kept, the family and
the margin), each by whoever chose it: the researcher when they approved the call at its gate or
objected to the record by its id, the agent when it chose with a reason, else code. A record the
writer refuses (``DecisionRefused``) leaves the stronger record in force; the step goes on."""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Sequence
from itertools import product
from typing import Any

from logos_analysis.code_reading import read_code
from logos_analysis.rivals import LOWERS_KIND, is_unmeasured
from logos_contract import EXPERIMENT_DESIGN_DECISIONS
from logos_contract.artifacts import carried_from
from logos_contract.handoff_decisions import (
    ADJUSTMENT_SET,
    ASSIGNMENT,
    ASSIGNMENT_BY_MEASURED,
    CHOSEN_EXPLORATION_ONLY,
    CODE_ADDED_SUFFIX,
    COLUMN_TIME,
    COVARIATE_ROLE,
    EXPOSURE_FORM,
    FAMILY,
    FORK,
    MARGIN,
    ROLE_PARTS,
    ROWS_KEPT,
    STUDENT_FORECAST,
    TIME_TIERS,
    UNMEASURED_CAUSE,
    Decision,
    LedgerEntry,
    RoleParts,
    code_added_subject,
    in_force,
    role_subject,
    unmeasured_causes,
)
from logos_engine import statements
from logos_engine.context import RunContext
from logos_engine.decisions import (
    HYPOTHESIS_KINDS,
    OBJECT,
    DecisionRefused,
    citing_the_running_answer,
    note,
    of_workspace,
    part_source_problems,
    record,
    researcher_answer,
    stands,
)
from logos_engine.harness import Actor, Workspace, earlier_orders, load_views
from logos_engine.harness.actions import answer_ref as running_answer_ref
from logos_engine.harness.actions import answer_text, answered_by

from logos_experiment_design import chosen as selected
from logos_experiment_design import live_events
from logos_experiment_design.workspace import (
    dataset_timeline,
    dated_before,
    hypotheses_of,
    hypothesis_of,
    mapping,
    timeline_of,
    variables_of,
)

logger = logging.getLogger("logos_experiment_design.ledger")

STAGE = "experiment_design"
#: The records of a design a researcher may object to, by kind, each on the hypothesis.
PLAN_KINDS = (ADJUSTMENT_SET, EXPOSURE_FORM, ROWS_KEPT, FAMILY, MARGIN, "analysis", "estimand")
#: The researcher's objections to a record of the lock question, by record id, until the part
#: they object to is chosen again: ``{id: {"kind", "subject", "words"}}``.
OBJECTIONS = "objections"
#: The answer each objection was typed with, by record id, kept after the part is chosen again:
#: the record the change writes later rests on it. ``{id: {"answer_ref", "words"}}``.
OBJECTION_ANSWERS = "objection_answers"
#: The kind of an objection to the negative control of a hypothesis (it is no record of the ledger).
NEGATIVE_CONTROL = "negative_control"
#: The tier of the timeline an answer of the timing question places a column in; ``changed`` is
#: another word for ``after``.
TIER_OF_WORD = {"before": "before", "after": "after", "changed": "after"}
#: The word, and the value of the record, of a researcher who cannot tell when a column was
#: recorded: no tier, so it places nothing.
CANNOT_TELL = "unknown"
CODE_SET = (
    "code's default set: the columns placed before the exposure, the columns of the confounder "
    "rivals and the confounders the hypothesis stage named that may adjust"
)


#: The kinds of the researcher's answer that a redo takes back from the records the Platform keeps:
#: the answers of this stage that are about the question, not facts of the file.
#: An order (``column_time``) is about one exposure, so it is taken only for the exposures of this
#: run's hypotheses (``earlier_orders``).
CARRIED_KINDS = (
    CHOSEN_EXPLORATION_ONLY,
    MARGIN,
    STUDENT_FORECAST,
    EXPOSURE_FORM,
    COVARIATE_ROLE,
    ASSIGNMENT,
    UNMEASURED_CAUSE,
    COLUMN_TIME,
    ADJUSTMENT_SET,
)


def seed(ws: Workspace, upstream: Sequence[Decision], earlier: Sequence[Decision] = ()) -> None:
    """The stage's records before its first decision: those of the hypothesis set, then the
    researcher's answers of an earlier stage run of this project (``earlier``)."""
    ws.put(OBJECT, [r.model_dump(mode="json") for r in [*upstream, *earlier]], Actor.code)


_PAIR = "pair:"


def pair_ref(hypothesis: dict[str, Any] | None) -> list[str]:
    """The evidence ref that names the columns a record about ``hypothesis`` is about, as
    ``pair:exposure|outcome``; none for no hypothesis."""
    if not hypothesis:
        return []
    exposure, outcome = hypothesis.get("exposure") or [], hypothesis.get("outcome") or []
    return [f"{_PAIR}{'+'.join(map(str, exposure))}|{'+'.join(map(str, outcome))}"]


def earlier_answers(ctx: RunContext, hypotheses: Sequence[dict[str, Any]] = ()) -> list[Decision]:
    """The researcher's answers of ``CARRIED_KINDS`` that the Platform keeps from an earlier stage
    run of this project, each as the record this stage takes (confirmed, by the researcher,
    citing the run and record it came from); empty without views. An answer about a hypothesis is
    taken for the hypothesis of this run with the same pair of columns, whatever its id: one with
    no pair of its own, or whose pair no hypothesis of this run has, is not taken."""
    views = load_views(ctx)
    if views is None:
        return []
    by_pair = {pair_ref(h)[0]: h["id"] for h in reversed(hypotheses)}
    found = []
    for p in views.premises:
        record = p.record
        if record.kind not in CARRIED_KINDS or record.kind == COLUMN_TIME:
            continue
        if record.kind in HYPOTHESIS_KINDS:
            pair = next((r for r in record.evidence_refs if r.startswith(_PAIR)), None)
            hid = by_pair.get(pair or "")
            if hid is None:
                continue
            added = record.subject.endswith(CODE_ADDED_SUFFIX)
            subject = code_added_subject(hid) if added else hid
            # the id names the subject too: an id that kept the earlier run's hypothesis would
            # show the researcher a hypothesis this run does not have
            named = f"{record.kind}:{record.subject}"
            rest = record.id.removeprefix(named) if record.id.startswith(named) else None
            record = record.model_copy(
                update={
                    "subject": subject,
                    **({"id": f"{record.kind}:{subject}{rest}"} if rest is not None else {}),
                }
            )
        found.append(record)
    # the columns code added rest on the set as it is carried now: the Platform renamed its record
    sets = {r.subject: r.id for r in found if r.kind == ADJUSTMENT_SET and r.by == "researcher"}
    found = [
        r.model_copy(update={"rests_on": [sets[base]]})
        if r.kind == ADJUSTMENT_SET
        and r.subject.endswith(CODE_ADDED_SUFFIX)
        and (base := r.subject.removesuffix(CODE_ADDED_SUFFIX)) in sets
        else r
        for r in found
    ]
    return [*found, *earlier_orders(ctx, [h.get("exposure") or [] for h in hypotheses])]


def earlier_entries(ctx: RunContext) -> list[LedgerEntry]:
    """The agent's forks and rival judgements of the earlier tries of this stage in the run, as the
    Platform keeps them; empty without views. Context only: none is applied to the workspace."""
    views = load_views(ctx)
    return list(views.earlier_entries) if views is not None else []


def objected(ws: Workspace, kind: str, subject: str) -> bool:
    """Whether the researcher objected, at the lock question, to the record of ``kind`` on
    ``subject``, and the part is not chosen again yet."""
    held = (ws.get(OBJECTIONS) or {}).values()
    return any((s["kind"], s["subject"]) == (kind, subject) for s in held)


def records(ws: Workspace) -> list[Decision]:
    return of_workspace(ws)


def write(ws: Workspace, **fields: Any) -> Decision | None:
    """Write one record of this stage; the record in force afterwards, or None when the writer
    refused it and the stronger record stays in force. A record of the researcher is published at
    once (``publish``): an answer is durable the moment it is given."""
    try:
        cited = citing_the_running_answer(ws, _citing_an_objection(ws, fields))
        found = note(ws, stage=STAGE, **cited)
    except DecisionRefused as exc:
        logger.info("decision record refused: %s", exc)
        # the stage review lists it: a stronger record stays in force, and the reader sees why
        ws.note_decided(f"Not recorded: {fields.get('kind')} of {fields.get('subject')}: {exc}")
        return None
    if fields.get("by") == "researcher":
        publish(ws)
    return found


#: The file the researcher's records of this stage are published as.
DECISIONS_FILE = "decisions.json"
#: Publishes sent from a task of the run's loop, held until they end so none is dropped midway.
_PUBLISHING: set[asyncio.Task[Any]] = set()


def _published(run_id: str, held: Sequence[Any]) -> Any:
    def done(task: asyncio.Task[Any]) -> None:
        _PUBLISHING.discard(task)
        if not task.cancelled() and task.exception() is not None:
            logger.warning(
                "the researcher's records of run %s could not be published (kinds: %s)",
                run_id,
                ", ".join(sorted({r.kind for r in held})),
            )

    return done


def publish(ws: Workspace) -> None:
    """Publish the researcher's confirmed records of this stage run (not the ones an earlier run
    carried in) as they stand, with the exposures each order was read against, so a stage run that
    stops before it ends keeps them: each publish is a new version and the Platform reads the
    newest. A publish the Platform refuses is logged and does not stop the step: the answer stays
    in the ledger and goes up with the plan."""
    from logos_experiment_design import timing  # noqa: PLC0415

    held = [
        r
        for r in records(ws)
        if carried_from(r) is None
        and (
            (r.by, r.status, r.stage) == ("researcher", "confirmed", STAGE)
            # the columns code added to the set they approved travel with it, as code's
            or (r.kind, r.by) == (ADJUSTMENT_SET, "code")
            and r.subject.endswith(CODE_ADDED_SUFFIX)
        )
    ]
    if not held:
        return
    live_events.after_put(ws, OBJECT)
    orders = {
        r.subject: groups
        for r in held
        if r.kind == COLUMN_TIME and (groups := timing.exposure_groups(ws, r.subject))
    }
    body = {"decisions": [r.model_dump(mode="json") for r in held], "orders": orders}
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None
    if loop is not None:
        # called on the run's loop (a guard of an async tool): send it from a task of that loop
        task = loop.create_task(ws.ctx.upload(DECISIONS_FILE, EXPERIMENT_DESIGN_DECISIONS, body))
        _PUBLISHING.add(task)
        task.add_done_callback(_published(ws.ctx.run_id, held))
        return
    try:
        ws.ctx.upload_blocking(DECISIONS_FILE, EXPERIMENT_DESIGN_DECISIONS, body)
    except Exception:
        logger.warning(
            "the researcher's records of run %s could not be published (kinds: %s)",
            ws.ctx.run_id,
            ", ".join(sorted({r.kind for r in held})),
            exc_info=True,
        )


def refusal(ws: Workspace, **fields: Any) -> str | None:
    """Why the writer would refuse this record, or None; nothing is written."""
    try:
        record(records(ws), stage=STAGE, **fields)
    except DecisionRefused as exc:
        return str(exc)
    return None


def decider(ws: Workspace, kind: str, subject: str) -> dict[str, Any]:
    """Who decides the part ``kind`` of ``subject`` that a tool chooses now: the researcher when
    they approved this call at its gate (their typed words are the reason), or when they objected
    to the record in force by its id at the lock question (the id is the evidence); else the
    agent. ``{"by", "words", "refs"}``."""
    if answered_by() == "researcher":
        return {"by": "researcher", "words": answer_text(), "refs": []}
    for rid, said in (ws.get(OBJECTIONS) or {}).items():
        if (said["kind"], said["subject"]) == (kind, subject):
            return {"by": "researcher", "words": said["words"], "refs": [rid]}
    return {"by": "agent", "words": "", "refs": []}


def settle_objection(ws: Workspace, kind: str, subject: str) -> None:
    """The researcher's objection to ``kind`` of ``subject`` is answered: the part was chosen
    again."""
    with ws.exclusive():
        held = dict(ws.get(OBJECTIONS) or {})
        kept = {rid: s for rid, s in held.items() if (s["kind"], s["subject"]) != (kind, subject)}
        if kept != held:
            ws.put(OBJECTIONS, kept, Actor.code)


def statement_frame(ws: Workspace) -> statements.Frame:
    """What the researcher's own words may settle at a question of this stage: the order of a
    column, the role of a third column, a cause of both that no column measures and a margin, on
    the columns of the table and the selected hypotheses. With no hypothesis the words are read
    only for what the researcher says they have already seen."""
    hypotheses = hypotheses_of(ws)
    if not hypotheses:
        return statements.declarations_frame(STAGE)
    pairs = list(
        dict.fromkeys((e, o) for h in hypotheses for e in h["exposure"] for o in h["outcome"])
    )
    return statements.Frame(
        stage=STAGE,
        columns={n: str((row or {}).get("meaning") or "") for n, row in variables_of(ws).items()},
        pairs=pairs,
        hypotheses={
            h["id"]: (h["exposure"][0], h["outcome"][0])
            for h in hypotheses
            if len(h["exposure"]) == len(h["outcome"]) == 1
        },
        facts=lambda column: order_facts(ws, column),
        recorded=_margins_recorded,
    )


def _margins_recorded(ctx: Any, ws: Workspace, written: Sequence[Any]) -> None:
    """A margin recorded from the researcher's words is the margin of the decision rule too."""
    from logos_experiment_design.tools import margin  # noqa: PLC0415

    for hid in dict.fromkeys(s.subject for s in written if s.kind == MARGIN):
        margin.sync(ctx, ws, hid)


def order_facts(ws: Workspace, column: str) -> list[str]:
    """What the dataset stage recorded that bears on when ``column`` was fixed against the
    exposures: one cross-section, a timeline that holds it as concurrent. Each is a reason the
    table cannot show which came first."""
    sources = [s.get("attributes") or {} for s in (ws.get("snapshot") or {}).get("sources") or []]
    found = []
    if any(a.get("design") == "cross_section" for a in sources):
        found.append("the table is one cross-section: each column was recorded once")
    claim = dataset_timeline(ws).columns.get(column)
    if claim is not None and claim.value == "concurrent":
        found.append(f"the dataset timeline holds {column} as recorded at the same time")
    return found


def object_to(ws: Workspace, text: str) -> list[str]:
    """Keep the researcher's typed words as an objection to each record of the plan they name by
    its id; the ids named."""
    named = {
        rid: {"kind": r.kind, "subject": r.subject}
        for rid, r in statements.named(records(ws), text).items()
    }
    named.update(_named_parts(ws, text))
    if not named:
        return []
    with ws.exclusive():
        held = dict(ws.get(OBJECTIONS) or {})
        answers = dict(ws.get(OBJECTION_ANSWERS) or {})
        for rid, part in named.items():
            held[rid] = {**part, "words": text.strip()}
            if ref := running_answer_ref():
                answers[rid] = {"answer_ref": ref, "words": text.strip()}
        ws.put(OBJECTIONS, held, Actor.code)
        ws.put(OBJECTION_ANSWERS, answers, Actor.code)
    return sorted(named)


def _citing_an_objection(ws: Workspace, fields: dict[str, Any]) -> dict[str, Any]:
    """``fields`` of a record by the researcher that names no answer while none runs, resting on
    the answer of the objection its evidence names: the change the researcher asked for at the
    lock question is written later, when code syncs the plan, and no answer runs then."""
    if fields.get("by") != "researcher" or fields.get("answer_ref") or fields.get("answer"):
        return fields
    if running_answer_ref():
        return fields
    answers = ws.get(OBJECTION_ANSWERS) or {}
    for rid in fields.get("evidence_refs") or ():
        found = answers.get(rid)
        if not found:
            continue
        ref = found["answer_ref"]
        if ref.startswith("gate:"):
            answer = ws.answer_of(ref)
            return {**fields, "answer_ref": ref, **({"answer": answer} if answer else {})}
        return {**fields, "answer_ref": ref, "said": found["words"]}
    return fields


def _plan_parts(ws: Workspace) -> dict[str, dict[str, str]]:
    """The parts of the plan the review shows by an id that is no id of a record: each fork
    (``fork:H1:<name>``) and each negative control (``negative_control:H1``), with the kind and
    subject the tool that chooses it again writes."""
    from logos_experiment_design import plan as plan_module  # noqa: PLC0415

    found: dict[str, dict[str, str]] = {}
    for h in hypotheses_of(ws):
        hid = h["id"]
        for fork in plan_module.robustness_forks(ws, hid):
            found[f"fork:{hid}:{fork['name']}"] = {"kind": FORK, "subject": f"{hid}:{fork['name']}"}
        if (mapping(ws, "robustness").get(hid) or {}).get("negative_control"):
            found[f"negative_control:{hid}"] = {"kind": NEGATIVE_CONTROL, "subject": hid}
    return found


def _id_in(rid: str, text: str) -> bool:
    return re.search(rf"(?<![\w:#]){re.escape(rid)}(?![\w])", text) is not None


def _named_parts(ws: Workspace, text: str) -> dict[str, dict[str, str]]:
    found = {rid: part for rid, part in _plan_parts(ws).items() if _id_in(rid, text)}
    # a fork whose name begins another fork's is named by the longer id when both appear
    return {
        rid: part
        for rid, part in found.items()
        if not any(other != rid and other.startswith(f"{rid} ") for other in found)
    }


def without_named(ws: Workspace, text: str) -> str:
    """``text`` without the units that name a record or a part of the plan by its id: an
    objection to it is already kept (``object_to``), so no reader of the words asks about it
    again."""
    ids = [*(r.id for r in records(ws) if r.status != "overruled"), *_plan_parts(ws)]
    kept = [
        text[lo:hi]
        for lo, hi in statements.units(text)
        if not any(_id_in(rid, text[lo:hi]) for rid in ids)
    ]
    return "\n".join(kept).strip()


def _reason(chosen: dict[str, Any]) -> str:
    """The reason of a chosen part: the researcher's words when they gave any, else the agent's."""
    return str(chosen.get("words") or chosen.get("reason") or "")


def _part(
    ws: Workspace,
    kind: str,
    hid: str,
    value: Any,
    by: str,
    reason: str,
    refs: Sequence[str] = (),
) -> None:
    """Write the part ``kind`` of ``hid`` as its program holds it. Code's value after an agent's
    choice of this stage that no longer holds stays the agent's record, with code's reason, so
    the record in force says what the program does; a researcher's record is never replaced."""
    if write(ws, kind=kind, subject=hid, value=value, by=by, reason=reason, evidence_refs=refs):
        return
    current = in_force(records(ws), kind, hid)
    if by == "code" and current is not None and (current.by, current.stage) == ("agent", STAGE):
        write(
            ws,
            kind=kind,
            subject=hid,
            value=value,
            by="agent",
            reason=f"{reason}; the agent's choice ({current.id}) does not hold on the design as "
            "it now stands",
        )


def _common_causes(ws: Workspace) -> dict[str, Decision]:
    """The columns the researcher called a common cause of a pair at the hypothesis stage, each with
    the role record in force."""
    held = records(ws)
    found: dict[str, Decision] = {}
    for h in hypotheses_of(ws):
        for e in h.get("exposure") or []:
            for o in h.get("outcome") or []:
                prefix = role_subject(e, o, "")
                for subject in dict.fromkeys(
                    r.subject
                    for r in held
                    if r.kind == COVARIATE_ROLE and r.subject.startswith(prefix)
                ):
                    role = in_force(held, COVARIATE_ROLE, subject)
                    column = subject[len(prefix) :]
                    if (
                        role is not None
                        and (role.by, role.stage, role.value)
                        == ("researcher", "hypothesis", "common_cause")
                        and column not in (e, o)
                    ):
                        found.setdefault(column, role)
    return found


def imply_orders(ws: Workspace) -> None:
    """A column the researcher called a common cause of the pair came before the exposure: a cause
    of the exposure cannot be changed by it. Code writes that order for each such column, resting
    on the role record, so it stands only while the role does. A column the researcher gave
    another order (``order_conflicts``) keeps theirs."""
    for column, role in _common_causes(ws).items():
        current = in_force(records(ws), COLUMN_TIME, column)
        if current is not None and current.by == "researcher":
            continue
        write(
            ws,
            kind=COLUMN_TIME,
            subject=column,
            value="before",
            by="code",
            derived=True,
            reason=f"the researcher called {column} a common cause ({role.id}), and a cause of the "
            "exposure was recorded before it",
            evidence_refs=[role.id],
            rests_on=[role.id],
        )


def implied_time(held: Sequence[Decision], column: str) -> Decision | None:
    """The order ``imply_orders`` wrote for ``column`` when it is in force and the role it rests on
    stands; else None."""
    found = in_force(held, COLUMN_TIME, column)
    if found is None or found.by != "code" or found.value != "before" or not found.rests_on:
        return None
    return found if found.status == "standing" and stands(held, found) else None


def order_conflicts(ws: Workspace) -> dict[str, tuple[Decision, Decision]]:
    """The columns the researcher called a common cause and also gave an order other than before:
    the role record and the order record of the researcher, which stays in force."""
    held = records(ws)
    found = {}
    for column, role in _common_causes(ws).items():
        order = in_force(held, COLUMN_TIME, column)
        if order is not None and order.by == "researcher" and order.value != "before":
            found[column] = (role, order)
    return found


def standing_orders(ws: Workspace, hid: str) -> dict[str, str]:
    """The columns an agent places before the exposure of ``hid`` on a ground code checked (a
    passage of a file the stage read, an earlier answer of the researcher), with its reason: the
    order in force of the column is the agent's, standing and ``before``. An agent's order on its
    reason alone stays proposed and is not here (``logos_engine.decisions.status_for``). One an
    earlier stage's agent gave counts when the role in force of the column for the pair is a
    common cause, or when the exploration rows give it the ground of one (``premises``), whose
    sentence joins the reason."""
    from logos_experiment_design import premises  # noqa: PLC0415

    held = records(ws)
    hypothesis = hypothesis_of(ws, hid) or {}
    exposure, outcome = hypothesis.get("exposure") or [], hypothesis.get("outcome") or []
    ends = {*exposure, *outcome}
    grounded = premises.entering(ws, hid)
    found: dict[str, str] = {}
    for column in dict.fromkeys(r.subject for r in held if r.kind == COLUMN_TIME):
        if column in ends:
            continue
        tier = in_force(held, COLUMN_TIME, column)
        if tier is None or (tier.by, tier.status, tier.value) != ("agent", "standing", "before"):
            continue
        if (
            tier.stage != STAGE
            and column not in grounded
            and not any(
                (role := in_force(held, COVARIATE_ROLE, role_subject(e, o, column))) is not None
                and role.value == "common_cause"
                for e in exposure
                for o in outcome
            )
        ):
            continue
        found[column] = "; ".join(w for w in (tier.reason, grounded.get(column)) if w)
    return found


def _roles(ws: Workspace, hid: str, column: str) -> list[Decision]:
    """The role in force of ``column`` for each pair of ``hid``."""
    held = records(ws)
    hypothesis = hypothesis_of(ws, hid) or {}
    return [
        r
        for e in hypothesis.get("exposure") or []
        for o in hypothesis.get("outcome") or []
        if (r := in_force(held, COVARIATE_ROLE, role_subject(e, o, column))) is not None
    ]


#: What an agent's role confounder is called while nobody confirmed that the column came before the
#: exposure: the data cannot tell such a column from a mediator or a collider.
PROPOSED_CONFOUNDER = "proposed confounder (timing not confirmed)"


def role_words(ws: Workspace, hid: str, column: str, role: str) -> str:
    """The role of ``column`` as the plan says it: ``confounder`` stands only when the timeline,
    with the researcher's answers, places the column before the exposure, or the researcher called
    it a common cause; otherwise the agent's confounder is a proposed one."""
    if role != "confounder" or column in common_causes_of(ws, hid):
        return role
    exposure = (hypothesis_of(ws, hid) or {}).get("exposure") or []
    return role if dated_before(timeline_of(ws), column, exposure) else PROPOSED_CONFOUNDER


def common_causes_of(ws: Workspace, hid: str) -> list[str]:
    """The columns the researcher called a common cause of a pair of ``hid``, in dictionary
    order; an agent's role names none."""
    hypothesis = hypothesis_of(ws, hid) or {}
    ends = {*(hypothesis.get("exposure") or []), *(hypothesis.get("outcome") or [])}
    return [
        column
        for column in variables_of(ws)
        if column not in ends
        and any((r.by, r.value) == ("researcher", "common_cause") for r in _roles(ws, hid, column))
    ]


def owed_columns(ws: Workspace, hid: str) -> list[str]:
    """The columns the researcher named a common cause of a pair of ``hid`` and placed before the
    exposure: the plan of ``hid`` adjusts for each unless the researcher left it out
    (``left_out_by_researcher``). An agent's role or order owes nothing."""
    hypothesis = hypothesis_of(ws, hid) or {}
    ends = {*(hypothesis.get("exposure") or []), *(hypothesis.get("outcome") or [])}
    columns = dict.fromkeys(r.subject for r in records(ws) if r.kind == COLUMN_TIME)
    return [
        c
        for c in columns
        if c not in ends
        and researcher_tier(ws, c) == "before"
        and any((r.by, r.value) == ("researcher", "common_cause") for r in _roles(ws, hid, c))
    ]


def mediated_sources(ws: Workspace, hid: str) -> dict[str, str]:
    """The columns of ``hid`` a mediator is said to be, each with who said it: ``agent`` for a
    mediator rival the hypothesis stage proposed (never settled by the table), ``researcher`` for
    a role of theirs. Adjusting for such a column holds part of the effect fixed."""
    hypothesis = hypothesis_of(ws, hid) or {}
    ends = {*(hypothesis.get("exposure") or []), *(hypothesis.get("outcome") or [])}
    found = {
        c: "agent"
        for rival in (hypothesis.get("inquiry") or {}).get("rivals") or []
        if rival.get("kind") == "mediator"
        for c in rival.get("columns") or []
        if c not in ends
    }
    for column in variables_of(ws):
        if column not in ends and bad_role(ws, hid, column) is not None:
            found[column] = "researcher"
    return found


#: The roles of the researcher's that bar a column from the adjustment of a hypothesis unless the
#: researcher decides to keep adjusting for it (``mediated_answer``).
BAD_ROLES = ("mediator", "collider")
#: Why each of them bars the column, in words the researcher reads.
ROLE_BAR = {
    "mediator": "you said it is a step between the exposure and the outcome, and adjusting for it "
    "would hold that path fixed and hide part of the effect",
    "collider": "you said it is changed by both the exposure and the outcome, and adjusting for "
    "it would open a path between them that is not a cause",
}


def bad_role(ws: Workspace, hid: str, column: str) -> str | None:
    """The role of ``column`` for ``hid`` that the researcher gave it and that bars it from the
    adjustment (``BAD_ROLES``); None when they gave it none. An agent's role never bars."""
    given = [r for r in _roles(ws, hid, column) if r.by == "researcher"]
    return next((str(r.value) for r in given if r.value in BAD_ROLES), None)


def barred_by_role(ws: Workspace, hid: str, column: str) -> str | None:
    """Why the researcher's role of ``column`` bars it from the adjustment of ``hid``, in words;
    None when they gave it no such role, or decided to keep adjusting for it."""
    role = bad_role(ws, hid, column)
    if role is None:
        return None
    kept = mediated_answer(ws, hid, column)
    return None if kept is not None and kept.value == KEPT_ADJUSTING else ROLE_BAR[role]


def mediated_columns(ws: Workspace, hid: str) -> list[str]:
    """The columns of ``mediated_sources``."""
    return list(mediated_sources(ws, hid))


#: The value of the researcher's record that keeps adjusting for a column a mediator is said to be.
KEPT_ADJUSTING = "kept_adjusting"


def mediated_answer(ws: Workspace, hid: str, column: str) -> Decision | None:
    """The researcher's answer on adjusting for the mediated ``column`` of ``hid``: keep it
    (``KEPT_ADJUSTING``, with their reason) or take it out (``LEFT_OUT``); None while unanswered.
    It is asked once: a later set does not ask again."""
    r = in_force(records(ws), ADJUSTMENT_SET, left_out_subject(hid, column))
    if r is not None and r.by == "researcher" and r.value in (KEPT_ADJUSTING, LEFT_OUT):
        return r
    return None


def answer_mediated(ws: Workspace, hid: str, column: str, value: str, reason: str) -> None:
    """Record the researcher's answer to the question on a mediated column."""
    write(
        ws,
        kind=ADJUSTMENT_SET,
        subject=left_out_subject(hid, column),
        value=value,
        by="researcher",
        reason=reason,
    )


#: The value of the researcher's record that leaves one column out of the set of a hypothesis.
LEFT_OUT = "left_out"


def left_out_subject(hid: str, column: str) -> str:
    """The subject of a decision on one column of the set of ``hid``; the set's own is ``hid``."""
    return f"{hid}:{column}"


def leave_out(ws: Workspace, hid: str, column: str, reason: str) -> None:
    """The researcher leaves ``column`` out of the set of ``hid``, for their ``reason``: a record
    of its own, so the set stays whoever chose it."""
    subject = left_out_subject(hid, column)
    write(ws, kind=ADJUSTMENT_SET, subject=subject, value=LEFT_OUT, by="researcher", reason=reason)


def left_out_by_researcher(ws: Workspace, hid: str) -> dict[str, Decision]:
    """Each column of ``owed_columns`` that the researcher left out of the set of ``hid``, with
    their record, whose reason is theirs. A later record of theirs on the column with another
    value takes the leaving out back."""
    held = records(ws)
    found = {}
    for column in owed_columns(ws, hid):
        r = in_force(held, ADJUSTMENT_SET, left_out_subject(hid, column))
        if r is not None and (r.by, r.value) == ("researcher", LEFT_OUT) and r.reason.strip():
            found[column] = r
    return found


def recorded_common_causes(ws: Workspace, hid: str) -> list[str]:
    """The columns of the table that any record in force (the researcher's or an agent's) calls a
    common cause of a pair of ``hid``, in dictionary order."""
    hypothesis = hypothesis_of(ws, hid) or {}
    ends = {*(hypothesis.get("exposure") or []), *(hypothesis.get("outcome") or [])}
    return [
        column
        for column in variables_of(ws)
        if column not in ends and any(r.value == "common_cause" for r in _roles(ws, hid, column))
    ]


def left_out_causes(ws: Workspace, hid: str, adjusted: Sequence[str]) -> dict[str, str]:
    """Each recorded common cause of ``hid`` that the set ``adjusted`` leaves out, with the reason
    it was left out: the decision recorded on the column (the researcher's or the agent's), else
    the reason the agent gave for the column's role when it chose the set; empty when none was
    given. Code never adds the column: the set is the agent's or the researcher's to choose."""
    from logos_experiment_design.workbench import state  # noqa: PLC0415

    held = records(ws)
    roles = ((ws.get(state.ADJUSTMENT) or {}).get(hid) or {}).get("roles") or {}
    found = {}
    for column in recorded_common_causes(ws, hid):
        if column in adjusted:
            continue
        decision = in_force(held, ADJUSTMENT_SET, left_out_subject(hid, column))
        said = decision.reason if decision is not None and decision.value == LEFT_OUT else ""
        found[column] = (said or (roles.get(column) or {}).get("reason") or "").strip()
    return found


def record_left_out(ws: Workspace, hid: str, adjusted: Sequence[str], by: str) -> list[str]:
    """Write, for each recorded common cause the set leaves out, a decision on the column with the
    reason given for it, as ``by`` (the one who chose the set); a decision the researcher already
    holds on the column stays. The columns written."""
    held = records(ws)
    written = []
    for column, reason in left_out_causes(ws, hid, adjusted).items():
        current = in_force(held, ADJUSTMENT_SET, left_out_subject(hid, column))
        if not reason or (current is not None and current.value == LEFT_OUT):
            continue
        if write(
            ws,
            kind=ADJUSTMENT_SET,
            subject=left_out_subject(hid, column),
            value=LEFT_OUT,
            by=by,
            reason=reason,
        ):
            written.append(column)
    return written


def bears_on_both(ws: Workspace, hid: str, column: str) -> bool:
    """Whether an agent's judgment of ``column`` leaves its order with the exposure a premise of
    the claim: its role is contested or ``cannot_tell``, or its parts tie it to both ends, each
    by a part answered yes or cannot tell (it changes the end, or the end changes it). A column
    no agent stated a role for is no premise of the claim."""
    for role in _roles(ws, hid, column):
        if role.value in ("contested", "cannot_tell"):
            return True
        if role.parts is None:
            if role.value in ("common_cause", "mediator", "collider"):
                return True
            continue
        on = {k: getattr(role.parts, k).answer in ("yes", "cannot_tell") for k in ROLE_PARTS[:4]}
        if (on["exposure_changes_it"] or on["it_changes_exposure"]) and (
            on["outcome_changes_it"] or on["it_changes_outcome"]
        ):
            return True
    return False


def researcher_tier(ws: Workspace, column: str) -> str | None:
    """The researcher's word on ``column`` from the order in force (``before`` or ``after``),
    when the researcher stated it; else None. A tier they said is unknown places nothing."""
    tier = in_force(records(ws), COLUMN_TIME, column)
    if tier is None or tier.by != "researcher" or tier.value not in TIME_TIERS:
        return None
    return "before" if tier.value == "before" else "after"


def margin_state(ws: Workspace, hid: str) -> str:
    """What the margin record in force of ``hid`` says about the question: ``stated`` for a
    positive number of the researcher, ``asked_none`` when the researcher answered and gave none,
    ``not_asked`` when no answer of theirs stands (no record, or the agent's)."""
    found = in_force(records(ws), MARGIN, hid)
    if found is None or found.by != "researcher":
        return "not_asked"
    return "stated" if researcher_margin(ws, hid) is not None else "asked_none"


def researcher_margin(ws: Workspace, hid: str) -> Decision | None:
    """The margin record in force of ``hid`` when it is the researcher's and states a positive
    number, in the units of the question that asked it; else None."""
    found = in_force(records(ws), MARGIN, hid)
    if (
        found is None
        or found.by != "researcher"
        or isinstance(found.value, bool)
        or not isinstance(found.value, int | float)
        or found.value <= 0
    ):
        return None
    return found


def margin_in_force(ws: Workspace, hid: str) -> Decision | None:
    """The margin record in force of ``hid`` when it states a positive number, whoever decided it:
    the researcher's answer, or the agent's proposal with its reason. The researcher's answer
    always outranks the agent's, so this is theirs once they gave one."""
    found = in_force(records(ws), MARGIN, hid)
    if (
        found is None
        or found.by not in ("researcher", "agent")
        or isinstance(found.value, bool)
        or not isinstance(found.value, int | float)
        or found.value <= 0
    ):
        return None
    return found


def researcher_order(
    ws: Workspace,
    column: str,
    word: str,
    reason: str = "",
    refs: Sequence[str] = (),
    answer_ref: str = "",
    said: str = "",
    answer: Any | None = None,
) -> None:
    """The researcher's word on the order of ``column`` with the exposure, as its tier. Their
    ``unknown`` is kept as their "cannot tell" (``CANNOT_TELL``): it places nothing, so the order
    an agent argues for the column stays in force as a proposal, and the column is not asked
    again. Any other word writes nothing; the caller passes ``unknown`` only when they said it."""
    if word not in TIER_OF_WORD and word != CANNOT_TELL:
        return
    write(
        ws,
        kind=COLUMN_TIME,
        subject=column,
        value=TIER_OF_WORD.get(word, CANNOT_TELL),
        by="researcher",
        reason=reason or "the researcher's answer on when the column was recorded",
        evidence_refs=refs,
        # an earlier answer used again rests on the answer it was given at (``answer_ref``, and
        # their words ``said``); without it the record is refused as theirs. A new one is the
        # answer running now.
        **({"answer_ref": answer_ref or refs[0], "said": said, "answer": answer} if refs else {}),
    )


def researcher_by_measured(ws: Workspace, hid: str, quote: str) -> None:
    """The researcher's typed word that the exposure of ``hid`` was set only by causes the table
    measures, with their line as the reason. Only a line they typed calls this."""
    write(
        ws,
        kind=ASSIGNMENT,
        subject=hid,
        value=ASSIGNMENT_BY_MEASURED,
        by="researcher",
        reason=quote,
    )


def by_measured_ready(ws: Workspace, hid: str, rivals: Sequence[dict[str, Any]]) -> bool:
    """Whether the one thing left between the claim of ``hid`` and an effect under the assumption
    of no unmeasured common cause is the researcher's word: the rivals that lower the claim and
    stay open are all causes no column measures, the order of every column is settled, no cause
    that no column measures is recorded, and the researcher has not said it already."""
    open_ = [r for r in rivals if r.get("kind") in LOWERS_KIND and not r.get("handled")]
    if not open_ or not all(is_unmeasured(r) for r in open_):
        return False
    held = records(ws)
    found = in_force(held, ASSIGNMENT, hid)
    if found is not None and (found.by, found.value) == ("researcher", ASSIGNMENT_BY_MEASURED):
        return False
    hypothesis = hypothesis_of(ws, hid) or {}
    pairs = product(hypothesis.get("exposure") or [], hypothesis.get("outcome") or [])
    return not any(unmeasured_causes(held, e, o) for e, o in pairs)


def agent_order(ws: Workspace, column: str, reason: str) -> None:
    """The design agent's order of ``column`` before the exposure, on its stated reason: a
    proposal, since the reason names no ground code can check."""
    write(ws, kind=COLUMN_TIME, subject=column, value="before", by="agent", reason=reason)


def source_problems(
    ws: Workspace, hypothesis: dict[str, Any], column: str, parts: RoleParts
) -> list[str]:
    """The parts of the role of ``column`` known from a source the stage does not hold (a card
    or a passage the records cite), or from a passage bound to neither the column nor the pair of
    ``hypothesis`` (``logos_engine.decisions.part_source_problems``)."""
    held = records(ws)
    known = {ref for r in held for ref in r.evidence_refs if ref.startswith(("card:", "passage:"))}
    pair = [*(hypothesis.get("exposure") or []), *(hypothesis.get("outcome") or [])]
    return part_source_problems(parts, known, held, [column, *pair])


def order_refusal(ws: Workspace, columns: dict[str, str]) -> str | None:
    """Why an agent's order of one of ``columns`` (column to reason) may not stand, or None."""
    for column, reason in columns.items():
        why = refusal(
            ws, kind=COLUMN_TIME, subject=column, value="before", by="agent", reason=reason
        )
        if why:
            return why
    return None


def _form(program: dict[str, Any]) -> str:
    from logos_experiment_design import programs  # noqa: PLC0415

    if programs.reads_per_step(program):
        return "per_step"
    return "categorical" if program.get("reference_level") is not None else "linear"


def _form_words(program: dict[str, Any]) -> str:
    exposure = ", ".join(program.get("exposure") or [])
    for t in program.get("transforms") or []:
        if t["kind"] == "scale_mean" and t["variables"] == (program.get("exposure") or [])[:1]:
            scores = sorted((t.get("scores") or {}).items(), key=lambda kv: kv[1])
            if scores:
                steps = " < ".join(label for label, _ in scores)
                return f"{exposure} enters as a number, one step per level in the order {steps}"
    if program.get("reference_level") is None:
        return f"{exposure} enters as a number"
    return f"{exposure} compared with its level {program['reference_level']}"


def _placed_by_researcher(ws: Workspace, columns: Sequence[str]) -> list[Decision]:
    """The researcher's confirmed ``before`` of each of ``columns``, when every one has one; an
    empty list otherwise (a set with one column nobody confirmed rests on code alone)."""
    held = records(ws)
    found = [in_force(held, COLUMN_TIME, c) for c in columns]
    if not columns or any(
        r is None or (r.by, r.status, r.value) != ("researcher", "confirmed", "before")
        for r in found
    ):
        return []
    return [r for r in found if r is not None]


def sync(ws: Workspace, hid: str) -> None:
    """Write the parts of the design of ``hid`` as its program and decision rule hold them."""
    from logos_experiment_design.workbench import state  # noqa: PLC0415
    from logos_experiment_design.workbench.choices import applied_population  # noqa: PLC0415

    program = mapping(ws, "programs").get(hid)
    if program is None:
        return
    covariates = sorted(program.get("covariates") or [])
    # code builds every part, its prelude included, and the agent changes parts
    chosen = (ws.get(state.ADJUSTMENT) or {}).get(hid)
    if chosen is not None:
        left = sorted(set(chosen["covariates"]) - set(covariates))
        reason = _reason(chosen) + (
            f" Code left out {', '.join(left)}, which the design cannot adjust for as it stands."
            if left
            else ""
        )
        by, refs = chosen.get("by", "agent"), chosen.get("refs") or []
        _part(ws, ADJUSTMENT_SET, hid, covariates, by, reason, refs)
    elif said := _placed_by_researcher(ws, covariates):
        # code's set is every column the researcher placed before the exposure: it rests on
        # their answers, which the record names, so it stands and credits them
        write(
            ws,
            kind=ADJUSTMENT_SET,
            subject=hid,
            value=covariates,
            by="code",
            reason=f"{CODE_SET}; each was placed before the exposure by the researcher's answer",
            derived=True,
            rests_on=[r.id for r in said],
        )
    else:
        _part(ws, ADJUSTMENT_SET, hid, covariates, "code", CODE_SET)
    _exposure_form(ws, hid, program)
    _rows(ws, hid, program, applied_population(ws, hid))
    _family(ws, hid, program)
    _margin(ws, hid)
    _anchors(ws, hid, program)


def approved_set(ws: Workspace, hid: str) -> list[str] | None:
    """The main set of ``hid`` the researcher approved at the lock of an earlier run, carried into
    this one; None when there is none. The columns that are not in this table are left out."""
    found = in_force(records(ws), ADJUSTMENT_SET, hid)
    if (
        found is None
        or (found.by, found.status) != ("researcher", "confirmed")
        or carried_from(found) is None
        or not isinstance(found.value, list)
    ):
        return None
    # the columns code added to the set they approved stay with it, as code's choice
    added = in_force(records(ws), ADJUSTMENT_SET, code_added_subject(hid))
    extra = (
        list(added.value)
        if added is not None
        and added.by == "code"
        and carried_from(added) is not None
        and isinstance(added.value, list)
        else []
    )
    known = variables_of(ws)
    return [str(c) for c in dict.fromkeys([*found.value, *extra]) if c in known]


#: The fields of the estimand a finding about the estimated quantity bears on.
_ESTIMAND_FIELDS = ("population", "exposure", "outcome", "summary_measure", "effect_measure")


def _anchors(ws: Workspace, hid: str, program: dict[str, Any]) -> None:
    """The records ``analysis:<hid>`` (the program and the contrast it computes) and
    ``estimand:<hid>`` (the quantity it estimates), so a review finding about either has a record
    to bear on and reads ``changed`` once the program or the estimand is replaced."""
    from logos_contract.artifacts import IndexedExperiment  # noqa: PLC0415

    from logos_experiment_design import programs  # noqa: PLC0415

    sha = programs.sha(IndexedExperiment.model_validate(program))
    _part(
        ws,
        "analysis",
        hid,
        {"program_sha256": sha[:12], "contrast": _form_words(program)},
        "code",
        "the program this hypothesis is tested with and the contrast it computes",
    )
    estimand = mapping(ws, "estimands").get(hid)
    if estimand:
        value = {k: estimand[k] for k in _ESTIMAND_FIELDS if estimand.get(k)}
        _part(ws, "estimand", hid, value, "code", "the quantity the plan estimates")
    for node in selected.findings_for(ws, hid, include_exploratory=True):
        method = node.get("method") or {}
        if method.get("approach") != selected.CODE:
            continue
        code = method.get("code") or ""
        aid = selected.analysis_id(hid, node["node_id"])
        _part(
            ws,
            "analysis",
            aid,
            {
                "node_id": node["node_id"],
                "code_sha256": selected.code_digest(code),
                "returns": read_code(code),
            },
            "code",
            "the code and returned quantity of the chosen finding",
        )


def approve_adjustments(ws: Workspace) -> None:
    """The researcher approved the plan: the columns of the main set of each hypothesis that the
    agent chose, with its role and reason for each in its words, are their decision. A column
    code added (a rival, a named confounder, a grounded column) is code's, recorded apart and
    resting on theirs. The record is published and a later run on the same file takes it. A
    hypothesis the agent chose no set for keeps code's default as code's record: it is read again
    from the researcher's later timing, so approving the plan never pins it as theirs."""
    from logos_experiment_design.workbench import state  # noqa: PLC0415

    chosen = ws.get(state.ADJUSTMENT) or {}
    for h in hypotheses_of(ws):
        program = mapping(ws, "programs").get(h["id"])
        if program is None:
            continue
        covariates = sorted(program.get("covariates") or [])
        agent = chosen.get(h["id"])
        if agent is None:
            continue
        added = [c for c in covariates if c not in agent["covariates"]]
        approved = [c for c in covariates if c not in added]
        roles = agent.get("roles") or {}
        said = "; ".join(
            f"{c} {role_words(ws, h['id'], c, g['role'])}: {g['reason']}" for c, g in roles.items()
        )
        found = write(
            ws,
            kind=ADJUSTMENT_SET,
            subject=h["id"],
            value=approved,
            by="researcher",
            proposed_by="agent",
            reason="the main set approved with the plan" + (f". Roles: {said}" if said else ""),
            evidence_refs=pair_ref(h),
        )
        if added and found is not None:
            write(
                ws,
                kind=ADJUSTMENT_SET,
                subject=code_added_subject(h["id"]),
                value=added,
                by="code",
                reason=f"code added {', '.join(added)} to the set the researcher approved",
                derived=True,
                rests_on=[found.id],
                evidence_refs=pair_ref(h),
            )
            publish(ws)


def approve_floor_rules(ws: Workspace) -> None:
    """The researcher locked a plan that shows each floor rule and each missing-code rule code drew
    from their data-step answer: their approval is a record of its own, beside code's, with the
    same value."""
    held = records(ws)
    for subject in dict.fromkeys(r.subject for r in held if r.kind == ROWS_KEPT):
        r = in_force(held, ROWS_KEPT, subject)
        if (
            r is not None
            and (":floor:" in subject or ":codes:" in subject)
            and (r.by, r.stage) == ("code", STAGE)
        ):
            write(
                ws,
                kind=ROWS_KEPT,
                subject=subject,
                value=r.value,
                by="researcher",
                reason="the rule shown at the lock, approved with the plan",
                evidence_refs=r.evidence_refs,
            )


def comparison_reply(ws: Workspace, hid: str) -> dict[str, Any]:
    """What the researcher's answer to ``ask_comparison`` gave for ``hid``: ``variable``,
    ``contrast`` (None when the reply gave none) and ``unread``, the parts of the reply that code
    could not read; empty when they gave none, or said they do not know. Read from the record,
    never stored."""
    found = researcher_answer(records(ws), EXPOSURE_FORM, hid)
    return dict(found.value) if found is not None and isinstance(found.value, dict) else {}


def _exposure_form(ws: Workspace, hid: str, program: dict[str, Any]) -> None:
    from logos_experiment_design import derived  # noqa: PLC0415
    from logos_experiment_design.workbench import state  # noqa: PLC0415

    value, words = _form(program), _form_words(program)
    held = researcher_answer(records(ws), EXPOSURE_FORM, hid)
    if held is not None and not isinstance(held.value, str):
        return  # the researcher's reply on whom to compare is the record; the design reads it
    chosen = (ws.get(state.COMPARISON) or {}).get(hid)
    if (made := derived.choice_of(ws, hid)) is not None:
        # the exposure is a column the agent derived: its kind is the form, its formula the words
        by, refs = made.get("by", "agent"), made.get("refs") or []
        said = f"{made['into']} = {derived.formula(made)}: {_reason(made)}"
        _part(ws, EXPOSURE_FORM, hid, made["kind"], by, said, refs)
    elif chosen is not None:
        by, refs = chosen.get("by", "agent"), chosen.get("refs") or []
        _part(ws, EXPOSURE_FORM, hid, value, by, f"{words}: {_reason(chosen)}", refs)
    else:
        _part(ws, EXPOSURE_FORM, hid, value, "code", f"{words}, code's default for the exposure")


def _rows(ws: Workspace, hid: str, program: dict[str, Any], chosen: dict[str, Any] | None) -> None:
    value = {
        "filters": [chosen["filter"]] if chosen is not None else [],
        "population": list(program.get("population") or []),
    }
    if chosen is not None:
        by, refs = chosen.get("by", "agent"), chosen.get("refs") or []
        _part(ws, ROWS_KEPT, hid, value, by, _reason(chosen), refs)
        return
    why = "the rows code's rules keep: the compared groups and the filters the snapshot requires"
    _part(ws, ROWS_KEPT, hid, value, "code", why)


def _family(ws: Workspace, hid: str, program: dict[str, Any]) -> None:
    from logos_experiment_design.workbench import state  # noqa: PLC0415

    family = program["family"]
    held = ws.get(state.KEY) or {}
    picked = (held.get("families") or {}).get(hid)
    if picked != family:
        _part(ws, FAMILY, hid, family, "code", "code built the design with this family")
        return
    chosen = (held.get("chosen_by") or {}).get(hid) or {}
    by, refs = chosen.get("by", "agent"), chosen.get("refs") or []
    _part(ws, FAMILY, hid, family, by, _reason(chosen), refs)


def _margin(ws: Workspace, hid: str) -> None:
    rule = mapping(ws, "decision_rules").get(hid)
    if rule is None:
        return
    if researcher_answer(records(ws), MARGIN, hid) is not None:
        return  # the researcher's own record is the margin; the rule is read from it
    if margin_in_force(ws, hid) is not None:
        # the agent's proposal is the margin, in the units of its question; the rule holds it as
        # the test reads it (a log odds ratio for a share in points), so writing the rule's number
        # back would convert it again at the next build
        return
    if rule.get("sesoi") is None:
        _part(ws, MARGIN, hid, None, "code", str(rule.get("sesoi_source") or ""))


def sync_all(ws: Workspace) -> None:
    for h in hypotheses_of(ws):
        sync(ws, h["id"])


def plan_records(ws: Workspace, columns: Sequence[str] = ()) -> list[dict[str, Any]]:
    """The records in force that the plan of each hypothesis rests on, one entry each, for the
    researcher to check and object to by id: the parts of each design, then the order of each
    column a program adjusts for and of each of ``columns``."""
    held = records(ws)
    found: list[Decision] = []
    order: list[str] = []
    for h in hypotheses_of(ws):
        hid = h["id"]
        found += [r for kind in PLAN_KINDS if (r := in_force(held, kind, hid)) is not None]
        for node in selected.findings_for(ws, hid, include_exploratory=True):
            aid = selected.analysis_id(hid, node["node_id"])
            if (r := in_force(held, "analysis", aid)) is not None:
                found.append(r)
        order += (mapping(ws, "programs").get(hid) or {}).get("covariates") or []
    for column in dict.fromkeys([*order, *columns]):
        if (r := in_force(held, COLUMN_TIME, column)) is not None:
            found.append(r)
    exploratory = selected.exploratory_findings(ws)
    return [
        {
            "id": r.id,
            "kind": r.kind,
            "subject": r.subject,
            "value": r.value,
            "by": r.by,
            "status": r.status,
            "reason": r.reason,
            **({"exploration_only": exploratory[r.subject]} if r.subject in exploratory else {}),
        }
        for r in found
    ]
