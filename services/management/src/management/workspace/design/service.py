"""A design Workspace's designs, as the Study Record keeps them.

A design is one object of kind ``design.protocol``. Version 1 is its draft, made when it is
created: the question and the data facts it was pinned on. The researcher's work on the draft is
a sequence of events on that object (``design.decided``, ``design.deviation``,
``design.statement``, ``design.refreshed``), each written once; the draft is their fold. Each
submission is a new version of the object, ``proposed``, holding the whole Protocol; the Project
Manager approves it (and it is locked at once as a new ``committed`` version with its hash) or
returns it (``rejected``). Assignments are events of the Workspace (``design.assigned``).

The dry run and the critique add the run function the researcher's agent wrote
(``design.run_function``; else the platform's), the dry runs (``design.dry_run``), the independent
critique (``design.critique``) and the researcher's answers to the critique
(``design.critique_answered``). The Protocol of the draft carries the dry run and the critique that
are valid for it: a dry run is valid for one plan hash (the Protocol without the statement, and the
run function), a review for what makes the main number (``logos_design.reviewed``)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal
from uuid import UUID

from fastapi.concurrency import run_in_threadpool
from logos_data.review import PERSON, Point, as_it_stands
from logos_data.statements import SETTLED, before_outcome, timing
from logos_dataset.steps import CODE
from logos_design import Decisions, Deviation, fill, inputs, reviewed
from logos_design import check as dry_check
from logos_design import critique as review
from logos_design.fill import Aggregates, Filled, weigh
from logos_design.model import (
    CritiqueItem,
    DataFacts,
    DryRun,
    LookFact,
    Protocol,
    QuestionFacts,
)
from logos_design.own import estimators
from logos_design.problems import DesignError, Problem
from logos_design.runfn import source as platform_source
from sqlalchemy import and_, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from management.core import ablation
from management.core.roles import ProjectRole
from management.workspace.assigned import ASSIGNED
from management.workspace.models import StudyRecord, Workspace
from management.workspace.opened import outcome_read
from management.workspace.record import Actor, append_record
from management.workspace.statements import known

KIND = "design.protocol"
EVENTS = (
    "design.decided",
    "design.deviation",
    "design.statement",
    "design.refreshed",
    "design.run_function",
    "design.critique_answered",
)
DRY_RUN, CRITIQUE = "design.dry_run", "design.critique"
SIZE_ANSWERED = "design.researcher_answered"
DRY_RUN_STARTED = "design.dry_run_started"
#: a rehearsal a restart of the server cut off: no try is spent (``continuity.JOBS``)
DRY_RUN_LOST = "design.dry_run_lost"
AGGREGATES = "design.aggregates"
DRAFTED = "design.answer_drafted"
#: why a plan does not read the version Data published in place of its own (``follow``)
DATA_KEPT = "design.data_kept"
#: How the hypotheses of one input document are read together, as the researcher set it: an event
#: of the family (``object_kind`` ``design.family``, ``object_id`` the family's key).
FAMILY = "design.family"
#: A reading of the plan after the first: what changed in the main part, and the points still open.
VERIFIED = "design.critique_verified"
FAMILY_KIND = "design.family"
#: The statuses in which the draft can still be changed: a submitted version waits for the
#: Project Manager; a change of a committed one opens a new version (``reopened``).
EDITABLE = ("draft", "rejected", "committed")
#: a plan the Project Manager approved: what runs is what was read then
LOCKED = "committed"
#: the fields one answer about the smallest difference sets together
SESOI_WITH = {"sesoi_basis": "sesoi", "sesoi_source": "sesoi"}

#: said while the size that matters was set before the numbers of the outcome changed this much
UNIT_DOUBT = "check that the smallest size that matters is in the same unit."


@dataclass
class Design:
    object_id: str
    workspace_id: str
    title: str
    created_by: str | None
    question: QuestionFacts
    data: DataFacts
    data_workspace_id: str
    #: What a correction of the data did to the outcome's numbers since the size that matters was
    #: set, when it may have changed their unit (``facts.outcome_change``).
    size_doubt: str | None = None
    handoff: dict[str, Any] | None = None
    #: The level of each primary test the configuration gave when the design was made
    #: (``design.alpha``); None: the standard's.
    alpha: float | None = None
    decisions: Decisions | None = None
    #: The level the design's input asked for, and whether a person chose the one it has.
    level_asked: Literal["exploration", "confirmation"] | None = None
    level_by: Literal["researcher", "platform"] = "researcher"
    deviations: list[Deviation] = field(default_factory=list)
    statement: str | None = None
    last_seq: int = 0
    versions: list[dict[str, Any]] = field(default_factory=list)
    run_source: str | None = None
    #: Every run function recorded for the design: a locked version runs the one it was locked with.
    run_sources: list[str] = field(default_factory=list)
    run_by: str = "platform"
    dry_runs: list[dict[str, Any]] = field(default_factory=list)
    critic: dict[str, Any] | None = None
    critic_runs: int = 0
    #: the last independent reading of the plan
    read: dict[str, Any] | None = None
    #: for each reading of the plan, its word on the points before it and the answers given since
    #: (``logos_data.review.as_it_stands``)
    rounds: list[tuple[dict[str, Any], list[tuple[str, dict[str, Any]]]]] = field(
        default_factory=lambda: [({}, [])]
    )
    #: the change of the question the researcher accepted, by the hash of its text
    promised: str | None = None
    started: dict[str, Any] = field(default_factory=dict)
    #: the plan each rehearsal was started on, by job
    runs_plan: dict[str, str | None] = field(default_factory=dict)
    accepted: list[str] = field(default_factory=list)
    #: The fields the assistant set by itself, with nobody asked.
    alone: list[str] = field(default_factory=list)
    #: The assistant's reason for each field it set, by field.
    whys: dict[str, str] = field(default_factory=dict)
    #: The counts and spreads the power step read, by what they were computed for
    #: (``aggregates.key_of``).
    aggregates: dict[str, dict[str, Any]] = field(default_factory=dict)
    #: The other design whose locked version holds the same sealed rows, when it was loaded.
    sealed_held_by: str | None = None
    #: The project locks a plan only after an independent review, when it was loaded.
    review_first: bool = False
    #: Asked for the size here, they did not know it or left it to the assistant: whatever it
    #: then takes is its own choice, the size of the question too.
    size_left: bool = False
    #: Why it stays on its ``data`` or its ``question`` (``DATA_KEPT``): a limit until it moves.
    kept: dict[str, str] = field(default_factory=dict)
    #: The document the plan was made from, as it stands for the question it answers now.
    input: dict[str, Any] | None = None
    #: Every question it answered, by its key: it is one plan through all of them.
    asked_as: list[str] = field(default_factory=list)
    #: A finished run read its outcome on every row, none being kept aside (``with_exposure``).
    outcome_read: bool = False
    #: The fields nobody chose yet: code filled them in from the question.
    given: list[str] = field(default_factory=list)
    #: No version of the question asks for it any more: it stays to be read (``kept`` says why).
    closed: bool = False
    #: Who drafted its statement: the actor kind.
    statement_by: str = "user"
    #: The choices made for the question before, until confirmed: what each ``was``, and ``by``
    #: whom (``PERSON``, the assistant alone, or the platform).
    opened_again: dict[str, dict[str, Any]] = field(default_factory=dict)
    #: How the hypotheses of the design's family are read together (``FAMILY``), when set.
    family_choice: dict[str, Any] | None = None
    #: What a change of the locked plan opened, for whoever made it (``change``).
    opened: str = ""

    @property
    def size_given(self) -> bool:
        """The plan uses the size the researcher gave with the question: they typed the question
        in, or it was handed on as theirs. A package that does not say so claims nothing."""
        asked = (self.question.hypothesis or {}).get("asked") or {}
        return self.keeps_size and (self.handoff is None or "sesoi_given_by" in asked)

    @property
    def keeps_size(self) -> bool:
        """The plan uses the size its question set: no choice of the assistant's. A question handed
        on says its size itself (``asked``, copied by code): one the assistant wrote as the
        suggestion of the input when it made the plan is the assistant's."""
        h = self.question.hypothesis or {}
        told = (h.get("sesoi_suggestion") or {}).get("value")
        if h.get("asked"):
            told = h["asked"].get("sesoi")
        mine = getattr(self.decisions, "sesoi", None)
        return mine is not None and not self.size_left and mine == told

    @property
    def unasked(self) -> list[str]:
        """What the assistant set with nobody asked, without the size the question set."""
        size = ("sesoi", *SESOI_WITH) if self.keeps_size else ()
        return [f for f in self.alone if f not in size]

    @property
    def family_key(self) -> str | None:
        return self.question.family.key if self.question.family is not None else None

    @property
    def revision(self) -> int:
        """The latest saved change to the draft or the family rule that shapes its plan."""
        return max(self.last_seq, (self.family_choice or {}).get("seq", 0))

    @property
    def latest(self) -> dict[str, Any]:
        return self.versions[-1]

    @property
    def status(self) -> str:
        return self.latest["status"]

    @property
    def locked(self) -> bool:
        """The plan as it stands is the locked one: nothing changed it since. One with a change
        under way is a draft again, and ``committed`` still names the version Execution runs."""
        held = self.committed
        return held is not None and self.status == LOCKED and self.last_seq <= held["seq"]

    @property
    def committed(self) -> dict[str, Any] | None:
        """The last version that was locked, whatever became of the plan since."""
        found = [v for v in self.versions if v["status"] == "committed"]
        return found[-1] if found else None


async def _rows(db: AsyncSession, workspace_id: UUID, object_id: str | None = None):
    query = select(StudyRecord).where(StudyRecord.workspace_id == workspace_id)
    if object_id is not None:
        query = query.where(StudyRecord.object_id == object_id)
    return list(await db.scalars(query.order_by(StudyRecord.seq)))


def by_agent_alone(row: StudyRecord) -> bool:
    """Whether the assistant took the decision of ``row`` with nobody asked: it says so with an
    empty ``approved_by``. A record made before that key could be empty was always approved."""
    body = row.payload
    return row.actor_kind == "agent" and "approved_by" in body and body["approved_by"] is None


def _decided(design: Design, row: StudyRecord) -> None:
    """The decisions of ``row``, and whose they are. A decision carries every field, so a field it
    leaves as it was keeps who set it; only the field it names or changes gets a new author."""
    body, before = row.payload, design.decisions
    now = Decisions.model_validate(body["decisions"])
    by_person = row.actor_kind == "user" and not body.get("prefilled")
    named = [f for f in (body.get("field"),) if f]
    named += [f for f, size in SESOI_WITH.items() if size in named]
    if by_agent_alone(row) and before is not None:
        # saying a value again does not take it from who set it
        named = [f for f in named if getattr(before, f, None) != getattr(now, f, None)]

    def left(field: str) -> bool:
        same = before is not None and getattr(before, field) == getattr(now, field)
        return same and field not in named

    if not left("sesoi"):
        design.size_doubt = None
    accepted = list(body.get("accepted") or [])
    if by_person:  # they answered for it themselves
        accepted = [f for f in accepted if f not in named]
    elif by_agent_alone(row):
        accepted = [f for f in accepted if f not in named]
    elif row.actor_kind == "agent":
        accepted += named
    design.given = [f for f in design.given if left(f) and f not in accepted]
    if body.get("prefilled"):
        design.level_asked, design.given = body.get("level_asked"), list(Decisions.model_fields)
    if not left("level") or ("level" in accepted and "level" not in design.accepted):
        design.level_by = "researcher" if by_person or "level" in accepted else "platform"
    kept = [f for f in design.accepted if f in Decisions.model_fields and left(f)]
    design.accepted = list(dict.fromkeys([*accepted, *kept]))
    alone = [f for f in design.alone if left(f)] + (named if by_agent_alone(row) else [])
    design.alone = list(dict.fromkeys(f for f in alone if f not in design.accepted))
    design.whys = {f: why for f, why in design.whys.items() if left(f)}
    chosen = [f for f in Decisions.model_fields if not left(f)]
    _confirmed(design, [*chosen, *(body.get("confirmed") or ())], row)
    if row.actor_kind == "agent" and body.get("why"):
        design.whys |= dict.fromkeys(named, str(body["why"]))
    design.decisions = now


def key_of(question: QuestionFacts) -> str:
    return f"{question.object_id}:{question.version}"


def _confirmed(design: Design, fields: list[str], row: StudyRecord) -> None:
    """Close the choices ``fields``: one the person had made waits for their word."""
    alone = row.actor_kind == "agent" and not row.payload.get("approved_by")
    design.opened_again = {f: x for f, x in design.opened_again.items()
                           if f not in fields or alone and x["by"] == PERSON}  # fmt: skip


def choices_of(design: Design) -> dict[str, dict[str, Any]]:
    """Every choice of the plan, with what it is and who made it; one still open from an earlier
    move as it was then."""
    held = design.decisions.model_dump(mode="json", exclude_defaults=True) | {
        "deviation": [d.model_dump(mode="json") for d in design.deviations],
        "statement": design.statement,
        "run_function": design.run_source and "code of its own",
        "family": (design.family_choice or {}).get("combine"),
    }  # fmt: skip
    alone = {*design.alone}
    alone |= {"run_function"} if design.run_by == "agent" else set()
    alone |= {"statement"} if design.statement_by == "agent" else set()
    given = {*design.given, *(["level"] if design.level_by == "platform" else [])}

    def by(f: str) -> str:
        return "the assistant" if f in alone else "the platform" if f in given else PERSON

    return {
        f: {"was": was, "by": by(f)}
        for f, was in held.items() if was not in (None, [], "", False)
    } | design.opened_again  # fmt: skip


def _asked_anew(design: Design, body: dict[str, Any]) -> None:
    """The plan goes on with a newer version of its question: no choice has an author until
    somebody makes it."""
    design.question = QuestionFacts.model_validate(body["question"])
    design.asked_as.append(key_of(design.question))
    design.kept.pop("question", None)
    design.handoff, design.input = body["handoff"], body["input"]
    design.decisions = Decisions.model_validate(body["decisions"])
    design.opened_again = body["opened"]
    design.accepted, design.alone, design.whys = [], [], {}
    design.given = list(Decisions.model_fields)
    design.level_asked, design.level_by = body["level_asked"], "platform"
    design.size_doubt, design.size_left, design.aggregates = None, False, {}
    design.deviations, design.statement = [], None
    design.run_source, design.run_by = None, "platform"


def _fold(rows: list[StudyRecord], object_id: str) -> Design | None:
    mine = [r for r in rows if r.object_id == object_id]
    first = next((r for r in mine if r.version == 1 and r.object_kind == KIND), None)
    if first is None:
        return None
    data = first.payload["data"]
    design = Design(
        object_id=object_id,
        workspace_id=str(first.workspace_id),
        title=data["title"],
        created_by=data.get("created_by"),
        question=QuestionFacts.model_validate(data["question"]),
        data=DataFacts.model_validate(data["data"]),
        data_workspace_id=data["data_workspace_id"],
        handoff=data.get("handoff"),
        alpha=data.get("alpha"),
        input=data.get("input"),
    )
    design.asked_as = [key_of(design.question)]
    statuses: dict[int, str] = {}
    # whoever created, decided, edited or submitted the plan, or approved what the assistant did
    made_by = {design.created_by}
    for row in mine:
        if row.kind.startswith("object.") and row.version is not None and row.status:
            if row.status == "proposed" and row.version not in statuses:
                design.critic_runs = 0  # the critique runs once per version to submit
            if row.version not in statuses:
                who, at_lock = row.actor_user_id, row.payload.get("data") or {}
                if who is not None and row.status == "proposed":
                    made_by.add(str(who))
                design.versions.append(
                    {
                        "version": row.version,
                        "status": row.status,
                        "seq": row.seq,
                        "created_at": row.created_at.isoformat(),
                        "by": None if who is None else str(who),
                        "hash": at_lock.get("lock_hash"),
                        "self_approved": row.status == "committed"
                        and (bool(at_lock.get("self_approved")) or str(who) in made_by),
                        "labels": list(row.labels or []),
                    }
                )
            statuses[row.version] = row.status
            for v in design.versions:
                if v["version"] == row.version:
                    v["status"] = row.status
                    if row.payload.get("reason"):
                        v["reason"] = row.payload["reason"]
                    if row.payload.get("taken_back"):
                        v["taken_back"] = True
        elif row.kind in EVENTS:
            design.last_seq = row.seq
            body = row.payload
            _confirmed(design, [row.kind.removeprefix("design.")], row)
            theirs = row.actor_kind == "user" or (
                row.kind == "design.decided" and "approved_by" not in body
            )  # a decision made before that key was always approved
            if who := row.actor_user_id if theirs else body.get("approved_by"):
                made_by.add(str(who))
            if row.kind == "design.decided":
                _decided(design, row)
            elif row.kind == "design.deviation":
                design.deviations = [Deviation.model_validate(d) for d in body["deviations"]]
            elif row.kind == "design.statement":
                design.statement, design.statement_by = body["statement"], row.actor_kind
            elif row.kind == "design.refreshed":
                design.data = DataFacts.model_validate(body["data"])
                design.kept.pop("data", None)
                if "question" in body:
                    _asked_anew(design, body)
                elif "input" in body:
                    design.input = body["input"]
                    design.question = inputs.in_unit_of(design.question, body["input"])
                if UNIT_DOUBT in (body.get("outcome_change") or ""):
                    design.size_doubt = body["outcome_change"]
            elif row.kind == "design.run_function":
                design.run_source = body["source"]
                design.run_by = body.get("by", "agent")
                if body.get("by") == "platform":
                    design.run_source = None
                else:
                    design.run_sources.append(body["source"])
            elif row.kind == "design.critique_answered":
                key, said, why = body["item_id"], body["resolution"], body.get("reason") or ""
                if key == review.PROMISE:
                    design.promised = body.get("text_sha256")
                design.rounds[-1][1].append((key, {
                    # an older record writes a disagreement as an answer
                    "answer": "disagree" if said == "answered" else said,
                    "reason": why if said != "limit" or why.strip() else review.NO_REASON,
                    "by": PERSON if row.actor_kind == "user" else "the assistant",
                }))  # fmt: skip
        elif row.kind == SIZE_ANSWERED and row.payload.get("stop") == "sesoi":
            design.size_left = row.payload.get("reads_as") in ("unknown", "delegated")
        elif row.kind == DRY_RUN_STARTED:
            design.started[row.payload["job_id"]] = row.created_at
            design.runs_plan[row.payload["job_id"]] = row.payload.get("plan_hash")
        elif row.kind == DRY_RUN:
            design.dry_runs.append({**row.payload["dry_run"], "seq": row.seq, "at": row.created_at})
            design.started.pop(row.payload.get("job_id"), None)
        elif row.kind == DRY_RUN_LOST:
            design.started.pop(row.payload["job_id"], None)
        elif row.kind == CRITIQUE:
            design.critic = {**row.payload, "seq": row.seq}
            design.critic_runs += bool(row.payload.get("independent"))  # a review that ran
            if row.payload.get("independent"):
                design.read = design.critic
        elif row.kind == DATA_KEPT:
            design.kept[row.payload.get("of", "data")] = row.payload["summary"]
            design.closed |= bool(row.payload.get("closed"))
        elif row.kind == AGGREGATES:
            design.aggregates[row.payload["key"]] = row.payload["aggregates"]
        elif row.kind == VERIFIED:
            _reread(design, row)
    return design


def _reread(design: Design, row: StudyRecord) -> None:
    """A later reading: the reviewer's word on each point, and what it read of the plan."""
    design.rounds.append((_checks(design, row.payload.get("checks", {})), []))
    if row.payload.get("main") is not None and design.critic is not None:
        # the reviewer read what changed: its new points join those of the review
        design.critic = {
            **design.critic,
            "independent": bool(row.payload.get("independent")),
            "items": [*design.critic["items"], *row.payload.get("items", [])],
            "main_sha256": row.payload["main_sha256"],
        }
        if row.payload.get("independent"):
            design.read = {**row.payload, "seq": row.seq}


def _checks(design: Design, checks: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """The reviewer's word on each point it read again, as ``as_it_stands`` reads it. An older
    record says ``resolved`` (None: nobody could read it) of the answer the point then had."""
    given = {key: said for _, answers in design.rounds for key, said in answers}
    none = {"answer": None, "reason": ""}
    return {
        key: {**c, "now": {**c["now"], "clear_when": review.CLEAR_WHEN}} if "now" in c
        else c if "closed" in c
        else {**given.get(key, none), "closed": c["resolved"], "why": c.get("why") or ""}
        for key, c in checks.items()
        if "closed" in c or c.get("resolved") is not None
    }  # fmt: skip


def reviewed_items(design: Design) -> tuple[list[CritiqueItem], dict[str, dict[str, Any]]]:
    """The critic's items as they stand on the record, and the answer to each item by its id, with
    the reviewer's word on it."""
    raw = {i["id"]: i for i in (design.critic or {}).get("items", [])}
    others = {key for _, answers in design.rounds for key, _ in answers} - set(raw)
    first = [
        Point(id=key, text=i["text"], where=i.get("where", ""), harm=i.get("harm", ""),
              evidence=[i["ref"]], important=i["verdict"] == "fix", rule=i.get("rule") or None,
              clear_when=review.CLEAR_WHEN)
        for key, i in raw.items()
    ] + [Point(id=key, text="") for key in others]  # fmt: skip
    held = as_it_stands(first, design.rounds)
    items = [
        CritiqueItem.model_validate(raw[p.id] | {
            "where": p.where, "text": p.text, "harm": p.harm, "rule": p.rule or "",
            "ref": ", ".join(p.evidence)[:80],
            "verdict": "fix" if p.important or p.rule else "limit",
        })
        for p in held if p.id in raw
    ]  # fmt: skip
    return items, {
        p.id: {"resolution": p.answer, "reason": p.reason, "by": p.by, "closed": p.closed,
               "why": p.why, "text_sha256": design.promised}
        for p in held if p.answer or p.closed is not None
    }  # fmt: skip


async def design_of(
    db: AsyncSession, workspace_id: UUID, object_id: str, *, for_update: bool = False
) -> Design | None:
    if for_update:
        # The Study Record serializes writes on this row. Lock it before checking the revision.
        await db.get(Workspace, workspace_id, with_for_update=True)
    design = _fold(await _rows(db, workspace_id, object_id), object_id)
    if design is not None:
        await _with_asked(db, workspace_id, design)
        if design.family_key is not None:
            _choose(design, await family_choice(db, workspace_id, design.family_key))
        await with_exposure(db, workspace_id, [design])
    return design


async def with_exposure(db: AsyncSession, workspace_id: UUID, designs: list[Design]) -> None:
    """Read again what the project asks of a lock, what else in it saw or holds the sealed rows
    of ``designs`` and which columns it says come after the outcome, so that every reader fills
    the same plan (``filled``)."""
    from management.projects.settings_service import effective_section
    from management.workspace.design.facts import _inherited, with_current_exposure
    from management.workspace.opened import reads_of

    project_id = await db.scalar(select(Workspace.project_id).where(Workspace.id == workspace_id))
    review_first = (await effective_section(db, project_id, "review"))["before_lock"]
    late = {c for c, said in timing(await known(db, project_id)).items()
            if said.status in SETTLED and before_outcome(said.value) is False}  # fmt: skip
    for design in designs:
        design.review_first = review_first
        if late and not design.locked:
            held_back = _inherited([c.name for c in design.data.columns], late)
            design.data = design.data.model_copy(update={"columns": [
                c.model_copy(update={"measured_after_outcome": True})
                if c.name in held_back and c.name != design.data.outcome else c
                for c in design.data.columns
            ]})  # fmt: skip
        if design.data.sealed is None:
            outcome = (design.decisions and design.decisions.outcome) or design.data.outcome
            design.outcome_read = await outcome_read(
                db, project_id, design.data.model_dump(mode="json"), outcome
            )
    if sealed := [d for d in designs if d.data.sealed is not None]:
        locked, reads = await _locked(db, project_id), await reads_of(db, project_id)
        withdrawn = await _withdrawn(db, project_id)
        for design in sealed:
            design.data = await with_current_exposure(db, project_id, design.data, reads)
            design.sealed_held_by = _sealed_holder(
                [x for x in locked if x[0] not in withdrawn], design
            )
    await run_in_threadpool(_weigh, designs)


def _weigh(designs: list[Design]) -> None:
    """The slow part of filling a plan, kept for ``filled``: a family of wide plans takes seconds
    the first time, so it is done here, off the event loop."""
    for d in designs:
        if d.decisions is not None:
            try:
                weigh(d.question, _with_looks(d), d.decisions, d.deviations)
            except DesignError:
                continue  # ``filled`` says it to whoever asks


def _with_looks(design: Design) -> DataFacts:
    """The data facts a plan is filled with: a look at the outcome elsewhere is one of them."""
    if not design.outcome_read:
        return design.data
    look = LookFact(columns=[], part="all")
    return design.data.model_copy(update={"looks": [*design.data.looks, look]})


async def _with_asked(db: AsyncSession, workspace_id: UUID, design: Design) -> None:
    """A design made before its input carried what the question asked (``asked``), or with a
    family of its own (none, or one that kept its claim): both are made again from the question
    snapshot it pinned. When the snapshot cannot be read, the plan says it was not read against
    the question."""
    h, family = design.question.hypothesis, design.question.family
    if not h or not design.handoff or not h.get("id"):
        return
    if "asked" in h and family is not None and all(m.claim is None for m in family.members):
        return
    from logos_design.inputs import QuestionAsked
    from logos_question import design_input
    from logos_question.handoff import read_snapshot

    from management.core.errors import APIError
    from management.workspace.design import intake

    workspace = await db.get(Workspace, workspace_id)
    try:
        _, snapshots = await intake.received(db, workspace, design.handoff["link_id"])
    except (APIError, KeyError):
        return
    for snapshot in snapshots:
        if snapshot.document_sha256 != design.handoff.get("document_sha256"):
            continue
        document = read_snapshot(snapshot)
        original = design_input.targets(document).get(h["id"])
        family = intake.family_of(document, snapshot.document_sha256)
        design.question = design.question.model_copy(update={"family": family})
        if original is not None and "asked" not in h:
            made = design_input.asked_of(document, original)
            # as a design made from the input holds it
            asked = QuestionAsked.model_validate(made).model_dump(mode="json")
            design.question = design.question.model_copy(
                update={"hypothesis": {**h, "asked": asked}}
            )
        return


async def designs_of(db: AsyncSession, workspace_id: UUID) -> list[Design]:
    rows = await _rows(db, workspace_id)
    ids = list(dict.fromkeys(r.object_id for r in rows if r.object_kind == KIND and r.version == 1))
    found = [_fold(rows, i) for i in ids]
    choices: dict[str, dict[str, Any]] = {}
    for r in rows:
        if r.kind == FAMILY and r.object_id:
            choices[r.object_id] = _choice(r)
    designs = [d for d in found if d is not None]
    for d in designs:
        await _with_asked(db, workspace_id, d)
        if d.family_key is not None:
            _choose(d, choices.get(d.family_key))
    await with_exposure(db, workspace_id, designs)
    return designs


def replaced(designs: list[Design]) -> dict[str, str]:
    """The open drafts a later package of the same question took the place of, each with the newer
    design. Two drafts of one package stay side by side: they may be meant as alternatives."""
    found = {}
    for i, old in enumerate(designs):
        if old.status not in EDITABLE or old.committed is not None or old.handoff is None:
            continue
        for new in reversed(designs[i + 1 :]):
            if (
                new.handoff is not None
                and new.question.object_id != old.question.object_id
                and new.question.text == old.question.text
            ):
                found[old.object_id] = new.object_id
                break
    return found


def live(designs: list[Design]) -> list[Design]:
    gone = replaced(designs)
    return [d for d in designs if d.object_id not in gone and not d.closed]


async def family_choice(db: AsyncSession, workspace_id: UUID, key: str) -> dict[str, Any] | None:
    """The latest way the researcher set for reading the family ``key`` together; None when the
    standard's default holds."""
    row = await db.scalar(
        select(StudyRecord)
        .where(
            StudyRecord.workspace_id == workspace_id,
            StudyRecord.kind == FAMILY,
            StudyRecord.object_id == key,
        )
        .order_by(StudyRecord.seq.desc())
        .limit(1)
    )
    return None if row is None else _choice(row)


def _choice(row: StudyRecord) -> dict[str, Any]:
    return {**row.payload, "seq": row.seq, "by": str(row.actor_user_id)}


def _choose(design: Design, choice: dict[str, Any] | None) -> None:
    """How the family is read together is a decision of each of its plans."""
    design.family_choice = choice
    if choice:
        design.opened_again.pop("family", None)
    for v in design.versions if choice else ():
        if v["status"] == "committed" and v["seq"] > choice["seq"]:
            v["self_approved"] |= v["by"] == choice["by"]


def family_of(designs: list[Design], key: str) -> list[Design]:
    """The designs of one family, in the order of the hypotheses of their input document."""
    members = [d for d in designs if d.family_key == key]
    if not members:
        return []
    order = [m.id for m in members[0].question.family.members]  # type: ignore[union-attr]

    def place(d: Design) -> int:
        hid = (d.question.hypothesis or {}).get("id")
        return order.index(hid) if hid in order else len(order)

    return sorted(members, key=place)


async def assignments_of(db: AsyncSession, workspace_id: UUID) -> list[dict[str, Any]]:
    rows = await db.scalars(
        select(StudyRecord)
        .where(StudyRecord.workspace_id == workspace_id, StudyRecord.kind == ASSIGNED)
        .order_by(StudyRecord.seq)
        .execution_options(include_all_runs=True)  # a question's, not a Run's
    )
    latest: dict[str, dict[str, Any]] = {}
    for row in rows:
        latest[row.payload["question_key"]] = {**row.payload, "seq": row.seq}
    return list(latest.values())


async def reviews_of(db: AsyncSession, workspace_id: UUID) -> list[dict[str, Any]]:
    """Every design ever submitted, whatever its Run: where its latest version stands, who
    submitted it and who took the last step. ``open``: its Run still takes a decision."""
    rows = (
        await db.execute(
            select(
                StudyRecord.object_id,
                StudyRecord.object_kind,
                StudyRecord.kind,
                StudyRecord.version,
                StudyRecord.status,
                StudyRecord.run_id,
                StudyRecord.actor_user_id,
                StudyRecord.created_at,
                StudyRecord.payload["data", "title"].as_string().label("title"),
                StudyRecord.payload["data", "created_by"].as_string().label("created_by"),
                StudyRecord.payload["data", "number"].as_integer().label("number"),
            )
            .where(
                StudyRecord.workspace_id == workspace_id,
                or_(
                    and_(StudyRecord.object_kind == KIND, StudyRecord.kind.like("object.%")),
                    StudyRecord.kind.in_(("run.started", "run.finished")),
                ),
            )
            .order_by(StudyRecord.seq)
            .execution_options(include_all_runs=True)
        )
    ).all()
    numbers: dict[str, int] = {}
    running: set[str] = set()
    found: dict[str, dict[str, Any]] = {}
    for row in rows:
        if row.kind == "run.started":
            numbers[row.object_id] = row.number
            running.add(row.object_id)
        elif row.kind == "run.finished":
            running.discard(row.object_id)
        elif row.object_id not in found:
            found[row.object_id] = {
                "id": row.object_id, "title": row.title, "created_by": row.created_by,
                "run_id": row.run_id, "version": row.version, "status": row.status,
                "submitted_by": None, "submitted_at": None, "decided_by": None, "decided_at": None,
            }  # fmt: skip
        # a step on an older version (superseded by its lock) is not where the design stands;
        # a stale mark has no status
        elif row.status and row.version >= found[row.object_id]["version"]:
            item, by = found[row.object_id], row.actor_user_id and str(row.actor_user_id)
            item.update(version=row.version, status=row.status)
            if row.status == "proposed":
                item.update(submitted_by=by, submitted_at=row.created_at.isoformat(),
                            decided_by=None, decided_at=None)  # fmt: skip
            else:
                item.update(decided_by=by, decided_at=row.created_at.isoformat())
    return [
        {**item, "run_number": numbers.get(item["run_id"]),
         "open": item["run_id"] in running if item["run_id"] else not running}
        for item in found.values() if item["submitted_by"]
    ]  # fmt: skip


def locked_family(protocol: dict[str, Any]) -> str | None:
    """The family key of a locked Protocol, as stored."""
    family = (protocol.get("question") or {}).get("family") or protocol.get("family") or {}
    return family.get("key")


async def _locked(db: AsyncSession, project_id: UUID) -> list[tuple[str, dict[str, Any]]]:
    """The id and the plan of every design of the project that was locked, the first lock first."""
    rows = await db.scalars(
        select(StudyRecord)
        .where(
            StudyRecord.study_id == project_id,
            StudyRecord.object_kind == KIND,
            StudyRecord.kind == "object.committed",
        )
        .order_by(StudyRecord.seq)
        .execution_options(include_all_runs=True)
    )
    return [(r.object_id, (r.payload.get("data") or {}).get("protocol") or {}) for r in rows]


async def _withdrawn(db: AsyncSession, project_id: UUID) -> set[str]:
    """The designs whose last lock was withdrawn before it was handed on: they hold no rows."""
    rows = await db.execute(
        select(StudyRecord.object_id, StudyRecord.version, StudyRecord.status)
        .where(
            StudyRecord.study_id == project_id,
            StudyRecord.object_kind == KIND,
            StudyRecord.status.in_(("committed", "superseded")),
        )
        .order_by(StudyRecord.seq)
    )
    locked: dict[str, int | None] = {}
    for object_id, version, status in rows.all():
        if status == "committed":
            locked[object_id] = version
        elif locked.get(object_id) == version:
            locked[object_id] = None
    return {object_id for object_id, version in locked.items() if version is None}


async def tells_outcome(
    db: AsyncSession,
    project_id: UUID,
    workspace_id: str,
    names: list[str],
    declared: list[str],
    recipe: list[dict[str, Any]],
) -> set[str]:
    """Of the columns ``names`` of a data Workspace, those that say the outcome: the ``declared``
    ones, each locked plan's own, the columns forbidden or measured after it, and those derived.
    Code sees every column but the declared outcomes and does not say what it read: what it made
    is one of them as soon as it could read one."""
    from management.workspace.design.facts import _inherited

    found: set[str] = set(declared)
    for _, plan in await _locked(db, project_id):
        data = plan.get("data") or {}
        if data.get("workspace_id") == workspace_id:
            found |= {data.get("outcome"), (plan.get("decisions") or {}).get("outcome")} | {
                c["name"]
                for c in data.get("columns") or []
                if c.get("forbidden") or c.get("measured_after_outcome")
            }
    for step in recipe:
        found = _inherited(names, found - {None})
        if step["kind"] == "flag_value" and found & set(step["columns"]):
            found.add(step["params"]["flag"])
        elif step["kind"] == CODE and found - set(declared):
            found |= set(step["columns"])
    return _inherited(names, found - {None})


def _sealed_holder(locked: list[tuple[str, dict[str, Any]]], design: Design) -> str | None:
    """The id of another design whose locked version holds the same sealed rows for its
    confirmation, if one does. A design of the same family is not another holder:
    the hypotheses of one input are confirmed together on the sealed rows, opened once, with
    the family's correction for their number (Holm 1979), so they share the seal."""
    hashes = {design.data.clean_sha256, design.data.source_clean_sha256} - {None}
    seal_id = design.data.sealed.id if design.data.sealed is not None else None
    for object_id, protocol in dict(locked).items():  # the last lock of each design
        if object_id == design.object_id:
            continue
        asked = protocol.get("question") or {}
        # one snapshot, one family, though a plan locked long ago may not name it
        together = f"{asked.get('object_id')}:{asked.get('version')}" in design.asked_as
        if design.family_key is not None and (
            together or design.family_key == locked_family(protocol)
        ):
            continue
        data = protocol.get("data") or {}
        validation = protocol.get("validation") or {}
        locked_hashes = {data.get("clean_sha256"), data.get("source_clean_sha256")} - {None}
        locked_seal_id = (data.get("sealed") or {}).get("id")
        if (
            protocol.get("level") == "confirmation"
            and validation.get("sealed")
            and (hashes & locked_hashes or (seal_id is not None and seal_id == locked_seal_id))
        ):
            return object_id
    return None


async def handed_on(db: AsyncSession, project_id: UUID, design_id: str) -> bool:
    """Whether a locked version of the design was handed on to Execution (``hand_on``): from
    then on its lock stays, as Execution may have opened the sealed rows with it."""
    from management.workspace.design.hand_on import HANDED

    rows = await db.scalars(
        select(StudyRecord).where(
            StudyRecord.study_id == project_id,
            StudyRecord.object_kind == HANDED,
            StudyRecord.kind == "object.committed",
        )
    )
    return any(
        str(m.get("design_id")) == design_id
        for row in rows
        for m in ((row.payload or {}).get("data") or {}).get("members") or []
    )


def platform_run(made: Filled) -> str:
    """The platform's own run function, built from the plan."""
    return platform_source(made.protocol)


def run_source(design: Design, made: Filled) -> str:
    """The run function of the draft: the agent's, or the platform's from the Protocol."""
    return design.run_source or platform_source(made.protocol)


def locked_source(design: Design, protocol: Protocol) -> str | None:
    """The run function a locked plan was locked with, whatever a newer version runs: the design's
    own, the platform's, or an earlier one recorded for it; None when it is none of them."""
    from logos_design.runfn import source as platform_source

    wanted = protocol.run_function_sha256
    for candidate in (design.run_source, platform_source(protocol), *design.run_sources):
        if candidate is not None and (wanted is None or dry_check.sha256(candidate) == wanted):
            return candidate
    return None


async def may_edit(db, workspace, design: Design, role: str | None, user_id: Any) -> bool:
    """The creator of the design, the member its question is assigned to, or the Project
    Manager."""
    if role == ProjectRole.MANAGER or design.created_by == str(user_id):
        return True
    return any(
        x["question_key"] in design.asked_as and x["assignee_user_id"] == str(user_id)
        for x in await assignments_of(db, workspace.id)
    )


def dry_runs_for(design: Design, plan_hash: str) -> list[dict[str, Any]]:
    return [d for d in design.dry_runs if d["plan_hash"] == plan_hash]


#: the words of a choice that say who entered it, when the assistant proposed it
_PROPOSED = {
    "sesoi": {"why": "Set by the assistant with its source, given or approved by the researcher."}
}
#: the same, when the assistant chose it and nobody was asked
_ALONE = {
    "sesoi": {"why": "Chosen by the assistant with its source."},
    "level": {"why": "Chosen by the assistant; the researcher was not asked."},
}
#: the amount came with the question, where the researcher gave it or read it
_GIVEN = {"set_by": "researcher", "why": "The amount the researcher gave with the question."}
_READ = {
    "set_by": "agent_accepted",
    "why": "The size in the question the researcher handed on.",
}


def _alone(design: Design, field: str) -> dict[str, Any]:
    if field in ("sesoi", *SESOI_WITH) and design.keeps_size:
        return _GIVEN if design.size_given else _READ
    return _ALONE.get(field, {})


def size_from(design: Design) -> str | None:
    """Where the size that matters came from, when it is the question's own."""
    if not design.keeps_size:
        return None
    return "your own amount" if design.size_given else "from the question you handed on"


def lock_stops(design: Design, protocol: Protocol) -> list[Problem]:
    """What the project refuses to lock ``protocol`` for as things stand now: read into the
    problems of the draft (``filled``), and again of the submitted version when it is approved."""
    out = []
    freed = design.data.leaking() - protocol.data.leaking()  # said since the plan was submitted
    chosen = [*protocol.features, *protocol.decisions.exposed, *protocol.adjust_for,
              *(c for own in estimators(protocol.decisions) for c in own.columns)]  # fmt: skip
    if late := [c for c in dict.fromkeys(chosen) if c in freed]:
        out.append(Problem(
            code="COLUMN_LATE", field="data",
            message=f"The project says now that {', '.join(late)} came after the outcome: return "
            "the plan and take it out, or correct what was said of it.",
        ))  # fmt: skip
    sealed = protocol.data.sealed
    confirms = protocol.level == "confirmation"
    if confirms and sealed is not None and not sealed.spent and design.data.sealed is not None:
        if design.data.sealed.spent:
            out.append(Problem(
                code="SEALED_OPENED", field="sealed",
                message="The sealed rows were opened. Revise the design.",
            ))  # fmt: skip
    if design.review_first and not (protocol.critique and protocol.critique.independent):
        out.append(Problem(
            code="REVIEW_REQUIRED", field="critique",
            message="This project locks a plan only after an independent review: run the critique "
            "on a reviewer model other than the assistant's, or have a Project Manager turn this "
            "off in the project's settings (review before lock).",
        ))  # fmt: skip
    if confirms and protocol.validation.sealed and design.sealed_held_by is not None:
        out.append(Problem(
            code="SEALED_HELD", field="sealed",
            message="Another locked design already holds these sealed rows for its confirmation: "
            "return this one, or lock it as an exploration",
        ))  # fmt: skip
    return out


def as_it_locks(design: Design, sent: Protocol) -> Protocol:
    """The submitted plan as it is locked. One that was to confirm on every row, and whose outcome
    a run read there since, locks as an exploration, which says why."""
    if not (design.outcome_read and sent.level == "confirmation"):
        return sent
    now = filled(design).protocol
    return now.model_copy(update={
        "dry_run": sent.dry_run, "critique": sent.critique,
        "limits": list(dict.fromkeys([*sent.limits, *now.limits])),
    })  # fmt: skip


def filled(design: Design) -> Filled | None:
    """The Protocol the draft gives now, with its problems; none before any decision. The dry run
    and the critique valid for it are attached, and what they still stop is a problem: a design
    is submitted only after its dry run passed and its critique is answered."""
    if design.decisions is None:
        return None
    from management.workspace.design.aggregates import key_of

    data = _with_looks(design)

    def filled_with(agg: Aggregates | None, dry: DryRun | None = None) -> Filled:
        return fill(
            design.question,
            data,
            design.decisions,  # type: ignore[arg-type]
            deviations=design.deviations,
            sealed_held_by_other=design.sealed_held_by is not None,
            statement=design.statement,
            aggregates=agg,
            dry=dry,
            family_combine=(design.family_choice or {}).get("combine"),
            family_reason=(design.family_choice or {}).get("reason"),
            alpha=design.alpha,
            level_asked=design.level_asked,
            level_by=design.level_by,
        )

    made, counts = filled_with(None), None
    stored = design.aggregates.get(key_of(made.protocol) or "")
    if stored:
        counts = Aggregates(**{k: v for k, v in stored.items() if k in Aggregates.__annotations__})
        made = filled_with(counts)
    text = run_source(design, made)
    run_sha = dry_check.sha256(text)
    # a dry run is valid for the plan without it: what it found is then read into the plan
    plan_hash = dry_check.plan_hash(made.protocol, run_sha)
    needed = dry_check.needs_dry_run(made.protocol)
    if needed and (mine := dry_runs_for(design, plan_hash)):
        latest = {k: v for k, v in mine[-1].items() if k not in ("seq", "at")}
        made = filled_with(counts, DryRun.model_validate(latest))
    protocol = made.protocol.model_copy(update={"run_function_sha256": run_sha})
    if design.accepted or design.alone:

        def whose(c):
            if c.field in design.alone and c.set_by in ("researcher", "platform"):
                return c.model_copy(update={"set_by": "agent", **_alone(design, c.field)})
            if c.field in design.accepted and c.set_by == "researcher":
                return c.model_copy(
                    update={"set_by": "agent_accepted", **_PROPOSED.get(c.field, {})}
                )
            return c

        protocol = protocol.model_copy(update={"choices": [whose(c) for c in protocol.choices]})
    problems = list(made.problems)
    if design.run_source is not None:
        from logos_design.own import names

        problems += dry_check.static(text, declared_methods=bool(names(protocol)))
    if needed:
        dry = protocol.dry_run
        if dry is None:
            problems.append(
                Problem(
                    code="DRY_RUN_REQUIRED",
                    field="dry_run",
                    message="Run the dry run on this version of the design.",
                )
            )
        else:
            for finding in dry.problems:
                problems.append(
                    Problem(
                        code=finding.code,
                        field=finding.field,
                        message=finding.message,
                        blocking=finding.blocking,
                    )
                )
            if dry.status != "passed" and not any(f.blocking for f in dry.problems):
                problems.append(
                    Problem(
                        code="DRY_RUN_FAILED", field="dry_run", message="The dry run did not pass."
                    )
                )
    critic = design.critic
    critic_items, answers = reviewed_items(design)
    now = reviewed.reading(protocol)
    stands = critic is not None and review_stands(design, protocol, now)
    found = review.critique(
        protocol,
        plan_hash,
        critic_items=critic_items,
        answers=answers,
        independent=bool(critic and critic.get("independent"))
        or read_independently(design, protocol, now),
        model=None if critic is None else critic.get("model"),
        ran=critic is not None,
        plan_check=not ablation.is_off(ablation.NO_PLAN_CHECK),
    )
    if critic is not None and not stands:
        parts = [x["part"] for x in main_change(design, now)]
        found = found.model_copy(
            update={"note": "What makes the main number changed after the review."}
        )
        problems.append(
            Problem(
                code="REVIEW_STALE",
                field="critique",
                message="What makes the main number changed after the review"
                + (f" ({', '.join(parts)})" if parts else "")
                + ": ask the reviewer to read the change (design_critique, or Critique on the "
                "screen) before the lock.",
            )
        )
    problems += review.critique_problems(found, required=critic is None)
    if not (design.statement or "").strip():
        problems.append(Problem(
            code="SUBMISSION_NOT_READY", field="statement", blocking=False,
            message="The plan does not say in one plain statement what it will conclude, from "
            "which number.",
        ))  # fmt: skip
    limits = protocol.limits + review.accepted_limits(found)
    if stands and (later := changed_after(design, now)):
        limits.append(reviewed.told(later))
    if design.size_doubt and protocol.decisions.sesoi is not None:
        told = (
            f"The smallest size that matters ({protocol.decisions.sesoi:g}) was set before Data "
            f"corrected the outcome. {design.size_doubt}"
        )
        limits.append(told)
        problems.append(
            Problem(code="SIZE_BEFORE_CORRECTION", field="sesoi", message=told, blocking=False)
        )
    limits = list(dict.fromkeys(limits))
    protocol = protocol.model_copy(update={"critique": found, "limits": limits})
    return Filled(protocol=protocol, problems=problems + lock_stops(design, protocol))


def review_stands(design: Design, protocol: Protocol, now: dict[str, Any]) -> bool:
    """Whether what makes the main number is what the review (or its check of a later change) read.
    A review recorded before that was kept holds for the very plan it read."""
    return _read(design.critic, protocol, now) or read_independently(design, protocol, now)


def content_of(report: dict[str, Any]) -> str | None:
    """The plan a review read (``check.content_hash``). An older record held it as ``plan_hash``,
    which now names what a rehearsal ran."""
    return report.get("content_hash") or report.get("plan_hash")


def _read(report: dict[str, Any] | None, protocol: Protocol, now: dict[str, Any]) -> bool:
    if report is None:
        return False
    if report.get("main_sha256") is None:
        return content_of(report) == dry_check.content_hash(protocol)
    return report["main_sha256"] == now["main_sha256"]


def read_independently(design: Design, protocol: Protocol, now: dict[str, Any]) -> bool:
    """Whether an independent reviewer read what makes the main number as it is now."""
    return _read(design.read, protocol, now)


def main_change(design: Design, now: dict[str, Any]) -> list[dict[str, Any]]:
    """What changed in the main part since the last independent reading, by code; empty when that
    reading kept no copy of it."""
    before = (design.read or {}).get("main")
    return reviewed.difference(before, now["main"]) if before else []


def checks_change(design: Design, now: dict[str, Any]) -> list[dict[str, Any]]:
    """The checks beside the main number that are others since the last independent reading; none
    when that reading kept no copy of them."""
    before = (design.read or {}).get("checks_read")
    if before is None:
        return []
    return [{**x, "part": f"check beside the main number: {x['part']}"}
            for x in reviewed.difference(before, now["checks_read"])]  # fmt: skip


def changed_after(design: Design, now: dict[str, Any]) -> list[str]:
    """The parts beside the main one that changed since the last independent reading."""
    before = (design.read or {}).get("beside")
    return reviewed.changed_after(before, now["beside"]) if before else []


async def change(
    writes: AsyncSession, workspace: Workspace, design: Design, kind: str,
    payload: dict[str, Any], actor: Actor,
) -> StudyRecord:  # fmt: skip
    """The one way a plan changes: record one of ``EVENTS`` on it. The first change of a locked
    plan opens the new version it belongs to (``design.opened``). The locked one stays as it is
    and stays the one Execution runs until the new one is locked."""
    from management.workspace import objects

    if design.status == LOCKED and not design.opened:
        locked = design.latest["version"]
        design.opened = (
            f"This plan was locked, so the change opened version {locked + 1}. Version {locked} "
            f"stays the locked plan until version {locked + 1} is approved."
        )
        await objects.create_object(
            writes, workspace, object_kind=KIND, object_id=design.object_id, status="draft",
            data={"after_lock": True}, actor_kind=actor.kind, actor_user_id=actor.user_id,
            actor_label=actor.label, labels=["design_deviation"], summary=design.opened,
        )  # fmt: skip
    return await append_record(
        writes, workspace.id, kind=kind, payload=payload, actor_kind=actor.kind,
        actor_user_id=actor.user_id, actor_label=actor.label, object_id=design.object_id,
        object_kind=KIND,
    )  # fmt: skip


def new_version(design: Design) -> dict[str, str]:
    """What the assistant passes on when its call opened a new version (``change``)."""
    return {"new_version": f"{design.opened} Tell the researcher so."} if design.opened else {}


async def locked_protocol(db: AsyncSession, project_id: UUID, design: Design):
    """The Protocol a design that stands locked (``Design.locked``) was locked with, word for word:
    Execution runs this one, so the screens show this one. None when it does not."""
    from management.workspace import objects

    committed = design.committed
    if committed is None or not design.locked:
        return None
    row = await objects.creation(db, project_id, design.object_id, committed["version"])
    if row is None:
        return None
    return Protocol.model_validate(((row.payload or {}).get("data") or {})["protocol"])
