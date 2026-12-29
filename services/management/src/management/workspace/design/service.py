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
run function)."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal
from uuid import UUID

from logos_design import Decisions, Deviation, fill
from logos_design import check as dry_check
from logos_design import critique as review
from logos_design.fill import Aggregates, Filled, diagnosis_of, readings_of
from logos_design.model import CritiqueItem, DataFacts, DryRun, QuestionFacts
from logos_design.problems import Problem
from logos_design.runfn import source as platform_source
from sqlalchemy import and_, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from management.core import ablation
from management.workspace.assigned import ASSIGNED
from management.workspace.models import StudyRecord, Workspace
from management.workspace.record import append_record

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
DRY_RUN_STARTED = "design.dry_run_started"
AGGREGATES = "design.aggregates"
STEP_REVIEW = "design.step_review"
DRAFTED = "design.answer_drafted"
#: How the hypotheses of one input document are read together, as the researcher set it: an event
#: of the family (``object_kind`` ``design.family``, ``object_id`` the family's key).
FAMILY = "design.family"
#: The critic's check of the items the researcher marked fixed, on one plan hash.
VERIFIED = "design.critique_verified"
FAMILY_KIND = "design.family"
#: The statuses in which the draft can still be changed: a submitted version waits for the
#: Project Manager; a committed one is changed only as a deviation after lock.
EDITABLE = ("draft", "rejected", "committed")
#: a plan the Project Manager approved: what runs is what was read then
LOCKED = "committed"
#: the fields one answer about the smallest difference sets together
SESOI_WITH = {"sesoi_basis": "sesoi", "sesoi_source": "sesoi"}


@dataclass
class Design:
    object_id: str
    workspace_id: str
    title: str
    created_by: str | None
    question: QuestionFacts
    data: DataFacts
    data_workspace_id: str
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
    run_by: str = "platform"
    dry_runs: list[dict[str, Any]] = field(default_factory=list)
    critic: dict[str, Any] | None = None
    critic_runs: int = 0
    answers: dict[str, dict[str, Any]] = field(default_factory=dict)
    started: dict[str, Any] = field(default_factory=dict)
    accepted: list[str] = field(default_factory=list)
    #: The fields the assistant set by itself, with nobody asked.
    alone: list[str] = field(default_factory=list)
    #: The assistant's reason for each field it set, by field.
    whys: dict[str, str] = field(default_factory=dict)
    #: The counts and spreads the power step read, by what they were computed for
    #: (``aggregates.key_of``).
    aggregates: dict[str, dict[str, Any]] = field(default_factory=dict)
    #: The latest review of each step by its agents (``review.review_step``).
    reviews: dict[str, dict[str, Any]] = field(default_factory=dict)
    #: The assistant's latest draft answer to each critique item, by item id.
    drafts: dict[str, dict[str, Any]] = field(default_factory=dict)
    #: How the hypotheses of the design's family are read together (``FAMILY``), when set.
    family_choice: dict[str, Any] | None = None
    #: The critic's latest check of the fixes (``VERIFIED``): the plan hash and a verdict by item.
    verified: dict[str, Any] | None = None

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
    def committed(self) -> dict[str, Any] | None:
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

    accepted = list(body.get("accepted") or [])
    if by_person:  # they answered for it themselves
        accepted = [f for f in accepted if f not in named]
    elif by_agent_alone(row):
        accepted = [f for f in accepted if f not in named]
    elif row.actor_kind == "agent":
        accepted += named
    if body.get("prefilled"):
        design.level_asked = body.get("level_asked")
    if not left("level") or ("level" in accepted and "level" not in design.accepted):
        design.level_by = "researcher" if by_person or "level" in accepted else "platform"
    kept = [f for f in design.accepted if f in Decisions.model_fields and left(f)]
    design.accepted = list(dict.fromkeys([*accepted, *kept]))
    alone = [f for f in design.alone if left(f)] + (named if by_agent_alone(row) else [])
    design.alone = list(dict.fromkeys(f for f in alone if f not in design.accepted))
    design.whys = {f: why for f, why in design.whys.items() if left(f)}
    if row.actor_kind == "agent" and body.get("why"):
        design.whys |= dict.fromkeys(named, str(body["why"]))
    design.decisions = now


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
    )
    statuses: dict[int, str] = {}
    for row in mine:
        if row.kind.startswith("object.") and row.version is not None and row.status:
            if row.status == "proposed" and row.version not in statuses:
                design.critic_runs = 0  # the critique runs once per version to submit
            if row.version not in statuses:
                design.versions.append(
                    {
                        "version": row.version,
                        "status": row.status,
                        "seq": row.seq,
                        "created_at": row.created_at.isoformat(),
                        "by": None if row.actor_user_id is None else str(row.actor_user_id),
                        "hash": (row.payload.get("data") or {}).get("lock_hash"),
                        "self_approved": bool((row.payload.get("data") or {}).get("self_approved")),
                        "labels": list(row.labels or []),
                    }
                )
            statuses[row.version] = row.status
            for v in design.versions:
                if v["version"] == row.version:
                    v["status"] = row.status
                    if row.payload.get("reason"):
                        v["reason"] = row.payload["reason"]
        elif row.kind in EVENTS:
            design.last_seq = row.seq
            body = row.payload
            if row.kind == "design.decided":
                _decided(design, row)
            elif row.kind == "design.deviation":
                design.deviations = [Deviation.model_validate(d) for d in body["deviations"]]
            elif row.kind == "design.statement":
                design.statement = body["statement"]
            elif row.kind == "design.refreshed":
                design.data = DataFacts.model_validate(body["data"])
            elif row.kind == "design.run_function":
                design.run_source = body["source"]
                design.run_by = body.get("by", "agent")
                if body.get("by") == "platform":
                    design.run_source = None
            elif row.kind == "design.critique_answered":
                design.answers[body["item_id"]] = {
                    "resolution": body["resolution"],
                    "reason": body.get("reason"),
                    "text_sha256": body.get("text_sha256"),
                }
        elif row.kind == DRY_RUN_STARTED:
            design.started[row.payload["job_id"]] = row.created_at
        elif row.kind == DRY_RUN:
            design.dry_runs.append({**row.payload["dry_run"], "seq": row.seq, "at": row.created_at})
            design.started.pop(row.payload.get("job_id"), None)
        elif row.kind == CRITIQUE:
            if (design.critic or {}).get("plan_hash") != row.payload.get("plan_hash"):
                design.critic_runs = 0
            design.critic = {**row.payload, "seq": row.seq}
            design.critic_runs += bool(row.payload.get("independent"))  # a review that ran
        elif row.kind == AGGREGATES:
            design.aggregates[row.payload["key"]] = row.payload["aggregates"]
        elif row.kind == DRAFTED:
            design.drafts[row.payload["item_id"]] = {
                "resolution": row.payload["resolution"],
                "text": row.payload["text"],
                "seq": row.seq,
            }
        elif row.kind == VERIFIED:
            design.verified = {**row.payload, "seq": row.seq}
        elif row.kind == STEP_REVIEW:
            review = {k: v for k, v in row.payload.items() if k != "summary"}
            design.reviews[row.payload["step"]] = {**review, "seq": row.seq}
    return design


async def design_of(
    db: AsyncSession, workspace_id: UUID, object_id: str, *, for_update: bool = False
) -> Design | None:
    if for_update:
        # The Study Record serializes writes on this row. Lock it before checking the revision.
        await db.get(Workspace, workspace_id, with_for_update=True)
    design = _fold(await _rows(db, workspace_id, object_id), object_id)
    if design is not None and design.family_key is not None:
        design.family_choice = await family_choice(db, workspace_id, design.family_key)
    if design is not None:
        await _with_asked(db, workspace_id, design)
    return design


async def _with_asked(db: AsyncSession, workspace_id: UUID, design: Design) -> None:
    """A design made before its input carried what the question asked (``asked``): the copy is
    made again from the question snapshot it pinned, so the plan is still read against it. When
    the snapshot cannot be read, the plan says it was not read against the question."""
    h = design.question.hypothesis
    if not h or "asked" in h or not design.handoff or not h.get("id"):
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
        original = next((x for x in document.get("hypotheses", []) if x["id"] == h["id"]), None)
        if original is not None:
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
            choices[r.object_id] = {**r.payload, "seq": r.seq}
    designs = [d for d in found if d is not None]
    for d in designs:
        if d.family_key is not None:
            d.family_choice = choices.get(d.family_key)
        await _with_asked(db, workspace_id, d)
    return designs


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
    return None if row is None else {**row.payload, "seq": row.seq}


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


async def sealed_held_by_other(db: AsyncSession, project_id: UUID, design: Design) -> str | None:
    """The id of another design whose locked version holds the same sealed rows for its
    confirmation, if one does. A design of the same family is not another holder:
    the hypotheses of one input are confirmed together on the sealed rows, opened once, with
    the family's correction for their number (Holm 1979), so they share the seal."""
    rows = await db.scalars(
        select(StudyRecord).where(
            StudyRecord.study_id == project_id,
            StudyRecord.object_kind == KIND,
            StudyRecord.kind == "object.committed",
        )
    )
    hashes = {design.data.clean_sha256, design.data.source_clean_sha256} - {None}
    seal_id = design.data.sealed.id if design.data.sealed is not None else None
    for row in rows:
        if row.object_id == design.object_id:
            continue
        protocol = (row.payload.get("data") or {}).get("protocol") or {}
        if design.family_key is not None and design.family_key == locked_family(protocol):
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
            return row.object_id
    return None


def platform_run(made: Filled) -> str:
    """The platform's own run function, built from the plan."""
    return platform_source(made.protocol)


def run_source(design: Design, made: Filled) -> str:
    """The run function of the draft: the agent's, or the platform's from the Protocol."""
    return design.run_source or platform_source(made.protocol)


def dry_runs_for(design: Design, plan_hash: str) -> list[dict[str, Any]]:
    return [d for d in design.dry_runs if d["plan_hash"] == plan_hash]


#: the words of a choice that say who entered it, when the assistant proposed it
_PROPOSED = {
    "sesoi": {"why": "Proposed by the assistant with its source, approved by the researcher."}
}
#: the same, when the assistant chose it and nobody was asked
_ALONE = {
    "sesoi": {"why": "Chosen by the assistant with its source; the researcher was not asked."},
    "level": {"why": "Chosen by the assistant; the researcher was not asked."},
}
#: the amount came with the question, where the researcher gave it
_GIVEN = {"why": "The amount the researcher gave with the question."}


def _alone(design: Design, field: str) -> dict[str, Any]:
    told = (design.question.hypothesis or {}).get("sesoi_suggestion") or {}
    mine = getattr(design.decisions, "sesoi", None)
    if field == "sesoi" and mine is not None and mine == told.get("value"):
        return _GIVEN
    return _ALONE.get(field, {})


def filled(design: Design, *, held_by: str | None = None) -> Filled | None:
    """The Protocol the draft gives now, with its problems; none before any decision. The dry run
    and the critique valid for it are attached, and what they still stop is a problem: a design
    is submitted only after its dry run passed and its critique is answered."""
    if design.decisions is None:
        return None
    from management.workspace.design.aggregates import key_of

    def filled_with(agg: Aggregates | None) -> Filled:
        return fill(
            design.question,
            design.data,
            design.decisions,  # type: ignore[arg-type]
            deviations=design.deviations,
            sealed_held_by_other=held_by is not None,
            statement=design.statement,
            aggregates=agg,
            family_combine=(design.family_choice or {}).get("combine"),
            family_reason=(design.family_choice or {}).get("reason"),
            alpha=design.alpha,
            level_asked=design.level_asked,
            level_by=design.level_by,
        )

    made = filled_with(None)
    stored = design.aggregates.get(key_of(made.protocol) or "")
    if stored:
        made = filled_with(
            Aggregates(**{k: v for k, v in stored.items() if k in Aggregates.__annotations__})
        )
    protocol = made.protocol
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
        made = Filled(protocol=protocol, problems=made.problems)
    text = run_source(design, made)
    run_sha = dry_check.sha256(text)
    plan_hash = dry_check.plan_hash(protocol, run_sha)
    protocol = protocol.model_copy(update={"run_function_sha256": run_sha})
    problems = list(made.problems)
    if design.run_source is not None:
        from logos_design.own import names

        problems += dry_check.static(text, declared_methods=bool(names(protocol)))
    if dry_check.needs_dry_run(protocol):
        mine = dry_runs_for(design, plan_hash)
        if mine:
            latest = {k: v for k, v in mine[-1].items() if k not in ("seq", "at")}
            protocol = protocol.model_copy(update={"dry_run": DryRun.model_validate(latest)})
        dry = protocol.dry_run
        if dry is not None and (dry.twin_folds or dry.rehearsal) and protocol.diagnosis is not None:
            found = diagnosis_of(protocol, dry.twin_folds, rehearsal=dry.rehearsal)
            if found is not None and found.method != "pending":
                from logos_design import parts

                protocol = protocol.model_copy(
                    update={
                        "diagnosis": found,
                        "margins": parts.margins(
                            protocol.question,
                            protocol.decisions,
                            protocol.decisions.primary_metric,
                            found,
                        ),
                    }
                )
                protocol = protocol.model_copy(update={"readings": readings_of(protocol)})
                if found.adequate is False:
                    problems.append(
                        Problem(
                            code="POWER_TOO_LOW",
                            field="diagnosis",
                            message=f"Power at the smallest difference is "
                            f"{found.power_at_sesoi:.0%}: a 'no difference' result would mean "
                            "little. Keep it and state the low power as a limit, compare fewer "
                            "arms, or move to exploration.",
                            blocking=False,
                        )
                    )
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
    content = dry_check.content_hash(protocol)
    critic = design.critic
    critic_items = (
        [CritiqueItem.model_validate(i) for i in critic["items"]] if critic is not None else None
    )
    found = review.critique(
        protocol,
        plan_hash,
        critic_items=critic_items,
        answers=standing_answers(design),
        independent=bool(critic and critic.get("independent")),
        model=None if critic is None else critic.get("model"),
        ran=critic is not None,
        plan_check=not ablation.is_off(ablation.NO_PLAN_CHECK),
    )
    if critic is not None and critic.get("plan_hash") != content:
        found = found.model_copy(
            update={"note": "The critique ran on an earlier version of the plan."}
        )
        problems.append(
            Problem(
                code="REVIEW_STALE",
                field="critique",
                message="Run the critique again on the current design before submitting.",
            )
        )
    problems += review.critique_problems(found, required=critic is None)
    problems += fix_problems(design, found, content)
    limits = list(dict.fromkeys(protocol.limits + review.accepted_limits(found)))
    protocol = protocol.model_copy(update={"critique": found, "limits": limits})
    return Filled(protocol=protocol, problems=problems)


def critique_attempts(design: Design, plan_hash: str) -> int:
    """The critique budget applies to the currently reviewed version of the plan."""
    return design.critic_runs if (design.critic or {}).get("plan_hash") == plan_hash else 0


def finding_basis(design: Design, item_id: str) -> str | None:
    """The plan on which the critic originally raised this finding."""
    report = design.critic or {}
    return (report.get("carried_from") or {}).get(item_id, report.get("plan_hash"))


def retained_blockers(design: Design, plan_hash: str) -> list[dict[str, Any]]:
    """A fresh review cannot silently drop earlier Level 1 findings."""
    previous = (design.critic or {}).get("items", [])
    verified = design.verified or {}
    checks = (
        verified.get("checks", {})
        if verified.get("independent") and verified.get("plan_hash") == plan_hash
        else {}
    )
    return [
        item
        for item in previous
        if item["blocking"]
        and not (
            design.answers.get(item["id"], {}).get("resolution") == "fixed"
            and checks.get(item["id"], {}).get("resolved")
        )
    ]


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z_]+", text.lower()) if len(w) > 3}


def same_point(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """Whether two notes of level one name the same rule for the same reason: a review words a
    point it repeats in another way each time, so the rule and most of the words decide."""
    if not (a["blocking"] and b["blocking"]):
        return False
    rules = [set(re.findall(r"\bL\d+(?:\.\d+)?\b", i["ref"])) for i in (a, b)]
    same_rule = rules[0] == rules[1] if any(rules) else a["ref"].lower() == b["ref"].lower()
    one, other = _words(a["text"]), _words(b["text"])
    return same_rule and len(one & other) >= 0.4 * min(len(one), len(other))


def fresh_notes(found: list[dict[str, Any]], kept: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The notes of a new review without those that repeat an earlier note kept with it: one point
    is answered once, under the id its answer has."""
    return [i for i in found if not any(same_point(i, k) for k in kept)]


async def refreshed(
    writes: AsyncSession, workspace: Workspace, design: Design, data: DataFacts, user_id, by: str,
    changed: str = "",
) -> None:  # fmt: skip
    """Record that a design goes on with another version of its data (``changed``: what that did
    to its outcome)."""
    await append_record(
        writes,
        workspace.id,
        kind="design.refreshed",
        payload={
            "summary": " ".join(
                filter(
                    None,
                    (
                        "Data published a corrected table: the plan reads it now.",
                        changed,
                        "Its choices stay; its trial runs are to be made again.",
                    ),
                )
            ),  # fmt: skip
            "data": data.model_dump(mode="json"),
            "from_clean_version": design.data.clean_version_id,
        },
        actor_kind=by,
        actor_user_id=user_id,
        object_id=design.object_id,
        object_kind=KIND,
    )


def accepted(design: Design, item_id: str) -> bool:
    """Whether the reviewer read an answer given with evidence and agreed that it holds."""
    return bool((design.verified or {}).get("checks", {}).get(item_id, {}).get("resolved"))


def standing_answers(design: Design) -> dict[str, dict[str, Any]]:
    """The answers as the plan carries them: one given with evidence stands once the reviewer
    agreed. Until then the note goes with the plan as a limit, with the answer beside it."""
    return {
        i: {**a, "resolution": "limit"}
        if a["resolution"] == "answered" and not accepted(design, i)
        else a
        for i, a in design.answers.items()
    }


def kept_notes(design: Design, plan_hash: str, gone: Sequence[str] = ()) -> list[dict[str, Any]]:
    """The earlier notes a new review goes on with: level one until its fix is checked, and each
    note kept as a limitation or answered with evidence, so nobody is asked it again. ``gone``: the
    limitations that review says the plan no longer has."""
    limits = [
        item
        for item in (design.critic or {}).get("items", [])
        if not item["blocking"]
        and item["id"] not in gone
        and design.answers.get(item["id"], {}).get("resolution") in ("limit", "answered")
    ]
    return [*retained_blockers(design, plan_hash), *limits]


def told_before(design: Design) -> list[dict[str, Any]]:
    """Every note of the reviews of this design so far with how it was answered: what the next
    review reads, so it starts where the last one ended."""
    report = design.critic or {}
    told = {note["id"]: note for note in report.get("told", [])}
    for item in report.get("items", []):
        answer = design.answers.get(item["id"], {})
        told[item["id"]] = {
            "id": item["id"],
            "ref": item["ref"],
            "text": item["text"],
            "answer": answer.get("resolution") or "none given",
            "reason": answer.get("reason") or "",
        }
    return list(told.values())


def fix_problems(design: Design, found, plan_hash: str) -> list[Problem]:
    """An item of the critic marked fixed counts as fixed only once the critic, reading the plan
    as it is now, says the plan addresses it: a reason alone is not a fix."""
    checked = design.verified or {}
    checks = checked.get("checks", {}) if checked.get("plan_hash") == plan_hash else {}
    out: list[Problem] = []
    for item in found.items:
        if item.source != "critic" or item.resolution != "fixed":
            continue
        verdict = checks.get(item.id)
        if verdict is None:
            out.append(
                Problem(
                    code="SUBMISSION_NOT_READY",
                    field=item.id,
                    message=f"Ask the critic to check your fix ({item.ref}) on this version of "
                    "the plan.",
                )
            )
        elif not verdict.get("resolved"):
            out.append(
                Problem(
                    code="SUBMISSION_NOT_READY",
                    field=item.id,
                    message=f"The critic finds the plan does not yet fix it ({item.ref}): "
                    f"{verdict.get('why', '')}",
                )
            )
    return out


async def locked_protocol(db: AsyncSession, project_id: UUID, design: Design):
    """The Protocol a committed design was locked with, word for word, while nothing of the draft
    changed after the lock: Execution runs this one, so the screens show this one. None when the
    design is not committed, or a change of plan has started since."""
    from logos_design.model import Protocol

    from management.workspace import objects

    committed = design.committed
    if committed is None or design.status != "committed" or design.last_seq > committed["seq"]:
        return None
    row = await objects.creation(db, project_id, design.object_id, committed["version"])
    if row is None:
        return None
    return Protocol.model_validate(((row.payload or {}).get("data") or {})["protocol"])
