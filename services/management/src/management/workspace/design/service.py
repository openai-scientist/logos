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

import math
import re
from dataclasses import dataclass, field
from typing import Any, Literal
from uuid import UUID

from logos_design import Decisions, Deviation, fill, reviewed
from logos_design import check as dry_check
from logos_design import critique as review
from logos_design.fill import Aggregates, Filled, diagnosis_of, readings_of, rehearsed
from logos_design.model import CritiqueItem, DataFacts, DryRun, Protocol, QuestionFacts
from logos_design.problems import Problem
from logos_design.runfn import source as platform_source
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.core import ablation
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
SIZE_ANSWERED = "design.researcher_answered"
DRY_RUN_STARTED = "design.dry_run_started"
#: a rehearsal a restart of the server cut off: no try is spent (``continuity.JOBS``)
DRY_RUN_LOST = "design.dry_run_lost"
AGGREGATES = "design.aggregates"
STEP_REVIEW = "design.step_review"
DRAFTED = "design.answer_drafted"
ASSIGNED = "design.assigned"
#: How the hypotheses of one input document are read together, as the researcher set it: an event
#: of the family (``object_kind`` ``design.family``, ``object_id`` the family's key).
FAMILY = "design.family"
#: The critic's check of the points answered, and of what changed in the main part since the review.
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
    run_by: str = "platform"
    dry_runs: list[dict[str, Any]] = field(default_factory=list)
    critic: dict[str, Any] | None = None
    critic_runs: int = 0
    #: the last independent reading of the plan: the review, or its check of a later change
    read: dict[str, Any] | None = None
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
    #: The other design whose locked version holds the same sealed rows, when it was loaded.
    sealed_held_by: str | None = None
    #: The size the researcher gave with the question themselves: they answered it there, or typed
    #: the question in (``_with_size_said``).
    size_said: float | None = None
    #: Asked for the size here, they did not know it or left it to the assistant: whatever it
    #: then takes is its own choice, the size of the question too.
    size_left: bool = False
    #: The latest review of each step by its agents (``review.review_step``).
    reviews: dict[str, dict[str, Any]] = field(default_factory=dict)
    #: The assistant's latest draft answer to each critique item, by item id.
    drafts: dict[str, dict[str, Any]] = field(default_factory=dict)
    #: How the hypotheses of the design's family are read together (``FAMILY``), when set.
    family_choice: dict[str, Any] | None = None
    #: The critic's latest check (``VERIFIED``): what it read and a verdict by item.
    verified: dict[str, Any] | None = None

    @property
    def size_given(self) -> bool:
        """The plan uses the size the researcher gave with the question."""
        return self.size_said is not None and self.size_said == self.decisions.sesoi  # type: ignore[union-attr]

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
        return mine is not None and not self.size_left and (self.size_given or mine == told)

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

    if not left("sesoi"):
        design.size_doubt = None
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
                if UNIT_DOUBT in (body.get("outcome_change") or ""):
                    design.size_doubt = body["outcome_change"]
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
        elif row.kind == SIZE_ANSWERED and row.payload.get("stop") == "sesoi":
            design.size_left = row.payload.get("reads_as") in ("unknown", "delegated")
        elif row.kind == DRY_RUN_STARTED:
            design.started[row.payload["job_id"]] = row.created_at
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
        elif row.kind == AGGREGATES:
            design.aggregates[row.payload["key"]] = row.payload["aggregates"]
        elif row.kind == DRAFTED:
            design.drafts[row.payload["item_id"]] = {
                "resolution": row.payload["resolution"],
                "text": row.payload["text"],
                "seq": row.seq,
                "at": row.created_at.isoformat(),
            }
        elif row.kind == VERIFIED:
            design.verified = {**row.payload, "seq": row.seq}
            if row.payload.get("main") and design.critic is not None:
                # the reviewer read what changed: its new points join those of the review
                design.critic = {
                    **design.critic,
                    "independent": bool(row.payload.get("independent")),
                    "items": [*design.critic["items"], *row.payload.get("items", [])],
                    "main_sha256": row.payload["main_sha256"],
                }
                if row.payload.get("independent"):
                    design.read = design.verified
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
        await _with_size_said(db, design)
        await with_exposure(db, workspace_id, [design])
    return design


async def with_exposure(db: AsyncSession, workspace_id: UUID, designs: list[Design]) -> None:
    """Read again what else in the project saw or holds the sealed rows of ``designs``, so that
    every reader fills the same plan (``filled``)."""
    from management.workspace.design.facts import with_current_exposure

    sealed = [d for d in designs if d.data.sealed is not None]
    if not sealed:
        return
    project_id = await db.scalar(select(Workspace.project_id).where(Workspace.id == workspace_id))
    locked = await _locked(db, project_id)
    for design in sealed:
        design.data = await with_current_exposure(db, project_id, design.data)
        design.sealed_held_by = _sealed_holder(locked, design)


async def _with_size_said(db: AsyncSession, design: Design) -> None:
    """The size of the plan when the researcher gave it: a typed input is their own; one from the
    Question Workspace is theirs when it is what they answered there (``size_answered``). Where
    the record does not say, the assistant may have set it."""
    size = getattr(design.decisions, "sesoi", None)
    if size is None:
        return
    if design.handoff is None:
        design.size_said = size if design.keeps_size else None
        return
    pinned = await db.scalar(
        select(StudyRecord.workspace_id)
        .where(
            StudyRecord.object_id == design.handoff["question"]["id"],
            StudyRecord.version == design.handoff["question"]["version"],
        )
        .limit(1)
    )
    if pinned is None:
        return
    rows = await db.scalars(
        select(StudyRecord)
        .where(
            StudyRecord.workspace_id == pinned,
            (
                StudyRecord.kind.in_(("approval.requested", "approval.decided"))
                & (StudyRecord.payload["tool"].as_string() == "ask_researcher")
            )
            | (StudyRecord.object_kind == "question.decision"),
        )
        .order_by(StudyRecord.seq)
    )
    if size_answered(list(rows), size):
        design.size_said = size


def _numbers(text: str) -> list[float]:
    """Every number written in ``text``, a comma or a point read as the decimal mark."""
    return [float(n.replace(",", ".")) for n in re.findall(r"\d+(?:[.,]\d+)?", text)]


def size_answered(rows: list[StudyRecord], size: float) -> bool:
    """Whether the researcher's last answer on the size gives ``size``. An option they chose gives
    it when that is the only amount it names. Their own words give it when the decision recorded
    from them (``question_record_answer``) holds it as the size and they wrote that number: which
    of the numbers in a sentence is meant is not for code to guess."""

    def said(text: Any) -> list[bool]:  # as written, or a share in percentage points
        ways = (size, size * 100) if size < 1 else (size,)
        return [any(math.isclose(n, w) for w in ways) for n in _numbers(str(text))]

    chosen: dict[Any, bool] = {}
    given: dict[str, bool] = {}
    asked: dict[Any, dict[str, Any]] = {}
    for r in rows:
        body = r.payload
        call = body.get("call_id")
        if r.kind == "approval.requested":
            if (body.get("arguments") or {}).get("stop") == "sesoi":
                asked[call] = body["arguments"]
        elif r.kind == "approval.decided":
            if call in asked and body.get("response") == "choose":
                hits = said(body.get("answer"))
                chosen[body.get("answer")] = bool(hits) and all(hits)
        elif (made := body.get("data") or {}).get("stop") == "sesoi":
            held = made.get("size")
            theirs = made.get("known", True) and (
                chosen[made["choice"]] if made["choice"] in chosen
                else bool(held) and math.isclose(held["value"], size) and any(said(made["choice"]))
            )  # fmt: skip
            given[made["subject"]] = theirs
    return any(given.values())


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
        original = design_input.targets(document).get(h["id"])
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
        await _with_size_said(db, d)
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
    return [d for d in designs if d.object_id not in gone]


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
    )
    latest: dict[str, dict[str, Any]] = {}
    for row in rows:
        latest[row.payload["question_key"]] = {**row.payload, "seq": row.seq}
    return list(latest.values())


def locked_family(protocol: dict[str, Any]) -> str | None:
    """The family key of a locked Protocol, as stored."""
    family = (protocol.get("question") or {}).get("family") or protocol.get("family") or {}
    return family.get("key")


async def _locked(db: AsyncSession, project_id: UUID) -> list[tuple[str, dict[str, Any]]]:
    """The id and the plan of every design of the project that was locked."""
    rows = await db.scalars(
        select(StudyRecord).where(
            StudyRecord.study_id == project_id,
            StudyRecord.object_kind == KIND,
            StudyRecord.kind == "object.committed",
        )
    )
    return [(r.object_id, (r.payload.get("data") or {}).get("protocol") or {}) for r in rows]


def _sealed_holder(locked: list[tuple[str, dict[str, Any]]], design: Design) -> str | None:
    """The id of another design whose locked version holds the same sealed rows for its
    confirmation, if one does. A design of the same family is not another holder:
    the hypotheses of one input are confirmed together on the sealed rows, opened once, with
    the family's correction for their number (Holm 1979), so they share the seal."""
    hashes = {design.data.clean_sha256, design.data.source_clean_sha256} - {None}
    seal_id = design.data.sealed.id if design.data.sealed is not None else None
    for object_id, protocol in locked:
        if object_id == design.object_id:
            continue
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
            return object_id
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


def filled(design: Design) -> Filled | None:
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
            sealed_held_by_other=design.sealed_held_by is not None,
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
            protocol, problems = rehearsed(protocol, problems)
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
    critic = design.critic
    critic_items = (
        [CritiqueItem.model_validate(i) for i in critic["items"]] if critic is not None else None
    )
    now = reviewed.reading(protocol)
    stands = critic is not None and review_stands(design, protocol, now)
    checks = checks_now(design, protocol, now)
    found = review.critique(
        protocol,
        plan_hash,
        critic_items=critic_items,
        answers=standing_answers(design, checks),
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
    problems += review.critique_problems(found, required=critic is None, checks=checks)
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
    return Filled(protocol=protocol, problems=problems)


def review_stands(design: Design, protocol: Protocol, now: dict[str, Any]) -> bool:
    """Whether what makes the main number is what the review (or its check of a later change) read.
    A review recorded before that was kept holds for the very plan it read."""
    return _read(design.critic, protocol, now) or read_independently(design, protocol, now)


def _read(report: dict[str, Any] | None, protocol: Protocol, now: dict[str, Any]) -> bool:
    if report is None:
        return False
    if report.get("main_sha256") is None:
        return report.get("plan_hash") == dry_check.content_hash(protocol)
    return report["main_sha256"] == now["main_sha256"]


def read_independently(design: Design, protocol: Protocol, now: dict[str, Any]) -> bool:
    """Whether an independent reviewer read what makes the main number as it is now."""
    return _read(design.read, protocol, now)


def main_change(design: Design, now: dict[str, Any]) -> list[dict[str, Any]]:
    """What changed in the main part since the last independent reading, by code; empty when that
    reading kept no copy of it."""
    before = (design.read or {}).get("main")
    return reviewed.difference(before, now["main"]) if before else []


def changed_after(design: Design, now: dict[str, Any]) -> list[str]:
    """The parts beside the main one that changed since the last independent reading."""
    before = (design.read or {}).get("beside")
    return reviewed.changed_after(before, now["beside"]) if before else []


def checks_now(design: Design, protocol: Protocol, now: dict[str, Any]) -> dict[str, Any]:
    """The reviewer's verdicts that still hold: those given on the main part as it is."""
    checked = design.verified or {}
    main = checked.get("main_sha256")
    if main is None:
        same = checked.get("plan_hash") == dry_check.content_hash(protocol)
    else:
        same = main == now["main_sha256"]
    return dict(checked.get("checks", {})) if same and checked.get("independent", True) else {}


async def reopened(
    writes: AsyncSession, workspace: Workspace, design: Design, by: str, user_id,
    actor_label: str | None = None,
) -> str:  # fmt: skip
    """Before a change of a locked plan: open the new version the change belongs to. The locked
    one stays as it is and stays the one Execution runs until the new one is locked. What was
    done, for whoever made the change; empty when the plan was not locked."""
    from management.workspace import objects

    if design.status != LOCKED:
        return ""
    locked = design.latest["version"]
    said = (
        f"This plan was locked, so the change opened version {locked + 1}. Version {locked} stays "
        f"the locked plan until version {locked + 1} is approved."
    )
    await objects.create_object(
        writes, workspace, object_kind=KIND, object_id=design.object_id, status="draft",
        data={"after_lock": True}, actor_kind=by, actor_user_id=user_id, actor_label=actor_label,
        labels=["design_deviation"], summary=said,
    )  # fmt: skip
    return said


def new_version(opened: str) -> dict[str, str]:
    """What the assistant passes on when its call opened a new version (``reopened``)."""
    return {"new_version": f"{opened} Tell the researcher so."} if opened else {}


async def refreshed(
    writes: AsyncSession, workspace: Workspace, design: Design, data: DataFacts, user_id, by: str,
    changed: str = "",
) -> None:  # fmt: skip
    """Record that a design goes on with another version of its data (``changed``: what that did
    to its outcome)."""
    await reopened(writes, workspace, design, by, user_id)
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
            **({"outcome_change": changed} if changed else {}),
        },
        actor_kind=by,
        actor_user_id=user_id,
        object_id=design.object_id,
        object_kind=KIND,
    )


def answer_text(answer: dict[str, Any] | None) -> str:
    """An answer as the reviewer reads it, to know one it read from another."""
    given = answer or {}
    return f"{given.get('resolution') or 'none given'}: {given.get('reason') or ''}"


def standing_answers(design: Design, checks: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The answers as the plan carries them. A point the reviewer finds settled is settled. One
    said to be fixed or answered that it did not find so goes with the plan as a limit, the answer
    beside it; one that breaks a level 1 rule keeps its answer and holds the lock
    (``critique.points``)."""
    found = dict(design.answers)
    read = (design.verified or {}).get("answers", {})
    for item in (design.critic or {}).get("items", []):
        key, answer = item["id"], design.answers.get(item["id"])
        check = checks.get(key, {})
        # kept as a limitation after the reviewer read it: the later word holds
        later = answer and answer["resolution"] == "limit" and (
            read.get(key) != review.text_hash(answer_text(answer))
        )  # fmt: skip
        if check.get("resolved") and not later:
            settled = answer["resolution"] if answer else "fixed"
            found[key] = {
                "reason": check.get("why"),
                **(answer or {}),
                "resolution": "answered" if settled == "answered" and not item["blocking"]
                else "fixed",
            }  # fmt: skip
        elif answer and answer["resolution"] != "limit" and not item["blocking"]:
            found[key] = {**answer, "resolution": "limit"}
    return found


async def locked_protocol(db: AsyncSession, project_id: UUID, design: Design):
    """The Protocol a committed design was locked with, word for word, while nothing of the draft
    changed after the lock: Execution runs this one, so the screens show this one. None when the
    design is not committed, or a change of plan has started since."""
    from management.workspace import objects

    committed = design.committed
    if committed is None or design.status != "committed" or design.last_seq > committed["seq"]:
        return None
    row = await objects.creation(db, project_id, design.object_id, committed["version"])
    if row is None:
        return None
    return Protocol.model_validate(((row.payload or {}).get("data") or {})["protocol"])
