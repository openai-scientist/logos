"""One current table and one current question. When Data publishes a corrected version, the plans
not locked yet read it by themselves: the researcher approved the correction in Data and nobody is
asked again. When they accept a newer version of a question here, its plan goes on with that one:
every choice is open again, for the researcher to confirm on one card. What was read before
stays on the record; a locked plan stays as it was locked, and goes on as its next version."""

import logging
from uuid import UUID

from logos_design import inputs
from logos_design.ceiling import check_pinnable
from logos_design.critique import STAYS
from logos_design.problems import DesignError
from pydantic import ValidationError

from management.core.errors import APIError
from management.datasets.models import DatasetVersion
from management.workspace.design import aggregates, decision, facts, intake, service
from management.workspace.models import Workspace
from management.workspace.record import Actor, append_record, study_reads, study_writes
from management.workspace.run_scope import requested_run

logger = logging.getLogger(__name__)


async def _question(app_state, db, workspace: Workspace, design, actor: Actor) -> dict | None:
    """What the plan is on the newer version of its question the researcher accepted: made anew
    from it, every choice open again with its value before beside it. Code does not judge which
    still holds: the researcher confirms them on one card (``decision.card``)."""
    newer = design.handoff and await intake.followed(db, workspace, design.question)
    if not newer:
        return None
    (found, link_id), project = newer, workspace.project_id
    if not (design.input and design.decisions):
        raise APIError(409, "PLAN_STAYS", "It was made before a plan kept its input.")
    fields = await intake.moved_fields(
        db, workspace, found, design.input, design.question.hypothesis
    )
    sha256, hid = found.snapshot.document_sha256, found.target["id"]
    approved = await intake.build_input(db, workspace, link_id, sha256, fields)
    doc = inputs.DesignInput.model_validate(approved.document)
    question = intake.question_of(approved, doc, hid)
    old = await facts.with_current_exposure(db, project, design.data)
    source = UUID(doc.data.workspace_id)
    data = await facts.published_input(db, app_state, project, source, doc.data)
    facts.ensure_same_split(*[await db.get(DatasetVersion, UUID(x.publication_id))
                              for x in (old, data)])  # fmt: skip
    data = facts.with_outcome(inputs.tightened(data, doc), doc.hypothesis(hid).outcome)
    if old.outcome is not None and data.outcome == old.outcome:
        kind, event = await facts._event(app_state, db, old, data)
        data = data.model_copy(update={"outcome_kind": kind, "positive_class": event})
    data = facts.seen_before(old, await facts.with_current_exposure(db, project, data))
    data = intake.with_conditions(data, approved)
    check_pinnable(question, data)
    decisions, _, level = intake.first_choices(question, data, doc, hid, agent=True)
    if decisions.population == intake.AGAIN:
        decisions = decisions.model_copy(update={"population": None})
    opened = service.choices_of(design)
    choices = decision.said_again(service.filled(design).protocol, opened)
    said = (
        "The plan goes on with the newer version of its question.", intake.what_changed(found),
        f"Every choice is open again: {choices}. Propose them all in one call "
        "of design_decide, as before where it still fits: the researcher confirms them on one "
        "card. Its trial runs are to be made again.",
    )  # fmt: skip
    return {
        "summary": " ".join(filter(None, said)), "data": data.model_dump(mode="json"),
        "from_clean_version": old.clean_version_id,
        "question": question.model_dump(mode="json"), "handoff": approved.provenance,
        "input": doc.model_dump(mode="json", by_alias=True),
        "decisions": decisions.model_dump(mode="json"), "level_asked": level, "opened": opened,
    }  # fmt: skip


async def _data(app_state, db, workspace: Workspace, design, actor: Actor) -> dict | None:
    """What the plan is on the version Data published in place of the one it reads. By itself a
    locked plan stays on its own, which its kept rows are opened for, and so does one that reads
    a Data Workspace directly: a person moves these."""
    project, old, changed = workspace.project_id, design.data, ""
    doc = None
    if actor.kind == "platform" and (design.locked or old.publication_id is None):
        return None
    if old.publication_id is None:
        source = UUID(design.data_workspace_id)
        data = await facts.data_facts(app_state, db, project, source, actor.user_id)
        data = await facts.with_current_exposure(db, project, data)
        if data.model_dump(mode="json") == old.model_dump(mode="json"):
            return None
    elif not await facts.data_stale(db, design):
        return None
    else:
        data, doc = await facts.newer_publication(app_state, db, project, design)
        changed = await facts.outcome_change(app_state, db, old, data)
    said = ("Data published a corrected table: the plan reads it now.", changed,
            "Its choices stay; its trial runs are to be made again.")  # fmt: skip
    return {
        "summary": " ".join(filter(None, said)), "data": data.model_dump(mode="json"),
        "from_clean_version": old.clean_version_id,
        **({"outcome_change": changed} if changed else {}),
        **({"input": doc.model_dump(mode="json", by_alias=True)} if doc else {}),
    }  # fmt: skip


#: what may be newer under a plan, in the order it moves, and how a plan says that it stays
SOURCES = {"question": (_question, "The plan cannot go on with it:"), "data": (_data, STAYS)}


async def move(app_state, workspace_id: UUID, ids: list[str], actor: Actor, of: str) -> bool:
    """Take open plans to what is newer of their question or their data, all of ``ids`` or none:
    the one way a plan moves."""

    async def held(db, **lock) -> list:
        found = [await service.design_of(db, workspace_id, i, **lock) for i in ids]
        return [d for d in found if d.status in service.EDITABLE]

    while True:
        async with study_reads(app_state, workspace_id) as db:
            workspace, designs = await db.get(Workspace, workspace_id), await held(db)
            if len(designs) < len(ids):
                return False  # one that waits for the manager moves once it is answered
            bodies = [await SOURCES[of][0](app_state, db, workspace, d, actor) for d in designs]
        if None in bodies:
            return False
        async with study_writes(app_state, workspace_id) as db:
            now = await held(db, for_update=True)
            if [(d.last_seq, d.status) for d in now] != [(d.last_seq, d.status) for d in designs]:
                continue  # one changed meanwhile: look again
            for design, body in zip(now, bodies, strict=True):
                await service.change(db, workspace, design, "design.refreshed", body, actor)
        for i in ids:
            async with study_writes(app_state, workspace_id) as db:
                counted = await service.design_of(db, workspace_id, i)
                mine = Actor("user", actor.user_id)
                await aggregates.ensure(app_state, db, workspace, counted, mine)
        return True


async def _closed(db, workspace: Workspace, designs: list) -> dict[str, str]:
    """The plans that no version of their question the researcher accepted asks for any more, each
    with why."""
    found = {}
    for d in designs:
        newer = d.handoff and await intake.followed(db, workspace, d.question)
        if newer and newer[0].target is None:
            found[d.object_id] = "Closed: the newer question no longer asks what this plan tests."
    return found


async def follow(app_state, workspace_id: UUID, user_id: UUID) -> list[str]:
    """Move the open plans of the Workspace to what is newer. The plans of one question take the
    newer one together: they share its kept rows and the correction for their number. One the
    newer question no longer asks for is closed. One that cannot move (other sealed rows) goes on
    with its own and says why once, as its limit. The ids moved."""
    moved, actor = [], Actor("platform", user_id)

    async def stays(design, of: str, why: str, **more) -> None:
        if design.kept.get(of) == why:
            return
        async with study_writes(app_state, workspace_id) as db:
            await append_record(
                db, workspace_id, kind=service.DATA_KEPT, actor_kind="platform",
                payload={"summary": why, "of": of, **more}, actor_user_id=user_id,
                object_id=design.object_id, object_kind=service.KIND,
            )  # fmt: skip

    for of, (_, said) in SOURCES.items():
        async with study_reads(app_state, workspace_id) as db:
            designs = [d for d in await service.designs_of(db, workspace_id) if not d.closed]
            workspace = await db.get(Workspace, workspace_id)
            closed = await _closed(db, workspace, designs) if of == "question" else {}
        groups: dict[str, list] = {}
        for d in designs:
            if d.object_id in closed:
                await stays(d, of, closed[d.object_id], closed=True)
                continue
            together = d.family_key if of == "question" else None
            groups.setdefault(together or d.object_id, []).append(d)
        for group in groups.values():
            ids = [d.object_id for d in group]
            try:
                moved += ids if await move(app_state, workspace_id, ids, actor, of) else []
            except (APIError, DesignError, ValidationError, facts.ParentUnreadable) as error:
                for d in group:
                    await stays(d, of, f"{said} {getattr(error, 'message', error)}")
    return list(dict.fromkeys(moved))


async def data_published(app_state, workspace_id: UUID, user_id: UUID) -> None:
    """What Design does once Data published: its open plans follow, and the assistant goes on."""
    from management.workspace.design import initiative
    from management.workspace.runs import runs_of

    async with study_reads(app_state, workspace_id) as db:
        going = [r.id for r in await runs_of(db, workspace_id) if r.finished is None]
    for run_id in going:  # a plan is its Run's: what moves it is written there
        token = requested_run.set((workspace_id, run_id))
        try:
            if await follow(app_state, workspace_id, user_id):
                initiative.turn_ended(app_state, workspace_id, user_id)
        finally:
            requested_run.reset(token)
