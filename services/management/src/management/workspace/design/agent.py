"""Project the Design Study Record onto the shared phase engine."""

from __future__ import annotations

from dataclasses import replace

from logos_data.objects import Limitation
from logos_data.record import MemoryRecord
from logos_design.check import content_hash
from logos_design.lifecycle import lock_hash
from logos_design.own import names
from logos_design.phases import Member, Progress, rows
from logos_design.problems import DesignError, Problem
from sqlalchemy import select

from management.workspace.design import facts, run, service
from management.workspace.models import StudyRecord, Workspace
from management.workspace.phases import PhaseAccess
from management.workspace.record import CORE, Actor, append_record, parse, study_reads, study_writes

DESIGN_AGENT_INSTRUCTIONS = (
    "You are the Experimental Design Workspace's research methodologist. Read the pinned "
    "Question and Data evidence with design_inputs and design_create for each selected "
    "hypothesis that needs a draft. Work from estimand "
    "through analysis, decision, robustness, dry run and lock. Make choices on this study's "
    "data: quantify measurable trade-offs with design_compute and cite the run in refs. "
    "Use design_decide for proposals with an impact preview and propose_phase_change when the "
    "record supports the next phase. Ask the researcher for SESOI with its source and for the "
    "level. If the researcher delegates SESOI, present it with design_propose_sesoi for approval. "
    "The researcher owns both decisions and the lock. Keep sealed rows untouched. "
    "Use design_own_method if the menu cannot answer the question. Repair the run function "
    "within the dry_run_fixes budget. Preserve the plan. At lock, get independent critique, "
    "draft answers, draft the package with package_draft, keep or drop its contents and ask "
    "the package critic to read it. Then ask the researcher to lock and hand on the family. "
    "If package tools are unavailable, tell the researcher that package review is still pending."
)

PHASE = "design.phase"
DECIDED = "design.decided"
WORK = (
    service.KIND,
    *service.EVENTS,
    service.DRY_RUN,
    service.CRITIQUE,
    "design.compute",
    "design.researcher_answered",
    facts.COMPUTE_LOOK,
    "design.request",
)


def _sesoi(decisions):
    return tuple(decisions.get(key) for key in ("sesoi", "sesoi_basis", "sesoi_source"))


def _researcher_sesoi(events, protocol) -> bool | None:
    if protocol.analysis.rule.sesoi is None and protocol.question_type in (
        "explore",
        "describe",
        "cluster",
    ):
        return True
    value, _, source = _sesoi(protocol.decisions.model_dump())
    if value is None and not protocol.decisions.sesoi_unknown:
        return False
    if value is not None and not source:
        return False
    for event in reversed(events):
        if event.kind != DECIDED:
            continue
        if _sesoi(event.payload["decisions"]) != _sesoi(protocol.decisions.model_dump()):
            break
        if event.actor_kind == "user" and not event.payload.get("prefilled"):
            return True
        if event.payload.get("delegated") and event.payload.get("approved_by"):
            return True
    return False


async def _member(db, workspace: Workspace, design, events) -> Member:
    live = await facts.with_current_exposure(db, workspace.project_id, design.data)
    held = await service.sealed_held_by_other(db, workspace.project_id, design)
    own = [event for event in events if event.object_id == design.object_id]
    evidence = {event.kind: str(event.id) for event in own}
    look_ids = [
        str(event.id) for event in events if event.kind == facts.COMPUTE_LOOK
        and event.payload.get("pin") == live.clean_version_id
        and event.payload.get("data_sha256") == live.clean_sha256
    ]  # fmt: skip
    if look_ids:
        evidence[facts.COMPUTE_LOOK] = look_ids[-1]
    try:
        made = service.filled(replace(design, data=live), held_by=held)
    except DesignError as error:
        return Member(
            design.object_id, problems=(Problem(code=error.code, field="input",
                                                message=error.message),), evidence=evidence,
        )  # fmt: skip
    locked = await service.locked_protocol(db, workspace.project_id, design)
    protocol = locked or (made.protocol if made else None)
    if protocol is None:
        return Member(design.object_id, evidence=evidence)
    critique = design.critic or {}
    records = [e for e in own if e.kind == DECIDED]
    computes = {
        e.payload.get("run_id")
        for e in events
        if e.kind == "design.compute" and e.payload.get("succeeded")
    }
    analysis = [
        e
        for e in records
        if e.payload.get("field")
        in (
            "primary_metric",
            "arms",
            "feature_sets",
            "missing_mechanism",
        )
    ]
    return Member(
        id=design.object_id,
        protocol=protocol,
        status=design.status,
        problems=tuple(made.problems) if made is not None and locked is None else (),
        running=run.running(design),
        sealed=not bool(live.sealed and live.sealed.spent),
        sesoi_by_researcher=_researcher_sesoi(records, protocol),
        reasons=(
            all(c.why.strip() for c in protocol.choices)
            and all(e.payload.get("why") and computes.intersection(e.payload.get("refs", []))
                    for e in analysis)
        ),
        critiqued=bool(critique.get("independent") and critique.get("plan_hash")
                       == content_hash(protocol)),
        own_checked=(
            bool(protocol.dry_run and protocol.dry_run.status == "passed")
            if names(protocol) else (None if not protocol.decisions.own_methods else False)
        ),
        locked=bool(locked and design.latest["by"] and lock_hash(locked) == design.latest["hash"]),
        evidence=evidence,
    )  # fmt: skip


def phase_access(app_state, workspace: Workspace, actor: Actor) -> PhaseAccess:
    """Read family evidence and persist phase moves in Study Record order."""

    async def run_phase(work, *, write: bool):
        async with (study_writes if write else study_reads)(app_state, workspace.id) as db:
            if write:
                await db.get(Workspace, workspace.id, with_for_update=True)
            designs = await service.designs_of(db, workspace.id)
            events = list(await db.scalars(
                select(StudyRecord)
                .where(StudyRecord.workspace_id == workspace.id,
                       (StudyRecord.kind.in_((*WORK, PHASE))
                        | (StudyRecord.object_kind == service.KIND)))
                .order_by(StudyRecord.seq)
            ))  # fmt: skip
            record = MemoryRecord()
            for event in events:
                if event.kind == PHASE:
                    record.append(parse(event.payload[CORE]))
                else:
                    # PhasePlan.added needs the IDs and ordering of real, non-phase work.
                    record.append(Limitation(id=str(event.id), kind=event.kind, text=""))
            loaded = len(record.lines)
            members = tuple([await _member(db, workspace, design, events) for design in designs])
            from management.workspace.design.researcher import pending_requests

            open_requests = tuple(await pending_requests(db, workspace.id))
            result = work(record, rows(Progress(members, open_requests=open_requests)))
            if write:
                for line in record.lines[loaded:]:
                    await append_record(
                        db, workspace.id, kind=PHASE, actor_kind=actor.kind,
                        actor_user_id=actor.user_id, actor_label=actor.label,
                        payload={CORE: line, "summary": f"Phase: {type(parse(line)).__name__}"},
                    )  # fmt: skip
            return result

    return PhaseAccess(run_phase)
