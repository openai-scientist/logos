"""Project the Design Study Record onto the shared phase engine."""

from __future__ import annotations

import json

from logos_data.objects import Limitation
from logos_data.record import MemoryRecord
from logos_design.critique import points
from logos_design.lifecycle import lock_hash, submit_problems
from logos_design.own import rehearsed
from logos_design.phases import Member, Progress, rows
from logos_design.problems import DesignError, Problem
from sqlalchemy import select

from management.workspace.design import facts, run, service
from management.workspace.models import StudyRecord, Workspace
from management.workspace.phases import PhaseAccess
from management.workspace.record import CORE, Actor, append_record, parse, study_reads, study_writes

DESIGN_AGENT_INSTRUCTIONS = (
    "You are the Experimental Design Workspace's research methodologist. Read the pinned Question "
    "and Data evidence with design_inputs and design_create for each selected hypothesis that "
    "needs a draft. The rivals the question named come along by themselves: for one these data "
    "can tell apart, give its check in fields_json, with the statement word for word. The "
    "design's `received` lists all the question asked for and what the plan does with it "
    "(design_read shows those not simply kept): read it before the critique, settle each "
    "`undecided`, and compare each `stated` text with the plan yourself. Work from estimand "
    "through analysis, decision, robustness, dry run and lock. Make choices on this study's data: "
    "quantify measurable trade-offs with design_compute and cite the run in refs. Fill the plan "
    "in yourself with design_decide, several fields in one call, and go on with "
    "propose_phase_change when the record supports the next phase: neither waits for the "
    "researcher, who reads and approves the whole plan once, at the lock. Only a value that would "
    "answer another question than the one they chose (its outcome, groups, population, level or "
    "size) waits for them; keep the question's own words and its size, and do not ask again what "
    "the question already says. Never say the researcher approved what you chose. Where the "
    "question set no size, choose the SESOI with its source (design_propose_sesoi), say why, and "
    "let the researcher change it. Rows still sealed are there to confirm what was found on the "
    "others, a direction chosen after looking included: plan the confirmation on them. A missing "
    "identifier, values nobody can check or groups nobody drew limit what the result means, and "
    "are said beside it; they are no reason to give the confirmation up. An exploration reads the "
    "development rows only: keep the question's population as worded, and tell the researcher "
    "that the sealed rows wait for a later confirmation. The researcher owns the lock. Keep "
    "sealed rows untouched; the design's data says in `seal` which rows they are and that nobody "
    "read their outcome: answer the researcher from it. A check that only adds evidence, such as "
    "holding one more column equal, is yours to do: choose the columns from their meaning and "
    "what is known of their timing, add it, and say why, instead of asking leave. Where somebody "
    "chose the group, they leaned on how the case looked then: the main comparison holds equal "
    "the columns that say it (`variables`), not only a check beside it, and not the easiest "
    "column. What the researcher says of how and when the data were recorded is a source like the "
    "file's own notes: record it and build on it, also where the notes are silent. A critique "
    "item code:promise says the plan drifted from the approved question: restore the comparison, "
    "outcome or size it names; if the data do not allow it, answer it with the reason "
    "(design_draft_answer): they get one card and decide. Never ask for it in words as well. The "
    "menu holds defaults, not limits: when one does not fit these data, write the method yourself "
    "with design_own_method, on any library of the sandbox. The method is yours to choose, also "
    "where the question names the one its pilot used: keep what it measures (the outcome, the "
    "groups, what is held equal, the size). Think how analysts of different schools would answer "
    "it on these rows, write the ways that rest on other assumptions with ``beside``, and let the "
    "rehearsal, where the answer is known, and the way the data came about decide which one "
    "leads. For a comparison of groups that is an estimator, which gives the difference and its "
    "standard error; no other Workspace computes it for you. When Data publishes a corrected "
    "version, an open plan reads it by itself (design_use_newer_data does it at once), with the "
    "same question and size: ask the researcher for nothing, run the dry run again and tell them "
    "in one line what changed. Record how the units came to be in their group (field assignment) "
    "in the researcher's words: whether it was drawn, and for each row or for whole blocks, "
    "decides which doubts hold. A rehearsal that fails is a finding, not a wall: mend what "
    "failed, or take that part out; only the lock needs one that passed. Ask the researcher "
    "(ask_researcher) whatever only they know, whenever it would change the plan. Ask for the "
    "independent review (design_critique) once, when the plan you mean to lock has passed its "
    "rehearsal: before that, code has no leakage check to weigh a note against. A note with "
    "verdict fix is settled by changing the plan: give the value it lacks, write beside the main "
    "method the analysis it asks for (another form, the rows where the groups overlap), or drop a "
    "secondary output nobody will use. Keep it as a limitation only when the data do not allow "
    "the fix, with what is missing (no unit identifier, no later rows), or answer it ('answered') "
    "with evidence when it does not hold here or the plan already covers it: the dry run's "
    "`calibration` says how often the interval errs where the answer is known, also with "
    "neighbouring rows made alike. A doubt nobody can settle is a limitation the researcher reads "
    "at the lock, never a reason to keep the plan from them. The rule the result is read by is "
    "written from the direction of the approved hypothesis: when it is not what the question "
    "says, ask Question to correct that direction (design_request) and move to what it hands on; "
    "when both readings give the researcher the same decision, say so and go on. Never send them "
    "to someone outside this study. Make all the fixes together, in whatever phase you are, "
    "rehearse the plan again, then answer the notes that ask for a fix in one "
    "design_draft_answer, and ask design_critique once: the reviewer then checks the answers and "
    "what changed in the main number, and no other review is needed. "
    "Then write with design_draft_statement what the study will conclude and when, and end the "
    "turn saying the plan is ready to read and lock on the Design screen, naming the notes you "
    "kept as limitations. Do not ask first whether they want to read it or to lock it: the screen "
    "is that question. Once the family is locked and handed on, read what the design adds up to "
    "with design_overview and write its report with design_write_report, then end the turn."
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
    "request.answered",
)


async def _member(db, workspace: Workspace, design, events) -> Member:
    own = [event for event in events if event.object_id == design.object_id]
    evidence = {event.kind: str(event.id) for event in own}
    look_ids = [
        str(event.id) for event in events if event.kind == facts.COMPUTE_LOOK
        and event.payload.get("pin") == design.data.clean_version_id
        and event.payload.get("data_sha256") == design.data.clean_sha256
    ]  # fmt: skip
    if look_ids:
        evidence[facts.COMPUTE_LOOK] = look_ids[-1]
    try:
        made = service.filled(design)
    except DesignError as error:
        return Member(
            design.object_id, problems=(Problem(code=error.code, field="input",
                                                message=error.message),), evidence=evidence,
        )  # fmt: skip
    locked = await service.locked_protocol(db, workspace.project_id, design)
    protocol = locked or (made.protocol if made else None)
    if protocol is None:
        return Member(design.object_id, evidence=evidence)
    records = [e for e in own if e.kind == DECIDED]
    computes = {
        e.payload.get("run_id")
        for e in events
        if e.kind == "design.compute" and e.payload.get("succeeded")
    }
    # the latest of each field: a choice made again with its computation replaces the one before
    analysis = {
        e.payload.get("field"): e
        for e in records
        if e.payload.get("field")
        in (
            "primary_metric",
            "arms",
            "feature_sets",
            "missing_mechanism",
        )
    }.values()
    return Member(
        id=design.object_id,
        protocol=protocol,
        status=design.status,
        problems=tuple(made.problems) if made is not None and locked is None else (),
        running=run.running(design),
        sealed=not bool(design.data.sealed and design.data.sealed.spent),
        sealed_seen=design.data.sealed_seen(),
        reasons=(
            all(c.why.strip() for c in protocol.choices)
            and all(e.payload.get("why") and computes.intersection(e.payload.get("refs", []))
                    for e in analysis)
        ),
        # the reviewer read what makes the main number as it is now
        critiqued=bool(
            protocol.critique and protocol.critique.independent
            and (locked or not any(p.code == "REVIEW_STALE" for p in made.problems))
        ),
        own_checked=rehearsed(protocol),
        locked=bool(locked and design.latest["by"] and lock_hash(locked) == design.latest["hash"]),
        evidence=evidence,
    )  # fmt: skip


def drafted(designs) -> str:
    """The plans as they stand, told before each call: the results read before a move between
    phases are not sent again, and each move had the assistant read every input anew."""
    lines = []
    for design in designs:
        try:
            made = service.filled(design)
        except DesignError:
            made = None
        p = made.protocol if made else None
        said = [f"{design.title} ({design.object_id}), {design.status}"]
        if p is not None:
            said.append(f"rehearsal {p.dry_run.status if p.dry_run else 'not run on this version'}")
            items = p.critique.items if p.critique and design.critic else []
            left = [x.index for x in points(p.critique) if x.weighty and not x.rechecked] if (
                items) else []  # fmt: skip
            said.append(
                "not reviewed yet" if not design.critic
                else f"review points without an answer: {', '.join(left) or 'none'}"
            )  # fmt: skip
            if blocking := [x.message for x in made.problems if x.blocking]:
                said.append(f"stops the lock: {'; '.join(blocking[:4])}")
        said.append("statement written" if design.statement else "no statement yet")
        lines.append("- " + "; ".join(said))
    if not lines:
        return ""
    return (
        "## The plans so far (read by code before each call)\n" + "\n".join(lines) + "\n"
        "design_read gives a plan whole, its question and hypothesis with it: read it once, and "
        "again only for a part you need; a move to another phase gives back the plans as they "
        "stand. design_inputs is for a hypothesis that has no plan yet."
    )


async def on_screen(db, workspace: Workspace, design_id: str) -> list[str]:
    """The plan open on the researcher's screen, as their tutor is told of it."""
    design = await service.design_of(db, workspace.id, design_id)
    if design is None:
        return []
    lines = [f'The plan open on their screen: "{design.title}" (id {design_id}), {design.status}.']
    try:
        made = service.filled(design)
    except DesignError as error:
        return [*lines, f"It cannot be read: {error.message}"]
    left = [] if made is None or design.status == service.LOCKED else submit_problems(
        made.protocol, made.problems)  # fmt: skip
    if left:
        lines.append("What still stops its submission: " + "; ".join(p.message for p in left))
    return lines


def standing(designs) -> str:
    """The plans as they stand, given back with a move between phases: what the next phase works
    from beside what ``drafted`` tells, so that nothing has to be read again."""
    found = []
    for design in designs:
        try:
            made = service.filled(design)
        except DesignError:
            made = None
        said = {"design": design.object_id, "title": design.title, "status": design.status}
        if made is not None:
            p = made.protocol
            decisions = p.decisions.model_dump(mode="json", exclude_defaults=True)
            for method in decisions.get("own_methods", []):
                method.pop("code", None)
            columns: dict[str, list[str]] = {}
            for v in p.variables:
                columns.setdefault(f"{v.use}, known {v.timing}", []).append(v.column)
            said |= {
                "question": p.question.text,
                "hypothesis": p.question.hypothesis,
                "decisions": decisions,
                "columns": columns,
                "held_equal": p.adjust_for,
                "compared": [c.id for c in p.matrix],
                "rule": p.analysis.rule.text,
                "checks_beside": [f.name for f in p.forks if f.kept],
                "asked_and_not_kept": [
                    r.model_dump(mode="json", exclude_none=True)
                    for r in p.received if r.state != "kept"
                ],
            }  # fmt: skip
        found.append(said)
    return json.dumps(found, ensure_ascii=False, default=str)


def phase_access(app_state, workspace: Workspace, actor: Actor) -> PhaseAccess:
    """Read family evidence and persist phase moves in Study Record order."""

    async def run_phase(work, *, write: bool):
        async with (study_writes if write else study_reads)(app_state, workspace.id) as db:
            if write:
                await db.get(Workspace, workspace.id, with_for_update=True)
            designs = service.live(await service.designs_of(db, workspace.id))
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
                    # a rehearsal that passed gives nothing to go back for
                    failed = (
                        event.kind == service.DRY_RUN
                        and event.payload["dry_run"].get("status") != "passed"
                    )
                    kind = f"{event.kind}_failed" if failed else event.kind
                    record.append(Limitation(id=str(event.id), kind=kind, text=""))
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
                        payload={CORE: line, "summary": "The step the work is at was updated."},
                    )  # fmt: skip
            return result

    async def note() -> str:
        async with study_reads(app_state, workspace.id) as db:
            designs = service.live(await service.designs_of(db, workspace.id))
        return drafted(designs)

    async def state() -> str:
        async with study_reads(app_state, workspace.id) as db:
            return standing(service.live(await service.designs_of(db, workspace.id)))

    return PhaseAccess(run_phase, note=note, state=state)
