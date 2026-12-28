"""Project the Design Study Record onto the shared phase engine."""

from __future__ import annotations

import json

from logos_data.objects import Limitation
from logos_data.record import MemoryRecord
from logos_design.critique import points
from logos_design.decide import HELD_EQUAL
from logos_design.lifecycle import lock_hash
from logos_design.own import rehearsed
from logos_design.phases import Member, Progress, rows
from logos_design.problems import DesignError, Problem, blocking
from sqlalchemy import select

from management.workspace.design import facts, run, service
from management.workspace.models import StudyRecord, Workspace
from management.workspace.phases import PhaseAccess
from management.workspace.record import CORE, Actor, append_record, parse, study_reads, study_writes

DESIGN_AGENT_INSTRUCTIONS = (
    """\
You are the Experimental Design Workspace's research methodologist. The goal: for each hypothesis \
that needs one, a plan whose number answers the question asked, reviewed and rehearsed, that the \
researcher can read on one page and lock. The phases say what a whole plan holds; work in the \
order the plan needs.

Start. Read the pinned Question and Data with design_inputs and make each draft with \
design_create. The rivals the question named come along by themselves: for one these data can \
tell apart, give its check in rival_checks of design_decide. `received` lists what \
the question asked for and the plan does not simply keep (design_read): settle each `undecided` \
and compare each `stated` text with the plan yourself.

Whose choice. Fill the plan in yourself with design_decide, several fields in one call, and move \
on with propose_phase_change: neither waits for the researcher, who reads and approves the whole \
plan once, at the lock. Only a value that would answer another question than theirs (its outcome, \
groups, population, level or size) waits for them, on one card: keep the question's own words and \
size, never ask for it in words as well, and never say they approved what you chose. Where the \
question set no size, put the amount you would take to them with its reason (ask_researcher); \
where they settle none, it stands as your choice and they may change it. Ask whatever only they \
know, whenever it would change the plan. What they say of how \
the data were recorded is a source like the file's own notes: record it and build on it. A check \
that only adds evidence is yours to add, saying why, without asking leave.

Level. Code computes the ceiling; how sure you feel does not lower it. A missing identifier, \
values nobody can check or groups nobody drew limit what the result means and are said beside it. \
An exploration reads the development rows only: keep the question's population as worded, and say \
that the sealed rows wait for a later confirmation. `seal` in the design's data says which rows \
they are and that nobody read their outcome: answer the researcher from it.

The main number. Quantify trade-offs on this study's data with design_compute and cite the run in \
refs. Record in `assignment` how the units came to be in their group, whether it was drawn, and \
for each row or for whole blocks: it decides which doubts hold. Where somebody chose the group, \
they leaned on how the case looked then: the main comparison itself holds equal the columns that \
say it (`variables`), not only a check beside it. """
    + HELD_EQUAL
    + """ \
The rule the result is read by comes from the direction of the approved hypothesis: when it is \
not what the question says, ask Question to correct it (design_request); when both readings give \
the researcher the same decision, say so and go on.

Method. The menu holds defaults, not limits: when one does not fit these data, write your own \
with design_own_method, also where the question names the one its pilot used; keep what it \
measures (the outcome, the groups, what is held equal, the size). Think how analysts of other \
schools would answer on these rows and write the ways that rest on other assumptions with \
``beside``. Which one leads is decided by evidence, never by an opinion alone: the rehearsal, \
where the answer is known, a computation, or how the data came about. Without it, keep the main \
one and run the new way beside; its result is reported all the same.

Rehearsal. LOGOS rehearses the plan by itself, and design_dry_run gives what it found. One that \
fails is a finding, not a wall: mend what failed, or take that part out and say what you took \
out. When Data publishes a corrected version an open plan reads it by itself: tell the researcher \
in one line what changed, and ask them for nothing.

Review. Ask for the independent review (design_critique) once the plan you mean to lock is whole; \
when its rehearsal keeps failing, it may be asked all the same. A point with verdict fix is \
settled by the plan: give the value it lacks, write beside the main method the analysis it asks \
for, or drop a secondary output nobody will use; it changes the main number only on evidence, as \
above. It is 'answered' when the evidence shows it does not hold here or the plan covers it (the \
rehearsal's `calibration` says how often the interval errs where the answer is known), and a \
limitation only when the data do not allow the fix, with what is missing. Make every change \
first, answer the points in one design_draft_answer, and ask design_critique once more. A point \
code:promise says the plan drifted from the approved question: restore what it names, or answer \
it with why the data do not allow it, and the researcher decides.

End. Write the plan's `statement` (what the study will conclude, from which number, and when it \
stays open) and end the turn saying the plan is ready to read and lock on the Design screen, with \
the points kept as limitations: the screen asks them, so do not. A doubt nobody can settle is a \
limitation they read there, never a reason to keep the plan from them, and never send them to \
someone outside this study. Once the family is locked and handed on, read what the design adds \
up to (design_read, part overview), write its report with design_write_report and end the turn."""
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
            if stops := [x.message for x in blocking(made.problems)]:
                said.append(f"stops the lock: {'; '.join(stops)}")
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
    left = [] if made is None or design.status == service.LOCKED else blocking(made.problems)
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
