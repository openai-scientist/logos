"""What an Execution Workspace does without being asked.

The plan is locked, so most of the way needs nobody's judgement: code starts the runs, reads the
family by its locked rules and moves from phase to phase, and calls the assistant where there is
something to find out. The researcher keeps what is theirs: accepting the family, approving a
deviation, writing the conclusions, and opening the sealed rows where the approval of the plan does
not cover it (``State.asks_first``). Where it does, they open once the assistant's turn that called
``execution_final_check`` ended (``service.open_seal``), and on no other end.

``go_on`` is called after anything changes in a Run (a link accepted, a run ended, a conclusion
written, a turn ended). It reads the record and does what is due, so it can be called twice and
after a restart:

1. the development runs start once the locks and the data version hold;
2. once every run the family needs ended, the family is read. A run that failed is first looked
   into by the assistant, once, who may run it again; then what did end is read;
3. the assistant is asked, once for each ``due`` moment, to look at what just came in;
4. once the assistant drafted a conclusion for every main hypothesis, the independent review reads
   the work, once, and again only when its main part changed. The assistant answers the points that
   ask for it, once, and corrects its drafts. Only then does the researcher get them, to approve or
   write in their own words, once.

Approvals are the researcher's."""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass
from uuid import UUID

from logos_data import review
from logos_execution.forks import agrees, apart
from sqlalchemy.exc import DBAPIError

from management.core.errors import APIError
from management.workspace import attention, phases, plain, runs
from management.workspace.execution import service
from management.workspace.models import StudyRecord, Workspace
from management.workspace.record import append_record, study_reads, study_writes, work_of
from management.workspace.run_scope import run_key
from management.workspace.show import latest_words
from management.workspace.turns import free_session, main_sessions, start, turns_of
from management.workspace.waiting import Stand

logger = logging.getLogger("management.workspace.execution")

#: the first words of a turn the platform asked for
ASKED = "[platform]"
#: every step running in this process
tasks: set[asyncio.Task] = set()


#: the moments before the final check
FIRST = ("developed", "held")


@dataclass(frozen=True)
class Moment:
    """Something the assistant has not looked at: ``key``, what it is about (``on``: the moment
    is asked once for each) and what the assistant is told."""

    key: str
    on: str
    text: str


DEVELOPED = (
    "Every design ran on its development rows. Look into these "
    "results beside the plan, on the development rows: where the models fail, what drives the "
    "result, which locked assumption the data strain. Choose what is worth knowing for this "
    "question; a few analyses that could change how the result is understood are worth more "
    "than many. Then tell the researcher, shortly, what you found. "
)
READ = (
    "The family was read by its locked rules. Read the result, then do the research that gives "
    "it meaning: carry out the locked analyses that are yours (forks with by: assistant), look "
    "for what could break the conclusion or explain it, and set it beside the papers the "
    "question rests on. Then draft a conclusion for each hypothesis, and "
    "tell the researcher, shortly, what was found, how far it can be trusted and what would settle "
    "the rest. An independent reviewer reads your drafts next, before the researcher is asked for "
    "their conclusion: do not ask them for it now."
)
REVIEWED = (
    "An independent reviewer read the results and your drafts of the conclusions. "
    f"{review.ASKED} Take up each point below on its merits: settle it with an analysis where one "
    "can; where a draft says more than the results, or something wrong, draft it again "
    "corrected. The conclusion is the researcher's: they get your corrected draft now, to approve "
    "as it is or write in their own words. Then write "
    "the researcher the message they will act on, whole in itself: the answer to their question "
    "first, with the number, its interval and the rows it comes from; what it means for their "
    "decision; the one or two doubts that could change it; what the draft now says otherwise than "
    "before, if anything. They never saw the review: name no point or run by its "
    "number. The points:\n"
)


def _results(state: service.State, part: str) -> bool:
    f = state.family
    assert f is not None
    return all("result" in state.done.get((d, part), {}) for d in f.protocols if part in f.parts(d))


def _forks_in(state: service.State) -> bool:
    return all((state.forks.get(key) or {}).get("status") == "done" for key in state.forks_needed())


def _broken(state: service.State) -> dict[str, str]:
    """The runs that gave no result, for a reason the assistant can look into, with it."""
    return {
        f"{d} on the {p} rows": b["failure"] for (d, p), b in sorted(state.done.items())
        if "failure" in b and "No sandbox" not in b["failure"]
    }  # fmt: skip


def readable(state: service.State) -> bool:
    """Whether the platform reads the family now: every run the family needs ended, and the
    assistant has looked once into those that gave no result."""
    ended = [state.done.get(k) for k in state.needed()]
    if state.reading is not None or not all(ended) or not _forks_in(state):
        return False
    failed, broken = sum("failure" in b for b in ended), _broken(state)
    on = ", ".join(broken)
    return not failed or (
        failed == len(broken)
        and any(a["moment"] == "failed" and a["on"] == on for a in state.asked)
    )


def _disagreements(state: service.State) -> str:
    """What the numbers just read contradict, for the assistant to look into first."""
    rows = [r for r in state.reading.get("readings", []) if r.get("decision")]
    first = {(r["design"], r["item"]): r["decision"]["interval"] for r in rows
             if r["part"] == "development"}  # fmt: skip
    found = [
        f"{f['design']}/{f['part']}/{f['key']}: the planned check “{f['name']}” gives "
        f"{f['decision']['text']}"
        for f in state.reading.get("forks") or []
        if f.get("decision") and agrees(f["fork"], f["holds"]) is False
    ]
    for r in rows:
        was = first.get((r["design"], r["item"]))
        if r["part"] == "sealed" and was and apart(r["decision"]["interval"], was):
            found.append(f"{r['key']}: its interval does not meet that of the first look")
    for (d, part), body in sorted(state.done.items()):
        if (second := body.get("recount") or {}).get("state") == "mismatch":
            found.append(f"{d} on the {part} rows: a second computation found {second.get('why')}")
    if not found:
        return ""
    return (
        "\n\nThese do not agree. Look for the reason first, in any way you see fit, and tell the "
        "researcher what it is, or that you did not find it. A reason explains the result; the "
        "level stays as read, since only a corrected and repeated run could raise it:\n"
        + "\n".join(f"- {x}" for x in found)
    )


def due(state: service.State) -> Moment | None:
    """What the assistant has not looked at yet, or None."""
    f = state.family
    if f is None or state.running or state.package is not None:
        return None
    found: Moment | None = None
    broken = _broken(state)
    if state.reading is not None:
        on = str(state.reading["seq"])
        found = Moment("read", on, READ + _disagreements(state))
        ask = [p for p in state.points.values() if p.asks]
        if (last := state.reviewed()) and ask:
            points = "\n".join(f"- {p.id}, on {p.where}: {p.text} {p.harm}".rstrip() for p in ask)
            found = Moment("reviewed", str(last["seq"]), REVIEWED + points)
    elif broken:
        said = "; ".join(f"{k}: {why}" for k, why in broken.items())
        found = Moment(
            "failed", ", ".join(broken),
            f"These runs gave no result: {said}. Find the cause. If running again can help, do "
            "it with execution_run; if the plan or the data are the cause, say which and what "
            "to do (a deviation, or a request to the Workspace that can change it). If nothing "
            "helps, tell the researcher plainly: the study still ends, with what did run and the "
            "reason the rest gave no number.",
        )  # fmt: skip
    elif f.confirms and state.seal is None and _results(state, "development"):
        # what they wrote in another Workspace held the check back: the assistant reads it, once
        held = state.starts and not state.asks_first
        found = Moment("held" if held else "developed", f.object_id + f":{f.version}",
                       ("" if held else DEVELOPED) + state.goes_on)  # fmt: skip
    if found is None or any(a["moment"] == found.key and a["on"] == found.on for a in state.asked):
        return None
    return found


def concluded(state: service.State) -> bool:
    """Whether the researcher concluded on every main hypothesis."""
    f = state.family
    return f is not None and set(f.main) <= set(state.conclusions)


def review_due(state: service.State) -> bool:
    """Whether the independent review runs now: every main hypothesis has a draft on what was read
    (or the researcher's own conclusion), and no review read the work since its main part last
    changed."""
    if state.reading is None or state.package is not None or state.reviewed() is not None:
        return False
    drafted = {k for k, d in state.drafts.items() if d["seq"] > state.reading["seq"]}
    return set(state.family.main) <= drafted | set(state.conclusions)


# ---- the assistant's turn ----------------------------------------------------------------------


async def _ask(app_state, workspace: Workspace, user_id: UUID, moment: Moment, family) -> None:
    async with study_writes(app_state, workspace.id) as db:
        session = await free_session(db, app_state, workspace.id, user_id)
    if session is None:
        return
    text = f"{ASKED} {moment.text}"
    if moment.key in FIRST:  # said in another conversation, a stop still counts
        said = await latest_words(app_state, workspace.id)
        text += f"\nTheir latest words in the study: {json.dumps(said, ensure_ascii=False)}"
    turn_id = await start(app_state, workspace, session, user_id, text, title="Execution",
                          by="code")  # fmt: skip
    async with study_writes(app_state, workspace.id) as db:
        await append_record(
            db, workspace.id, kind=service.TURN_ASKED, actor_kind="platform",
            actor_user_id=user_id,
            payload={"family": family.ref, "moment": moment.key, "on": moment.on,
                     "turn_id": turn_id, "session_id": str(session.id),
                     "summary": "Asked the assistant to go on with what just happened."},
        )  # fmt: skip


async def _turn(app_state, workspace_id: UUID) -> bool:
    """Whether the assistant is in a turn in this Workspace, or waits for the researcher: the
    end of the turn goes on from there (``WorkspaceKind.turn_ended``)."""
    async with study_reads(app_state, workspace_id) as db:
        rows = await main_sessions(db, workspace_id)
    return any(turns_of(app_state).status_of(x) != "idle" for x in rows)


# ---- the steps ---------------------------------------------------------------------------------


async def _state(app_state, workspace_id: UUID) -> tuple[Workspace, service.State]:
    async with study_reads(app_state, workspace_id) as db:
        workspace = await db.get(Workspace, workspace_id)
        return workspace, await service.state_of(db, workspace)


async def _step(app_state, workspace_id: UUID, user_id: UUID) -> None:
    """Do the step that is due. Each act passes ``runs.may_work``: none follows a stop."""
    from management.workspace.execution import critic

    workspace, state = await _state(app_state, workspace_id)
    f = state.family
    if f is None:
        return
    await phases.advance(app_state, workspace)
    if service.progress(state).broken_locks:
        return
    parts = ("development", "sealed") if state.seal is not None else ("development",)
    for part in parts if state.reading is None else ():  # once read, no run changes it
        waits = [
            d for d, p in state.needed()
            if p == part and (d, p) not in state.done and (d, p) not in state.running
        ]  # fmt: skip
        waits += [
            d for d, p, fork in state.forks_needed()
            if p == part and d not in waits
            and (state.forks.get((d, p, fork)) or {}).get("status") == "interrupted"
        ]  # fmt: skip
        if waits:  # on data withdrawn since, the run says so: then what did run is read
            await service.start_runs(
                app_state, workspace, part, waits, user_id=user_id, by_code=True
            )
            return
    failed = any("failure" in b for b in state.done.values())
    # a run that failed may still be put right in the turn that looks into it
    if readable(state) and not (failed and await _turn(app_state, workspace_id)):
        await service.read_results(app_state, workspace, user_id=user_id, by_code=True)
        await phases.advance(app_state, workspace)
        workspace, state = await _state(app_state, workspace_id)
    if await _turn(app_state, workspace_id) or state.halted:
        return  # a person who stopped it has done nothing here since: no turn of a model starts
    if state.starts and state.seal is None and await service.open_seal(
        app_state, workspace, "Approved with the plan.", user_id=user_id, by_agent=True
    ):  # fmt: skip
        return
    moment = due(state)
    if moment is not None:
        try:
            await _ask(app_state, workspace, user_id, moment, f)
        except APIError as error:
            # no model, the budget spent, or the researcher asked first: the work stands without
            logger.info("the assistant was not asked (%s): %s", moment.key, error.code)
        else:
            return
    if review_due(state):
        try:
            await critic.review(app_state, workspace, user_id=user_id, by_code=True)
        except APIError as error:
            logger.info("the review did not run: %s", error.code)
        else:
            go_on(app_state, workspace_id, user_id)


#: how long the next step waits, in seconds, each time the database was lost under one
DATABASE_LOST = (2, 10, 60)
_running: dict[tuple[UUID, str | None], asyncio.Task] = {}
_again: dict[tuple[UUID, str | None], UUID] = {}


def go_on(app_state, workspace_id: UUID, user_id: UUID) -> None:
    """Do what is due in the Workspace, in the background, one step at a time: called while a
    step runs, it runs once more after it."""
    key = run_key(workspace_id)
    if not key[1]:
        return  # all work is a Run's: outside one, code writes and starts nothing
    if key in _running:
        _again[key] = user_id
        return

    async def steps() -> None:
        by: UUID | None = user_id
        waits = iter(DATABASE_LOST)
        try:
            while by is not None:
                try:
                    await _step(app_state, workspace_id, by)
                except (DBAPIError, OSError) as error:
                    # each step reads where the study stands anew, so it is safe to do again
                    if (wait := next(waits, None)) is None:
                        logger.warning("execution did not go on by itself", exc_info=True)
                    else:
                        logger.info("the database was lost, again in %ss: %s", wait, error)
                        await asyncio.sleep(wait)
                        continue
                except APIError as error:
                    logger.info("execution did not go on by itself: %s", error.code)
                except Exception:  # noqa: BLE001 - the Workspace still goes on by hand
                    logger.warning("execution did not go on by itself", exc_info=True)
                by = _again.pop(key, None)
        finally:
            _running.pop(key, None)
            _again.pop(key, None)
        attention.watch(app_state, workspace_id, key[1])

    task = _running[key] = asyncio.create_task(steps(), name=work_of(workspace_id))
    tasks.add(task)
    task.add_done_callback(tasks.discard)


async def restarted(app_state, workspace: Workspace, rows: list[StudyRecord]) -> None:
    """The server stopped under runs of the locked plan: they start again by themselves."""
    go_on(app_state, workspace.id, rows[-1].actor_user_id)


async def quiet(app_state, workspace_id: UUID) -> None:
    """Until the step running for the Workspace ends (a review it started, above all)."""
    task = _running.get(run_key(workspace_id))
    if task is not None:
        await asyncio.gather(task, return_exceptions=True)


# ---- who it waits for --------------------------------------------------------------------------


async def stands(app_state, db, workspace: Workspace) -> Stand | None:
    """What only Execution knows of who is waited for; None: the conversation says."""
    from management.workspace.continuity import going_on

    state = await service.state_of(db, workspace)
    wrote = state.called is not None and await service.heard(db, state.called)
    over = await runs.ended_run(db, workspace.id) is not None
    key = run_key(workspace.id)
    return standing(state, key in _running, key in going_on, wrote, over)


def _chance(family: service.Family) -> str:
    """What the plan said the final check can show: said before the rows are opened, as they are
    opened once."""
    found = [
        (p.diagnosis.power_at_sesoi, p.strategy.rows_used if p.strategy else None)
        for p in family.protocols.values()
        if p.level == "confirmation" and p.diagnosis is not None
        and p.diagnosis.power_at_sesoi is not None
    ]  # fmt: skip
    if not found:
        return ""
    power, rows = min(found, key=lambda x: x[0])
    few = f"its {rows:,} rows" if rows else "its rows"
    return (
        f". In that check {few} have a chance of about {power:.0%} of seeing the smallest "
        "difference that matters. A final check that does not settle it would not mean there is no "
        "difference"
    )


def standing(
    state: service.State, working: bool, resumes: bool = False, wrote: bool = False,
    over: bool = False,
) -> Stand | None:  # fmt: skip
    """``resumes``: a cut turn goes on by itself, and may still start the final check. ``wrote``:
    the person wrote or decided something after the assistant started it. ``over``: its Run ended,
    so what a run still gives is read when a person asks."""
    if state.family is None:
        return Stand(
            "you", "hand a locked plan on from Experimental Design and accept it here",
            next="its runs start by themselves", answer=[{"by": "screen", "part": "inputs"}],
        )  # fmt: skip
    if state.package is not None:
        return Stand("nobody", "Nothing is waited for: the research package is ready")
    if state.running:
        count = len(state.running)
        return Stand(
            "me", f"{count} run{'s' if count > 1 else ''} of the locked plan",
            next="their results wait unread, as this Run has ended: write to me to read them"
            if over else "I read what they gave",
            since=min((x["since"] for x in state.running.values() if x.get("since")), default=None),
            why="each method is fitted on every split of the rows, as the plan says",
        )  # fmt: skip
    if working:
        return Stand("me", "The next step of the locked plan", next="I tell you what it gave")
    # with the rows kept aside open, a first conclusion no longer stands for the answer
    known = (
        state.reading is None and state.seal is None
        and set(state.family.main) <= set(state.initial)
    )  # fmt: skip
    failed = {
        f"{state.family.name(d)} on {plain.PART[p]}": b["failure"].rstrip(".")
        for (d, p), b in state.done.items() if "failure" in b
    }  # fmt: skip
    if failed and state.reading is None:
        return Stand(
            "you",
            "run again what failed, or " + ("ask for the package" if known
                                            else "conclude on what is known now"),
            why="; ".join(f"{run} gave no result: {why}" for run, why in failed.items()),
            next="the study ends with what did run, and the reason the rest gave no number",
            answer=[{"by": "message"}, {"by": "screen", "part": "package" if known
                                        else "conclusions"}],
        )  # fmt: skip
    unread = state.reading is None and all(k in state.done for k in state.needed())
    if over and unread and not known:
        return Stand(
            "you", "write to me to read the results: they came after this Run ended",
            next="they are read by the rules locked before, in a new Run",
            answer=[{"by": "message"}],
        )  # fmt: skip
    # the assistant or the reviewer is about to be called, while a Run is open; the final check
    # never waits for that
    if not over and ((moment := due(state)) and moment.key not in FIRST or review_due(state)):
        return None
    if state.reading is not None or (over and known):
        part = "package" if known or concluded(state) else "conclusions"
        return Stand(
            "you",
            "read the result, then ask for the package" if part == "package"
            else "read the result, then approve the drafted conclusion or write your own",
            next="the research package is assembled",
            answer=[{"by": "screen", "part": part}],
        )  # fmt: skip
    ready = state.family.confirms and state.seal is None and _results(state, "development")
    if ready and not resumes:
        why = state.asks_first or (
            "you stopped the assistant"
            if state.halted
            else "you wrote or decided something after the assistant started it"
            if wrote
            else "the assistant started it, but was cut off before it began"
            if state.called
            else "the assistant did not start it"
        )
        return Stand(
            "you", "start the final check on rows not used yet, or stop at this first answer. You "
            f"are asked because {why}" + _chance(state.family),
            next="the check runs once and is read by the rule fixed before; without it the first "
            "answer stands as a lead, not a confirmed result"
            + (f". The rows for it {state.rows_said}" if state.opened_before else ""),
            answer=[{"by": "screen", "part": "seal"}],
        )  # fmt: skip
    return None
