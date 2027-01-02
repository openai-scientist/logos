"""How the Writing Workspace writes a paper from a research package.

1. ``outline``: code reads the package into a fact sheet and Toulmin cards, one call plans the
   argument, and the outline waits for the person.
2. ``paper``, once they accept it: the sections are written, each from those before it
   (``prompts.ORDER``), the critic reads the draft with its exhibits once and the sections it names
   are revised, a humanizer pass rewrites each section, one call makes the whole one paper, code
   checks numbers, citations, conclusions and the level of the claim, and the critic reads the
   result against the package and the conditions of the approval, and again what the fix changed.
   What still fails after one fix is told with the
   paper, never hidden.
3. ``feedback``: one section of the version the person reads, revised on their words.

Each of these is a job on the record (``continuity.JOBS``): it is claimed under the Workspace's
lock before anything is asked of a model, so two requests never write twice. Its start names the
package, by version and hash, and all that is needed to go on with it."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID, uuid4

from logos_agent import Role, Runtime
from logos_agent.events import NOT_INDEPENDENT
from logos_paper import cards as cardmod
from logos_paper import checks, exhibits, facts, prompts, render
from sqlalchemy.ext.asyncio import AsyncSession

from management.core.errors import APIError
from management.workspace import continuity, exposure, links, objects, review, runs
from management.workspace.configuration import agent_model, critic_of
from management.workspace.execution.service import PACKAGE
from management.workspace.models import StudyRecord, Workspace
from management.workspace.record import append_record, study_reads, study_writes, work_of
from management.workspace.turns import (
    StudyRecordPort,
    WorkspaceContext,
    budget_of,
    ensure_turn_allowed,
)
from management.workspace.waiting import Stand
from management.workspace.writing import host, service

Json = dict[str, Any]
logger = logging.getLogger("management.workspace.writing")
OUTLINE, PAPER, FEEDBACK = "outline", "paper", "feedback"
#: seconds between two looks, while the provider is waited for, at whether a person stopped it
LOOK_AGAIN = 10.0
#: the calls of a model this server makes at once for all the papers it writes: one paper asks for
#: its seven sections together, and a second one then waits its turn
CALLS_AT_ONCE = 8

#: the jobs this process runs, by id (``continuity.held_jobs``)
_tasks: dict[str, asyncio.Task | None] = {}


def held(app_state) -> set[str]:
    return set(_tasks) | host.held()


async def settle() -> None:
    """Wait for every paper being written in this process (tests)."""
    while running := [t for t in _tasks.values() if t is not None]:
        await asyncio.gather(*running, return_exceptions=True)


def _calls(app_state) -> asyncio.Semaphore:
    """The app's calls at once, made in its own event loop."""
    slots = getattr(app_state, "writing_calls", None)
    if slots is None:
        slots = app_state.writing_calls = asyncio.Semaphore(CALLS_AT_ONCE)
    return slots


# ---- a job: claimed, run, ended ----------------------------------------------------------------


async def start(app_state, workspace: Workspace, user_id: UUID) -> None:
    """Plan a new paper from the package handed on; the outline then waits for the person."""

    async def ask(db, held, package, state) -> Json:
        return {"attempt_id": str(uuid4())}

    await _claim(app_state, workspace, user_id, OUTLINE, ask)


async def accept(
    app_state, workspace: Workspace, user_id: UUID, attempt_id: str, edits: Json
) -> None:
    """Write the paper of the outline the person read, with their edits. One already accepted
    whose writing was cut off is written again as it was accepted."""

    async def ask(db, held, package, state) -> Json:
        outline = state["outline"]
        if outline is None or outline["attempt_id"] != attempt_id:
            raise APIError(409, "STALE", "This is not the latest outline: read it again")
        _same_source(outline["package"], package)
        if outline["status"] == "accepted":
            if (state["paper"] or {}).get("attempt_id") == attempt_id:
                return None  # it is written already
            return {"attempt_id": attempt_id}
        await append_record(
            db, held.id, kind=service.OUTLINE, actor_kind="user", actor_user_id=user_id,
            payload=_accepted(outline, edits),
        )  # fmt: skip
        return {"attempt_id": attempt_id}

    await _claim(app_state, workspace, user_id, PAPER, ask)


async def feedback(
    app_state, workspace: Workspace, user_id: UUID, version: int, section: str, text: str
) -> None:
    """Revise one section of version ``version`` of the paper on the person's words."""

    async def ask(db, held, package, state) -> Json:
        paper = state["paper"]
        if paper is None:
            raise APIError(409, "NO_PAPER", "There is no paper yet")
        if paper["version"] != version:
            raise APIError(
                409, "STALE", f"The paper is at version {paper['version']}: read it again"
            )
        _same_source(paper["package"], package)
        if section not in paper["sections"]:
            raise APIError(422, "NO_SECTION", f"The paper has no section {section}")
        return {"attempt_id": paper["attempt_id"], "version": version, "section": section,
                "text": text}  # fmt: skip

    await _claim(app_state, workspace, user_id, FEEDBACK, ask)


def _same_source(written_from: Json, now: Json) -> None:
    if why := service.changed(written_from, now):
        raise APIError(
            409, "SOURCE_CHANGED", f"{why}: start a new outline from it. What was written stays "
            "and can still be read",
        )  # fmt: skip


async def _claim(app_state, workspace: Workspace, user_id: UUID, work: str, ask) -> None:
    """Open the job ``work``, under the lock of the Workspace: its start is written once, after
    all that can refuse it. ``ask(db, workspace, package, state)`` gives what it goes on from, None
    when there is nothing left to do."""
    async with study_reads(app_state, workspace.id) as db:
        await ensure_turn_allowed(app_state, db, workspace.project_id)
    await agent_model(app_state, workspace.id, Role.ASSISTANT)
    job_id = str(uuid4())
    try:
        async with study_writes(app_state, workspace.id) as db:
            row = await db.get(Workspace, workspace.id, with_for_update=True)
            state = await service.state_of(db, row)
            if state["running"] is not None:
                raise APIError(409, "WRITING_RUNNING", "The paper is being written: wait for it")
            package = await service.received(db, row)
            if package is None:
                raise APIError(409, "NO_PACKAGE", "Accept an approved link from Execution first: "
                               "the paper is written from the package it hands on")  # fmt: skip
            service.ensure_usable(package)
            if (asked := await ask(db, row, package, state)) is None:
                return
            within = await runs.ensure_open(db, app_state, row, actor_user_id=user_id,
                                            title="Writing")  # fmt: skip
            job = {
                "job_id": job_id, "work": work, "run_id": within.id,
                "package": service.source(package), **asked,
            }  # fmt: skip
            _tasks[job_id] = None  # held from before the start is written
            await _started(db, row.id, user_id, job)
    except BaseException:
        _tasks.pop(job_id, None)
        raise
    _launch(app_state, workspace.id, user_id, job)


async def _started(db: AsyncSession, workspace_id: UUID, user_id: UUID | None, job: Json) -> None:
    said = {
        OUTLINE: f"Planning a paper from “{job['package']['title']}”.",
        PAPER: "Writing the paper of the accepted outline.",
        FEEDBACK: f"Revising {job.get('section')}.",
    }[job["work"]]
    await append_record(db, workspace_id, kind=service.STARTED, payload={**job, "summary": said},
                        actor_kind="platform" if job.get("again") else "user",
                        actor_user_id=user_id)  # fmt: skip


def _launch(app_state, workspace_id: UUID, user_id: UUID, job: Json) -> None:
    writer = Writer(app_state, workspace_id, user_id, job)
    task = asyncio.create_task(writer.run(), name=work_of(workspace_id))
    _tasks[job["job_id"]] = task
    task.add_done_callback(lambda _: _tasks.pop(job["job_id"], None))


async def restarted(app_state, workspace: Workspace, rows: list[StudyRecord]) -> None:
    """Go on, once, with the writing a restart of the server cut off."""
    last = next((r for r in reversed(rows) if r.kind == service.STARTED), None)
    if last is not None and last.payload["work"] == host.MANUSCRIPT:
        return await host.go_on(app_state, workspace, last.actor_user_id, last.payload)
    if last is None or last.payload.get("again"):
        return
    job = {**last.payload, "job_id": str(uuid4()), "again": True}
    _tasks[job["job_id"]] = None
    try:
        async with study_writes(app_state, workspace.id) as db:
            await db.get(Workspace, workspace.id, with_for_update=True)
            await runs.may_work(db, workspace.id, "code")
            await _started(db, workspace.id, last.actor_user_id, job)
    except BaseException:
        _tasks.pop(job["job_id"], None)
        raise
    _launch(app_state, workspace.id, last.actor_user_id, job)


# ---- the writing -------------------------------------------------------------------------------


def _json(text: str) -> Json | None:
    """The JSON object a model returned, inside a fence or not; None when there is none."""
    m = re.search(r"\{.*\}", text, re.DOTALL)
    try:
        found = json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        return None
    return found if isinstance(found, dict) else None


def _clean(text: str) -> str:
    """A section's text without a heading the model added; nothing, where only headings are left."""
    lines = text.strip().splitlines()
    while lines and (re.match(r"^#{1,2}\s", lines[0]) or lines[0].startswith("#")
                     and lines[0].strip("#* ").title() in prompts.SECTIONS):  # fmt: skip
        lines = "\n".join(lines[1:]).strip().splitlines()
    # the ids of limitations are the model's own: the paper prints no list of them
    text = _OWN_IDS.sub(_without_own, "\n".join(lines))
    if not re.sub(r"^\s*#{1,6}(?:\s.*)?$", "", text, flags=re.MULTILINE).strip():
        return ""
    return re.sub(r"\bLIM\d+\b", "the limitation", text).strip()


_OWN_IDS = re.compile(r"\s*[\[(][^\[\]()]*\bLIM\d+\b[^\[\]()]*[\])]")


def _without_own(m: re.Match[str]) -> str:
    said = m.group().strip()
    kept = [
        x
        for x in re.split(r"\s*[,;]\s*", said[1:-1])
        if not re.fullmatch(r"(?:see\s+)?LIM\d+(\s*[-–]\s*LIM\d+)?", x)
    ]
    return f" {said[0]}{'; '.join(kept)}{said[-1]}" if kept else ""


def _lines(given: Any) -> list[str]:
    return [str(x) for x in given] if isinstance(given, list) else []


def _table(given: Any) -> Json:
    return given if isinstance(given, dict) else {}


def _accepted(outline: Json, edits: Json) -> Json:
    warrants, sections = edits.get("warrants") or {}, edits.get("sections") or {}
    return {
        **outline,
        "status": "accepted",
        "summary": "The outline was accepted.",
        "title": edits.get("title") or outline["title"],
        "cards": (made := [{**c, "warrant": warrants.get(c["id"], c["warrant"]) or None}
                           for c in outline["cards"]]),
        "aif": cardmod.aif(made),
        "sections": {n: sections.get(n, points) for n, points in outline["sections"].items()},
    }  # fmt: skip


class Writer:
    """One job: what it reads, the calls it makes and what it records."""

    def __init__(self, app_state, workspace_id: UUID, user_id: UUID, job: Json) -> None:
        self.app_state, self.workspace_id, self.user_id = app_state, workspace_id, user_id
        self.job = job
        self.captions: dict[str, str] = {}
        self.at = time.monotonic()

    async def run(self) -> None:
        work = {OUTLINE: self.outline, PAPER: self.paper, FEEDBACK: self.revise}[self.job["work"]]
        try:
            async with study_reads(self.app_state, self.workspace_id) as db:
                self.workspace = await db.get(Workspace, self.workspace_id)
                package = await self._package(db)
                # what is sent is what this reading saw: a mark set back meanwhile is no matter
                self.job = {**self.job, "package": service.source(package)}
                self.state = await service.state_of(db, self.workspace)
                run = await runs.open_run(db, self.workspace_id)
                link = await links.current(db, self.workspace.project_id,
                                           self.job["package"]["link_id"])  # fmt: skip
            self.conditions = runs.conditions_text(run)
            self.approved_on = link.payload["data"]["decision"].get("conditions") or []
            self.found = facts.sheet(package["contents"])
            self.exhibits = exhibits.exhibits(package["contents"], self.found)
            await work()
        except Exception as error:  # noqa: BLE001 - recorded: the person may ask for it again
            if not isinstance(error, APIError):
                logger.warning("the writing failed: %s", type(error).__name__)
            message = error.message if isinstance(error, APIError) else type(error).__name__
            await self._stopped({
                "summary": f"The writing stopped: {message}", "message": message,
                "code": getattr(error, "code", None)})  # fmt: skip

    async def _stopped(self, said: Json) -> None:
        """The end of a job that failed. The database may be what failed, so it is tried again: a
        job without an end keeps the Workspace waiting for it."""
        for wait in (*continuity.DELAYS, None):
            try:
                async with study_writes(self.app_state, self.workspace_id) as db:
                    return await self._append(db, service.FAILED, said)
            except APIError:  # the Run is over and takes no more (``service.state_of`` says so)
                return
            except Exception:  # noqa: BLE001 - a restart ends the job where no try does
                if wait is None:
                    raise
                logger.warning("the end of the writing was not recorded: trying again")
                await asyncio.sleep(wait)

    # ---- the record

    async def _append(self, db: AsyncSession, kind: str, payload: Json) -> None:
        about = {k: self.job[k] for k in ("job_id", "run_id", "attempt_id")}
        await append_record(
            db, self.workspace_id, kind=kind, payload={**about, **payload}, actor_kind="platform",
            actor_user_id=self.user_id, actor_label="platform:writing",
        )  # fmt: skip

    async def _allowed(self, db: AsyncSession) -> None:
        """The job goes on only in the Run it was started in: a person's stop ends it."""
        now = await runs.may_work(db, self.workspace_id, "code")
        if now is None or now.id != self.job["run_id"]:
            raise APIError(409, "RUN_REPLACED", "The Run it was written in is over")

    async def write(self, kind: str, payload: Json) -> None:
        async with study_writes(self.app_state, self.workspace_id) as db:
            await self._allowed(db)
            await self._append(db, kind, payload)

    def _step(self, step: str, title: str, line: str, **detail: Any) -> Json:
        begun, self.at = self.at, time.monotonic()
        return {"summary": f"{title}: {line}", "step": step, "title": title, "line": line,
                "ms": int((self.at - begun) * 1000), **detail}  # fmt: skip

    async def step(self, step: str, title: str, line: str, **detail: Any) -> None:
        await self.write(service.STEP, self._step(step, title, line, **detail))

    async def _ended(self, db: AsyncSession, step: Json) -> None:
        """The last step and the end of the job, in the transaction of what it made: a restart
        never does again what is kept."""
        await self._append(db, service.STEP, step)
        await self._append(db, service.DONE, {"summary": "The writing ended."})

    async def _package(self, db: AsyncSession) -> Json:
        """The package of the job as it may be used now: it may be withdrawn, unpinned or replaced
        meanwhile, or a column of it marked as personal, which what was made so far may quote."""
        now = await service.received(db, self.workspace)
        if now is None:
            raise APIError(409, "NO_PACKAGE", "The package it was written from is no longer handed "
                           "on to this Workspace: accept a link to it again")  # fmt: skip
        service.ensure_usable(now)
        _same_source(self.job["package"], now)
        return now

    # ---- the model

    async def ask(self, instructions: str, text: str, name: str) -> str:
        """What the writer's model answered."""
        chosen = await agent_model(self.app_state, self.workspace_id, Role.ASSISTANT)
        status, output = await self._answered(
            chosen, Role.READER, instructions, text, name, continuity.LIMIT_LONGEST
        )
        if status != "done" or not output.strip():
            raise APIError(503, "AGENT_UNAVAILABLE", f"The model did not answer ({name}: "
                           f"{status if status != 'done' else 'an empty answer'})")  # fmt: skip
        return output.strip()

    async def _answered(self, chosen, role, instructions, text, name, longest: float):
        """How a call ended and what it said. A provider that asks to wait is waited for, as a turn
        waits (``continuity.DELAYS``), up to ``longest`` seconds at a time; a person's stop ends the
        wait."""
        for again in range(len(continuity.DELAYS) + 1):
            told: list[float] = []

            def goes_on(provider: Mapping | None, again=again, told=told) -> str | None:
                if provider is None or again == len(continuity.DELAYS):
                    return None
                asked = provider.get("wait_s")
                wait = continuity.DELAYS[again] if asked is None else asked
                if wait > longest:
                    return None
                told.append(wait)
                return (datetime.now(UTC) + timedelta(seconds=wait)).isoformat()

            status, output = await self._run(chosen, role, instructions, text, name, goes_on)
            if not told:
                break
            until = time.monotonic() + told[0]
            while (left := until - time.monotonic()) > 0:
                await asyncio.sleep(min(left, LOOK_AGAIN))
                async with study_reads(self.app_state, self.workspace_id) as db:
                    await self._allowed(db)
        return status, output

    async def _run(self, chosen, role: Role, instructions, text, name, goes_on):
        # a reader has no session and no plan, and a restart ends its turn on the record
        context = WorkspaceContext(
            app_state=self.app_state, workspace_id=self.workspace_id,
            study_id=self.workspace.project_id, kind="writing", user_id=self.user_id,
            role=str(role), model=chosen.name, scope=exposure.OPEN,
        )  # fmt: skip
        budget = budget_of(context)
        runtime = Runtime(
            model=chosen.model, tools=[],
            instructions="\n\n".join(x for x in (instructions, self.conditions) if x),
            record=StudyRecordPort(context), disclosure=context.disclosure, budget=budget,
            role=role, name=f"writing-{name}",
            model_settings=chosen.settings, goes_on=goes_on,
        )  # fmt: skip
        async with _calls(self.app_state):
            # asked once its turn has come: much may change while it waits in the line
            if await budget():
                raise APIError(402, "BUDGET_SPENT", "The project's budget is spent: raise it, then "
                               "ask for this again")  # fmt: skip
            async with study_reads(self.app_state, self.workspace_id) as db:
                await self._allowed(db)
                await self._package(db)
            return await review.ran(runtime, text)

    async def each(self, calls: Mapping[str, tuple[str, str, str]]) -> dict[str, str]:
        """The answers of several calls made at once, without the empty ones; one that fails ends
        the others."""
        try:
            async with asyncio.TaskGroup() as group:
                asked = {k: group.create_task(self.ask(*call)) for k, call in calls.items()}
        except ExceptionGroup as several:
            raise several.exceptions[0] from several
        return {k: said for k, t in asked.items() if (said := _clean(t.result()))}

    # ---- the outline

    async def outline(self) -> None:
        found, made = self.found, cardmod.cards(self.found)
        await self.step("facts", "Fact sheet",
                        f"{len(found['results'])} results, {len(found['papers'])} papers, "
                        f"{len(found['limitations'])} limitations, {len(found['figures'])} figures",
                        claims=found["claims"], unlinked=found["unlinked"])  # fmt: skip
        plan = _json(await self.ask(prompts.OUTLINE, self.material(made), "outline"))
        if plan is None:
            raise APIError(503, "AGENT_UNAVAILABLE", "The outline could not be read: start again")
        warrants = {k: str(v) for k, v in _table(plan.get("warrants")).items()}
        points = _table(plan.get("sections"))
        made = cardmod.with_warrants(made, warrants)
        there = [x["id"] for x in self.exhibits if not x["why_not"]]
        captions = {k: str(v) for k, v in _table(plan.get("exhibits")).items() if k in there}
        wrong = {f.section for f in checks.numbers(captions, facts.numbers(self.found))}
        line = (f"{sum(bool(c['warrant']) for c in made)} of {len(made)} claims have a warrant; "
                "waiting for you")  # fmt: skip
        outline = {
            "summary": "The outline waits for you.", "status": "waiting",
            "title": str(plan.get("title") or found.get("title") or "Untitled"),
            "thesis": str(plan.get("thesis") or ""),
            "sections": {name: _lines(points.get(name)) for name in prompts.SECTIONS},
            # one whose caption gives a number nobody measured keeps the title it has
            "exhibits": {k: "" if k in wrong else v for k, v in captions.items()},
            "cards": made, "aif": cardmod.aif(made), "package": self.job["package"],
        }  # fmt: skip
        async with study_writes(self.app_state, self.workspace_id) as db:
            await self._allowed(db)
            await self._package(db)
            await self._append(db, service.OUTLINE, outline)
            await self._ended(db, self._step("outline", "Outline", line))

    def material(self, made: list[Json]) -> str:
        return (f"Fact sheet:\n{facts.text(self.found)}\n\nToulmin cards:\n"
                f"{json.dumps(made, ensure_ascii=False, indent=1)}")  # fmt: skip

    # ---- the paper

    async def paper(self) -> None:
        begun, plan = time.monotonic(), self.state["outline"]
        material, title = self.material(plan["cards"]), plan["title"]
        self.captions = plan.get("exhibits") or {}
        titles = {x["id"]: x["title"] for x in self.exhibits}
        chosen = "\n".join(f"- {k}: {v or titles.get(k)}" for k, v in self.captions.items())
        points = "\n".join(f"{n}\n" + "\n".join(f"- {p}" for p in plan["sections"].get(n) or [])
                           for n in prompts.SECTIONS)  # fmt: skip
        planned = prompts.PLAN.format(
            thesis=plan.get("thesis") or "(none)",
            exhibits=chosen or "(none chosen)",
            sections=points,
        )
        sections: dict[str, str] = {}
        for group in prompts.ORDER:
            told = prompts.WRITTEN.format(sections="\n\n".join(
                f"## {n}\n\n{sections[n]}" for n in prompts.SECTIONS if n in sections))  # fmt: skip
            sections |= await self.each({
                # the material first, the same in every call: a provider reads it once
                name: (prompts.WRITER, "\n\n".join([
                    material, planned, *([told] if sections else []),
                    prompts.SECTION.format(name=name, purpose=prompts.PURPOSE[name])]),
                    f"section-{name.lower()}")
                for name in group
            })  # fmt: skip
        if empty := [n for n in prompts.SECTIONS if n not in sections]:
            raise APIError(503, "AGENT_UNAVAILABLE",
                           f"The model wrote nothing for {', '.join(empty)}")  # fmt: skip
        sections = {n: sections[n] for n in prompts.SECTIONS}
        await self.step("sections", "Sections",
                        f"{len(sections)} sections written, each from those before it",
                        words={n: len(s.split()) for n, s in sections.items()})  # fmt: skip

        read, before = await self.criticised(title, sections), dict(sections)
        named: dict[str, list[Json]] = {}
        for p in read["points"]:
            if (name := _section(p["section"], sections)) is not None:
                named.setdefault(name, []).append(p)
        sections |= (revised := await self.each({
            name: self.revision(name, title, sections, material,
                                [f"{p['problem']} Fix: {p['fix']}" for p in ps], "revise")
            for name, ps in named.items()
        }))  # fmt: skip
        await self.step("review", "Independent review",
                        f"{len(read['points'])} point(s); revised {len(revised)} section(s) once"
                        if read["state"] == "done" else read["limitation"])  # fmt: skip

        sections = await self.humanized(sections)
        await self.step("humanizer", "Humanizer", "removed the habits of machine prose")
        # after the passes that saw one section at a time, and say again what stands elsewhere.
        # Only what changes comes back: a whole paper said again outlasts a provider's patience
        said = render.sections_of(await self.ask(
            prompts.EDITOR, f"{material}\n\nThesis: {plan.get('thesis') or '(none)'}\n\n"
            f"{self.printed(title, sections)}", "editor"))  # fmt: skip
        made = {n: checks.edited(sections[n], s) for n, s in said.items() if n in sections}
        left = sum(n for _, n in made.values())
        joined = {n: s for n, (s, _) in made.items() if s and s != sections[n]}
        sections |= joined
        await self.step("editor", "Whole-paper read",
                        (f"joined the sections: {', '.join(joined)}" if joined
                         else "changed no section")
                        + (f"; {left} change(s) left out, their passage not found once" if left
                           else ""))  # fmt: skip

        every = list(sections)
        sections, failed, reading = await self.checked(title, sections, every, every, material)
        # the reviewer read a draft: what the paper says now is told apart from it
        changed = [n for n in sections if sections[n] != before[n]]
        await self.keep(sections, failed, {
            "title": title, "cards": plan["cards"], "exhibits": self.captions,
            "review": {**read, "changed_since": changed},
            "reading": reading,
            "minutes": round((time.monotonic() - begun) / 60, 1),
        })  # fmt: skip

    def revision(self, name: str, title: str, sections: dict[str, str], material: str,
                 points: list[str], why: str):  # fmt: skip
        listed = "\n".join(f"- {p}" for p in points)
        return (prompts.WRITER, f"{material}\n\n{render.markdown(title, sections, self.found)}\n\n"
                f"{prompts.REVISE.format(name=name, points=listed, purpose=prompts.PURPOSE[name])}",
                f"{why}-{name.lower()}")  # fmt: skip

    async def humanized(self, sections: dict[str, str]) -> dict[str, str]:
        done = await self.each({
            n: (f"{prompts.HUMANIZER}\nThe section is the {n}.", s, f"humanize-{n.lower()}")
            for n, s in sections.items()
        })  # fmt: skip
        return sections | done

    async def criticised(self, title: str, sections: dict[str, str]) -> Json:
        """The one review of the draft. Anything but a reviewer of another model whose answer was
        read is told as a limitation, never as a review."""
        read = await self._critic(
            prompts.REVIEWER, self._draft(title, sections), "review", self.job["job_id"],
            "points", ("section", "problem", "fix"),
        )  # fmt: skip
        read["limitation"] = {
            "done": None, "not_independent": NOT_INDEPENDENT,
            "failed": f"The independent review was not completed: {read['why']}.",
        }[read["state"]]  # fmt: skip
        await self.write(service.REVIEW, {
            "summary": f"The reviewer raised {len(read['points'])} point(s)."
            if read["state"] == "done" else f"No independent review: {read['why']}.", **read,
        })  # fmt: skip
        return read

    def _draft(self, title: str, sections: dict[str, str]) -> str:
        return f"Fact sheet:\n{facts.text(self.found)}\n\n{self.printed(title, sections)}"

    def printed(self, title: str, sections: dict[str, str]) -> str:
        """The paper with the exhibits it speaks of, as a reader will see them."""
        return render.markdown(title, sections, self.found, self.spoken_of(sections))

    def spoken_of(self, sections: dict[str, str]) -> list[Json]:
        return exhibits.spoken_of(sections, self.exhibits, self.captions)

    async def _critic(self, instructions: str, text: str, name: str, work: str, holds: str,
                      keys: tuple[str, ...]) -> Json:  # fmt: skip
        """What the independent model found: ``state``, ``why`` it is no answer where it is none,
        and the list ``holds``, each item with ``keys``. An item that does not say what is wrong is
        no answer; one that names no section, or no mend, is still told."""
        chosen = await critic_of(self.app_state, self.workspace_id)
        read: Json = {"state": "not_independent", "model": chosen.name, "why": chosen.why,
                      holds: []}  # fmt: skip
        if chosen.why is not None:
            return read

        async def perform() -> Json:
            status, said = await self._answered(
                chosen, Role.CRITIC, instructions, text, name, review.REVIEW_TIMEOUT_SECONDS / 2
            )
            given = (_json(said) or {}).get(holds) if status == "done" else None
            if not isinstance(given, list) or not all(
                isinstance(x, dict) and all(isinstance(x.get(k), str) and x[k].strip()
                                            for k in keys if k not in ("section", "fix"))
                for x in given
            ):  # fmt: skip
                why = "its answer could not be read" if status == "done" else status
                return {"state": "failed", "why": why}
            return {"state": "done", "why": None,
                    holds: [{k: str(x.get(k) or "") for k in keys} for x in given]}  # fmt: skip

        try:
            # a task of its own: a person's stop of the review never cuts off the writing
            read |= await asyncio.create_task(review.run(
                self.app_state, self.workspace_id, self.user_id, perform, by="code", work=work
            ))  # fmt: skip
        except asyncio.CancelledError:
            if asyncio.current_task().cancelling():
                raise
            read |= {"state": "failed", "why": "it was stopped"}
        except APIError as error:
            if error.code in ("RUN_FINISHED", "RUN_REPLACED", "BUDGET_SPENT", "HANDOFF_STALE",
                              "PERSONAL_COLUMN", "SOURCE_CHANGED", "NO_PACKAGE",
                              "PRODUCT_INTEGRITY"):  # fmt: skip
                raise
            read |= {"state": "failed", "why": error.message}
        return read

    async def misread(
        self, title: str, sections: dict[str, str], only: list[str], name: str = "read"
    ) -> tuple[Json, list]:
        """The sentences the independent model finds untrue to the package or to a condition of
        the approval, as the checks by code name theirs."""
        listed = "\n".join(f"- {c}" for c in self.approved_on) or "(none)"
        read = await self._critic(
            prompts.READER.format(conditions=listed, only=", ".join(only)),
            self._draft(title, sections), name,
            f"{self.job['job_id']}:{name}", "sentences", ("section", "sentence", "why"),
        )  # fmt: skip
        found = []
        for x in read.pop("sentences"):
            name = _section(x["section"], sections)
            at = {n: said for n, s in sections.items()
                  if (said := checks.standing(s, x["sentence"]))}  # fmt: skip
            # a section it did not name is the one that holds the sentence, where only one does
            name = name or (next(iter(at)) if len(at) == 1 else None)
            said = at.get(name) or x["sentence"]
            if name is None and (of := exhibits.holding(self.spoken_of(sections), x["sentence"])):
                shown, caption = of
                if caption and self.captions.get(shown["id"]):
                    # the title code gives it is true of it: the caption goes, and the fault too
                    self.captions = {**self.captions, shown["id"]: ""}
                    continue
                name, said = "an exhibit", shown["title"]
            if name is None or name not in sections or name in only:
                found.append(checks.Failure("reading", name or "the paper", said, x["why"]))
        # one fault of twenty rows of a table is one
        once = {(f.section, f.sentence): f for f in reversed(found) if f.section == "an exhibit"}
        return read, [f for f in found if f.section != "an exhibit"] + [*once.values()]

    async def checked(self, title: str, sections: dict[str, str], new: list[str],
                      unread: list[str], material: str):  # fmt: skip
        """The sections after one fix, in the ``new`` ones, of what code and the independent reader
        found wrong, what still fails, and how the reading of the ``unread`` ones ended. The reader
        reads what the fix changed again: a section that changed after its last reading is told."""
        values = facts.numbers(self.found)
        by_code = checks.run(sections, self.found, values)
        reading, read = await self.misread(title, sections, unread)
        failed = [*by_code, *read]
        reading["changed_since"] = []
        # asked for with the mends: a sentence that marks its source is checked against it alone
        asked = [f for f in checks.unmarked(sections, self.found) if f.section in new]
        was = {n: " ".join(s.split()) for n, s in sections.items()}
        if failed or asked:
            by: dict[str, list[checks.Failure]] = {}
            for f in [*failed, *asked]:
                if f.section in new:
                    by.setdefault(f.section, []).append(f)
            fixed = await self.each({
                name: (prompts.STYLE, material + "\n\n" + prompts.FIX.format(
                    name=name, failures="\n".join(
                        f"{i}. “{said}”: {'; '.join(why)}"
                        for i, (said, why) in enumerate(checks.quoted(fs), start=1)))
                    + f"\n\nThe section now:\n{sections[name]}",
                    f"fix-{name.lower()}")
                for name, fs in by.items()
            })  # fmt: skip
            mends = {n: checks.mended(sections[n], by[n], (_json(s) or {}).get("sentences"))
                     for n, s in fixed.items()}  # fmt: skip
            reading["changed_since"] = [
                n
                for n, s in mends.items()
                if facts.without_marks(s) != facts.without_marks(sections[n])
            ]
            sections = sections | mends
            failed = checks.run(sections, self.found, values) + [
                f
                for f in read  # one that was quoted from nowhere is told as it is
                if f.section not in sections
                or f.sentence in " ".join(sections[f.section].split())
                or f.sentence not in was[f.section]
            ]
            if (mended := reading["changed_since"]) and reading["state"] == "done":
                last, found = await self.misread(title, sections, mended, "reread")
                if last["state"] == "done":
                    reading["changed_since"] = []
                    again = (*mended, "an exhibit")
                    kept = [f for f in failed if f.check != "reading" or f.section not in again]
                    failed = list(dict.fromkeys([*kept, *found]))
        left = [f.as_dict() for f in failed]
        bare = len(checks.unmarked(sections, self.found))
        how = (f"{len(read)} misread the package or a condition" if reading["state"] == "done"
               else f"nobody read them against the package ({reading['why']})")  # fmt: skip
        await self.step("checks", "Checks", f"{len(by_code)} sentence(s) failed numbers, "
                        f"citations, conclusions or the level of the claim; {how}; "
                        f"{len(left)} still fail after one fix"
                        + (f"; {bare} give no source of their numbers" if bare else ""),
                        remaining=left)  # fmt: skip
        return sections, left, reading

    async def keep(self, sections: dict[str, str], failed: list[Json], more: Json) -> None:
        """The next version of the paper, with the package and the version it comes from."""
        before = self.state["paper"]
        same = before is not None and before["attempt_id"] == self.job["attempt_id"]
        ref = self.job["package"]
        based = [objects.ref(PACKAGE, ref["object_id"], ref["version"])]
        if same:
            based.append(objects.ref(service.PAPER, before["object_id"], before["version"]))
        words = sum(len(s.split()) for s in sections.values())
        async with study_writes(self.app_state, self.workspace_id) as db:
            await self._allowed(db)
            await self._package(db)
            row = await objects.create_object(
                db, await db.get(Workspace, self.workspace_id, with_for_update=True),
                object_kind=service.PAPER, status="committed", actor_kind="agent",
                actor_user_id=self.user_id, actor_label="writing",
                object_id=None if before is None else before["object_id"], based_on=based,
                data={**more, "sections": sections, "checks": failed, "package": ref,
                      "conditions": self.approved_on,
                      "attempt_id": self.job["attempt_id"],
                      "from_version": before["version"] if same else None},
                summary=f"Paper “{more['title']}”: {words} words.",
            )  # fmt: skip
            await self._ended(db, self._step("paper", "Paper",
                                             f"version {row.version}, {words} words"))  # fmt: skip

    # ---- the person's words

    async def revise(self) -> None:
        paper, section = self.state["paper"], self.job["section"]
        self.captions = paper.get("exhibits") or {}
        material = self.material(paper["cards"])
        sections = dict(paper["sections"])
        made = await self.each({section: self.revision(
            section, paper["title"], sections, material, [self.job["text"]],
            "feedback")})  # fmt: skip
        if not made:
            raise APIError(503, "AGENT_UNAVAILABLE", "The model wrote no text: ask again")
        sections |= made
        sections |= await self.humanized({section: sections[section]})
        await self.step("feedback", "Your feedback", f"{section} revised")
        # read alone, a section says nothing of the others: they are read too where nobody did
        had = paper["reading"]
        unread = (list(dict.fromkeys([section, *(had.get("changed_since") or [])]))
                  if had["state"] == "done" else list(sections))  # fmt: skip
        sections, failed, reading = await self.checked(
            paper["title"], sections, [section], unread, material
        )
        # what the reader still questioned stays until a reader read it again, or it is gone
        again = unread if reading["state"] == "done" else []
        failed += [f for f in paper["checks"] if f["check"] == "reading"
                   and f["section"] not in again and len(again) < len(sections)
                   and (f["section"] != section
                        or f["sentence"] in " ".join(sections[section].split()))]  # fmt: skip
        read = paper["review"]
        await self.keep(sections, failed, {
            "title": paper["title"], "cards": paper["cards"], "minutes": paper["minutes"],
            "exhibits": self.captions,
            "reading": reading,
            "review": {**read, "changed_since": [
                n for n in sections
                if n in read.get("changed_since", []) or sections[n] != paper["sections"][n]]},
        })  # fmt: skip


def _section(said: str, sections: Mapping[str, str]) -> str | None:
    """The section a reviewer means: "Results / H1" is Results."""
    said = said.lower()
    return next((n for n in sections if said.startswith(n.lower())), None) or next(
        (n for n in sections if n.lower() in said), None
    )


async def stands(app_state, db: AsyncSession, workspace: Workspace) -> Stand | None:
    """Who the paper waits for."""
    state = await service.state_of(db, workspace)
    if state["running"] is not None and state["running"]["work"] == host.MANUSCRIPT:
        paper = await host.view(app_state, db, workspace)
        if paper["question"] is not None:
            return Stand(
                "you", "answer what the paper asks you", next="the writing goes on",
                answer=[{"by": "screen", "workspace_id": str(workspace.id), "title": "Paper"}],
            )  # fmt: skip
        now = next((s["label"] for s in paper["steps"] if s["key"] == paper["step"]), None)
        return Stand("me", "I am writing the paper", why=now and f"The step now: {now}")
    if state["running"] is not None:
        now = state["steps"][-1]["title"] if state["steps"] else None
        return Stand("me", "I am writing the paper", why=now and f"The last step done: {now}")
    outline = state["outline"]
    if outline is not None and outline["status"] == "waiting" and state["failed"] is None:
        return Stand(
            "you", "read the outline and accept it or change it", next="the paper is written",
            answer=[{"by": "screen", "workspace_id": str(workspace.id), "title": "Outline"}],
        )  # fmt: skip
    return None
