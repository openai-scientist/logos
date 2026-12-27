"""How the Writing Workspace writes a paper from a research package, fast and few rules.

1. Code reads the package into a fact sheet and Toulmin cards (seconds).
2. One call plans the argument: the warrant of each card, the title, the points of each section.
   The outline waits for the researcher (``writing.outline``, status ``waiting``).
3. Once accepted, every section is written at once, one call each, in parallel.
4. One call reads the whole draft and joins it (repetition, terms, links between sections).
5. The critic's model reviews the paper once (at most five points); the sections it names are
   revised once, in parallel.
6. A humanizer pass rewrites each section, in parallel, keeping every fact.
7. Code checks numbers, citations, conclusions and the level of the claim; the sentences that
   fail are rewritten once, and what still fails is shown with the paper.
8. The paper is rendered to Markdown and LaTeX (tectonic compiles the PDF).

Each automatic loop runs a fixed number of times; only the researcher's own feedback has none.
Every step is recorded as it ends, so the screen shows the work as it happens."""

from __future__ import annotations

import asyncio
import base64
import json
import re
import time
from typing import Any
from uuid import UUID

from logos_agent import CellDisclosure, Mode, Role, Runtime
from logos_paper import cards as cardmod
from logos_paper import checks, facts, prompts, render

from management.core.errors import APIError
from management.workspace import objects
from management.workspace.configuration import agent_model, critic_of
from management.workspace.models import Workspace
from management.workspace.record import append_record, study_reads, study_writes
from management.workspace.turns import StudyRecordPort, WorkspaceContext, budget_of
from management.workspace.writing import service

Json = dict[str, Any]


def writing_jobs(app_state) -> dict[str, Any]:
    found = getattr(app_state, "writing_jobs", None)
    if found is None:
        found = app_state.writing_jobs = {}
    return found


async def settle(app_state) -> None:
    """Wait for every paper being written in this process (tests)."""
    while writing_jobs(app_state):
        await asyncio.gather(*list(writing_jobs(app_state).values()), return_exceptions=True)


def _launch(app_state, workspace: Workspace, work) -> None:
    jobs = writing_jobs(app_state)
    key = str(workspace.id)
    if key in jobs:
        raise APIError(409, "WRITING_RUNNING", "The paper is being written: wait for this step")
    task = asyncio.create_task(work)
    jobs[key] = task
    task.add_done_callback(lambda _: jobs.pop(key, None))


# ---- the model and the record -------------------------------------------------------------------


async def _ask(
    app_state, workspace: Workspace, user_id: UUID, *, critic: bool, instructions: str, text: str,
    name: str,
) -> str:  # fmt: skip
    """One call of the writer's model (or the critic's), recorded in the Workspace's record."""
    if critic:
        found = await critic_of(app_state, workspace.id)
        if found.model is None:
            raise APIError(503, "CRITIC_UNAVAILABLE", "No reviewer model is configured")
        model, settings, label, role = found.model, found.settings, found.name, Role.CRITIC
    else:
        agent = await agent_model(app_state, workspace.id, Role.ASSISTANT)
        model, settings, label, role = agent.model, agent.settings, agent.name, Role.ASSISTANT
    context = WorkspaceContext(
        app_state=app_state, workspace_id=workspace.id, study_id=workspace.project_id,
        kind="writing", user_id=user_id, role=str(role), model=label or "none",
    )  # fmt: skip
    runtime = Runtime(
        model=model, tools=[], instructions=instructions, record=StudyRecordPort(context),
        budget=budget_of(context), disclosure=CellDisclosure(), mode=Mode.TOGETHER, role=role,
        blind=critic, name=f"writing-{name}", model_settings=settings,
    )  # fmt: skip
    out = await runtime.run(text)
    if out is None or out.status != "done":
        raise APIError(503, "AGENT_UNAVAILABLE", "The model did not answer to the end: try again")
    return (out.output or "").strip()


async def _record(app_state, workspace: Workspace, user_id: UUID, kind: str, payload: Json) -> None:
    async with study_writes(app_state, workspace.id) as writes:
        await append_record(
            writes, workspace.id, kind=kind, payload=payload, actor_kind="platform",
            actor_user_id=user_id, actor_label="platform:writing",
        )  # fmt: skip


async def _step(app_state, workspace, user_id, step: str, title: str, line: str, started: float,
                **detail: Any) -> None:  # fmt: skip
    await _record(app_state, workspace, user_id, service.STEP, {
        "summary": f"{title}: {line}", "step": step, "title": title, "line": line,
        "ms": int((time.monotonic() - started) * 1000), **detail,
    })  # fmt: skip


def _json(text: str) -> Json:
    """The JSON object a model returned, inside a fence or not; empty when there is none."""
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return {}
    try:
        found = json.loads(m.group(0))
    except json.JSONDecodeError:
        return {}
    return found if isinstance(found, dict) else {}


def _clean(text: str) -> str:
    """A section's text without a heading the model added."""
    lines = text.strip().splitlines()
    while lines and re.match(r"^#{1,3}\s", lines[0]):
        lines = lines[1:]
    return "\n".join(lines).strip()


def _material(found: Json, made: list[Json]) -> str:
    return ("Fact sheet:\n" + facts.text(found) + "\n\nToulmin cards:\n"
            + json.dumps(made, ensure_ascii=False, indent=1))  # fmt: skip


# ---- phase 1: the outline ---------------------------------------------------------------------


async def start(app_state, workspace: Workspace, user_id: UUID) -> None:
    async with study_reads(app_state, workspace.id) as db:
        package = await service.package_of(db, workspace)
    if package is None:
        raise APIError(409, "NO_PACKAGE", "Accept a research package from Execution first")
    await _record(app_state, workspace, user_id, service.STARTED, {
        "summary": f"Writing a paper from the package “{package['title']}”.",
        "package": {k: package[k] for k in ("object_id", "version", "title", "sha256")},
        "at": time.time(),
    })  # fmt: skip
    _launch(
        app_state,
        workspace,
        _guarded(app_state, workspace, user_id, _outline(app_state, workspace, user_id, package)),
    )


async def _guarded(app_state, workspace, user_id, work) -> None:
    try:
        await work
    except Exception as error:  # noqa: BLE001 - recorded, the screen offers a new attempt
        message = error.message if isinstance(error, APIError) else type(error).__name__
        await _record(app_state, workspace, user_id, service.FAILED,
                      {"summary": "The writing stopped.", "message": message})  # fmt: skip


async def _outline(app_state, workspace, user_id, package: Json) -> None:
    t = time.monotonic()
    found = facts.sheet(package["contents"])
    made = cardmod.cards(found)
    await _step(app_state, workspace, user_id, "facts", "Fact sheet",
                f"{len(found['results'])} results, {len(found['papers'])} papers, "
                f"{len(found['limitations'])} limitations, {len(found['figures'])} figures", t,
                claims=found["claims"])  # fmt: skip
    t = time.monotonic()
    await _step(app_state, workspace, user_id, "cards", "Toulmin cards",
                f"{len(made)} claims, each with its grounds, qualifier and rebuttals", t,
                cards=made)  # fmt: skip
    t = time.monotonic()
    raw = await _ask(app_state, workspace, user_id, critic=False, instructions=prompts.OUTLINE,
                     text=_material(found, made), name="outline")  # fmt: skip
    plan = _json(raw)
    warrants = {k: str(v) for k, v in (plan.get("warrants") or {}).items()}
    sections = {name: [str(x) for x in (plan.get("sections") or {}).get(name) or []]
                for name in prompts.SECTIONS}  # fmt: skip
    made = cardmod.with_warrants(made, warrants)
    title = str(plan.get("title") or found.get("title") or "Untitled")
    await _record(app_state, workspace, user_id, service.OUTLINE, {
        "summary": "The outline waits for the researcher.", "status": "waiting", "title": title,
        "sections": sections, "cards": made, "aif": cardmod.aif(made),
    })  # fmt: skip
    points = sum(len(v) for v in sections.values())
    line = f"title and {points} points; a warrant for {len(warrants)} of {len(made)} claims"
    await _step(app_state, workspace, user_id, "outline", "Outline",
                f"{line}; waiting for the researcher", t)  # fmt: skip


# ---- phase 2: the paper -----------------------------------------------------------------------


async def accept(app_state, workspace: Workspace, user_id: UUID, edits: Json) -> None:
    async with study_reads(app_state, workspace.id) as db:
        state = await service.state_of(db, workspace)
        package = await service.package_of(db, workspace)
    outline = state["outline"]
    if outline is None or outline.get("status") != "waiting" or package is None:
        raise APIError(409, "NO_OUTLINE", "There is no outline waiting for you")
    accepted = {**outline, "status": "accepted",
                "summary": "The researcher accepted the outline."}  # fmt: skip
    if edits.get("title"):
        accepted["title"] = str(edits["title"])
    for card in accepted["cards"]:
        if (edits.get("warrants") or {}).get(card["id"]):
            card["warrant"] = str(edits["warrants"][card["id"]])
    for name, points in (edits.get("sections") or {}).items():
        if name in prompts.SECTIONS:
            accepted["sections"][name] = [str(p) for p in points]
    accepted["aif"] = cardmod.aif(accepted["cards"])
    await _record(app_state, workspace, user_id, service.OUTLINE, accepted)
    _launch(
        app_state,
        workspace,
        _guarded(
            app_state, workspace, user_id, _paper(app_state, workspace, user_id, package, accepted)
        ),
    )


async def _paper(app_state, workspace, user_id, package: Json, outline: Json) -> None:
    begun = time.monotonic()
    found = facts.sheet(package["contents"])
    values = facts.numbers(found)
    material = _material(found, outline["cards"])
    ask = _asker(app_state, workspace, user_id)

    t = time.monotonic()
    drafts = await asyncio.gather(*[
        ask(prompts.STYLE, prompts.SECTION.format(
            name=name, points="\n".join(f"- {p}" for p in outline["sections"].get(name) or []),
            purpose=prompts.PURPOSE[name]) + "\n\n" + material, f"section-{name.lower()}")
        for name in prompts.SECTIONS
    ])  # fmt: skip
    sections = {n: _clean(d) for n, d in zip(prompts.SECTIONS, drafts, strict=True)}
    await _step(app_state, workspace, user_id, "sections", "Sections",
                f"{len(sections)} sections written at once, "
                f"{sum(len(s.split()) for s in sections.values())} words", t,
                words={n: len(s.split()) for n, s in sections.items()})  # fmt: skip

    t = time.monotonic()
    joined = await ask(prompts.EDITOR, render.markdown(outline["title"], sections, found)
                       + "\n\n" + material, "editor")  # fmt: skip
    edited = render.sections_of(joined)
    sections = {n: _clean(edited.get(n) or sections[n]) for n in prompts.SECTIONS}
    await _step(app_state, workspace, user_id, "editor", "Whole-paper read",
                "joined the sections, removed what was said twice", t)  # fmt: skip

    t = time.monotonic()
    raw = await ask(prompts.REVIEWER, render.markdown(outline["title"], sections, found)
                    + "\n\nFact sheet:\n" + facts.text(found), "review", critic=True)  # fmt: skip
    points = [p for p in (_json(raw).get("points") or []) if isinstance(p, dict)][:5]
    await _record(
        app_state,
        workspace,
        user_id,
        service.REVIEW,
        {"summary": f"The reviewer raised {len(points)} point(s).", "points": points},
    )
    named = {}
    for p in points:
        said = str(p.get("section") or "").lower()
        # a reviewer may write "Results / H1": the section is the one its words start with
        name = next((n for n in sections if said.startswith(n.lower())), None) or next(
            (n for n in sections if n.lower() in said), None
        )
        if name in sections:
            named.setdefault(name, []).append(p)
    if named:
        revised = await asyncio.gather(*[
            ask(prompts.STYLE, prompts.REVISE.format(
                name=name, points="\n".join(f"- {p.get('problem')} Fix: {p.get('fix')}"
                                            for p in ps))
                + "\n\nThe section now:\n" + sections[name] + "\n\n" + material,
                f"revise-{name.lower()}")
            for name, ps in named.items()
        ])  # fmt: skip
        for name, text in zip(named, revised, strict=True):
            sections[name] = _clean(text) or sections[name]
    await _step(app_state, workspace, user_id, "review", "Independent review",
                f"{len(points)} point(s); revised {len(named)} section(s) once", t,
                points=points)  # fmt: skip

    t = time.monotonic()
    human = await asyncio.gather(*[
        ask(prompts.HUMANIZER, f"Section: {name}\n\n{text}", f"humanize-{name.lower()}")
        for name, text in sections.items()
    ])  # fmt: skip
    sections = {n: _clean(h) or sections[n] for n, h in zip(sections, human, strict=True)}
    await _step(app_state, workspace, user_id, "humanizer", "Humanizer",
                "removed the habits of machine prose, every fact kept", t)  # fmt: skip

    t = time.monotonic()
    failed = checks.run(sections, found, values)
    first = len(failed)
    if failed:
        by_section: dict[str, list[checks.Failure]] = {}
        for f in failed:
            by_section.setdefault(f.section, []).append(f)
        fixed = await asyncio.gather(*[
            ask(prompts.STYLE, prompts.FIX.format(
                name=name, failures="\n".join(f"- “{f.sentence}”: {f.why}" for f in fs))
                + "\n\nThe section now:\n" + sections[name] + "\n\n" + material,
                f"fix-{name.lower()}")
            for name, fs in by_section.items() if name in sections
        ])  # fmt: skip
        for name, text in zip([n for n in by_section if n in sections], fixed, strict=True):
            sections[name] = _clean(text) or sections[name]
        failed = checks.run(sections, found, values)
    await _step(app_state, workspace, user_id, "checks", "Checks by code",
                f"{first} sentence(s) failed numbers, citations, conclusions or claim level; "
                f"{len(failed)} still fail after one fix", t,
                remaining=[f.as_dict() for f in failed])  # fmt: skip

    t = time.monotonic()
    figures = [
        {"id": f["id"], "file": f["file"], "title": f["title"]}
        for f in found["figures"]
        if f["file"] in package["figures"] and f.get("key") in ("effect", "robustness", "configs")
    ] or [
        {"id": f["id"], "file": f["file"], "title": f["title"]}
        for f in found["figures"]
        if f["file"] in package["figures"]
    ][:2]
    md = render.markdown(outline["title"], sections, found)
    tex = render.latex(outline["title"], sections, found, figures)
    pdf, errors = await asyncio.to_thread(
        service.compile_pdf, tex, {f["file"]: package["figures"][f["file"]] for f in figures}
    )
    minutes = round((time.monotonic() - begun) / 60, 1)
    async with study_writes(app_state, workspace.id) as writes:
        held = await writes.get(Workspace, workspace.id)
        state = await service.state_of(writes, held)
        await objects.create_object(
            writes, held, object_kind=service.PAPER, status="committed", actor_kind="agent",
            actor_user_id=user_id, actor_label="writing",
            object_id=(state["paper"] or {}).get("object_id"),
            data={"title": outline["title"], "sections": sections, "markdown": md, "latex": tex,
                  "figures": figures, "checks": [f.as_dict() for f in failed],
                  "review": points, "aif": outline["aif"], "minutes": minutes,
                  "pdf": None if pdf is None else base64.b64encode(pdf).decode(),
                  "pdf_errors": errors,
                  "package": {"object_id": package["object_id"], "version": package["version"]}},
            summary=f"Paper “{outline['title']}”: {sum(len(s.split()) for s in sections.values())}"
            f" words in {minutes} min.",
        )  # fmt: skip
    await _step(app_state, workspace, user_id, "paper", "Paper",
                f"rendered{' and compiled to PDF' if pdf else ''} in {minutes} min in all", t,
                pdf=pdf is not None, errors=errors)  # fmt: skip


def _asker(app_state, workspace, user_id):
    async def ask(instructions: str, text: str, name: str, *, critic: bool = False) -> str:
        return await _ask(app_state, workspace, user_id, critic=critic, instructions=instructions,
                          text=text, name=name)  # fmt: skip

    return ask


# ---- the researcher's feedback ------------------------------------------------------------------


async def feedback(app_state, workspace: Workspace, user_id: UUID, section: str, text: str) -> None:
    async with study_reads(app_state, workspace.id) as db:
        state = await service.state_of(db, workspace)
        package = await service.package_of(db, workspace)
    paper = state["paper"]
    if paper is None or package is None:
        raise APIError(409, "NO_PAPER", "There is no paper yet")
    if section not in paper["sections"]:
        raise APIError(422, "NO_SECTION", f"The paper has no section {section}")
    _launch(app_state, workspace, _guarded(app_state, workspace, user_id, _revise(
        app_state, workspace, user_id, package, paper, section, text)))  # fmt: skip


async def _revise(app_state, workspace, user_id, package, paper, section, text) -> None:
    t = time.monotonic()
    found = facts.sheet(package["contents"])
    values = facts.numbers(found)
    ask = _asker(app_state, workspace, user_id)
    material = _material(found, [])
    sections = dict(paper["sections"])
    new = await ask(prompts.STYLE, prompts.REVISE.format(name=section, points=f"- {text}")
                    + "\n\nThe section now:\n" + sections[section] + "\n\n" + material,
                    f"feedback-{section.lower()}")  # fmt: skip
    new = await ask(prompts.HUMANIZER, f"Section: {section}\n\n{_clean(new)}",
                    f"humanize-{section.lower()}")  # fmt: skip
    sections[section] = _clean(new) or sections[section]
    failed = checks.run(sections, found, values)
    md = render.markdown(paper["title"], sections, found)
    tex = render.latex(paper["title"], sections, found, paper["figures"])
    pdf, errors = await asyncio.to_thread(
        service.compile_pdf, tex, {f["file"]: package["figures"][f["file"]]
                                   for f in paper["figures"] if f["file"] in package["figures"]}
    )  # fmt: skip
    async with study_writes(app_state, workspace.id) as writes:
        held = await writes.get(Workspace, workspace.id)
        await objects.create_object(
            writes, held, object_kind=service.PAPER, status="committed", actor_kind="agent",
            actor_user_id=user_id, actor_label="writing", object_id=paper["object_id"],
            data={**{k: v for k, v in paper.items() if k not in ("object_id", "version")},
                  "sections": sections, "markdown": md, "latex": tex,
                  "checks": [f.as_dict() for f in failed],
                  "pdf": None if pdf is None else base64.b64encode(pdf).decode(),
                  "pdf_errors": errors},
            summary=f"{section} revised on the researcher's feedback.",
        )  # fmt: skip
    await _step(app_state, workspace, user_id, "feedback", "Your feedback",
                f"{section} revised and checked again", t)  # fmt: skip
