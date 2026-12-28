"""One reader for each direction of a question Run opened with ``question_reading = each``: side by
side, each with its own conversation, on the assistant's model, with the assistant's own tools to
search, read and note, so the same code checks each passage and writes the same records. The
assistant gets what each noted, joins it and writes the questions.

A reader spends the project's budget like the assistant, each literature source keeps its own pace
for all of them, and it is cancelled with the assistant's turn."""

from __future__ import annotations

import asyncio
import dataclasses
import logging
from typing import Any

from logos_agent import (
    CellDisclosure,
    OpenDisclosure,
    Refused,
    Result,
    Role,
    Runtime,
    ToolSpec,
    cancelled_with_turn,
    tool,
)
from logos_agent.framing import frame, nonce_for
from logos_question import studies
from logos_question.objects import EvidenceFinding, SourceCard
from pydantic import BaseModel, Field

from management.workspace import review as reviews
from management.workspace import runs
from management.workspace.configuration import agent_model
from management.workspace.context import search_tool
from management.workspace.exposure import OPEN
from management.workspace.models import Workspace
from management.workspace.question import store
from management.workspace.question.agent import Stream, question_toolkit
from management.workspace.record import Actor, study_reads
from management.workspace.skill_context import skill_source
from management.workspace.turns import (
    INSTRUCTIONS_COMMON,
    StudyRecordPort,
    budget_of,
    read_input_tool,
)

logger = logging.getLogger(__name__)

#: the assistant's tools a reader works with: none asks the researcher or proposes anything
TOOLS = frozenset({"question_read_data", "question_search_literature", "question_read_papers",
                   "question_note_papers"})  # fmt: skip
INSTRUCTIONS = (
    f"You read the literature for one direction of a research study. {INSTRUCTIONS_COMMON} Other "
    "readers take the other directions beside you; the assistant who asked joins what all of you "
    "found and writes the questions. Work as the Skill literature-and-gaps says of searching and "
    "reading: look for what speaks for your direction and for what could overturn it, and read in "
    "full what could change it. Only what you note (question_note_papers), each passage word for "
    "word, reaches the study as evidence. The review is shared: a search shows the papers new to "
    "you, also when another reader found them; keep a paper that serves any of the directions, "
    "and set one aside only when it serves none. You ask nobody and propose no question. End with "
    "what the papers you noted say of your direction, where they disagree, what you looked for "
    "and did not find, and what you could not read."
)


class Direction(BaseModel):
    """One direction the study may take."""

    direction: str = Field(
        min_length=1,
        description="The question or the explanation to look into, in words that stand alone.",
    )
    known: str = Field(
        default="",
        description="What its reader starts from: what the data showed, papers by id, the words "
        "another field uses.",
    )


def toolkit(context) -> list[ToolSpec]:
    app_state, workspace_id = context.app_state, context.workspace_id
    code = nonce_for(None, str(workspace_id))

    async def read(
        given: Direction, asked: str, workspace: Workspace, told: str
    ) -> tuple[Stream, str, str]:
        """What the reader of ``given`` wrote, how it ended and what it said."""
        stream = Stream()
        try:
            chosen = await agent_model(app_state, workspace_id, Role.ASSISTANT)
            mine = dataclasses.replace(
                context, role=str(Role.READER), model=chosen.name, session_id=None, reading=None
            )
            actor = Actor("agent", context.user_id, f"{mine.role}:{mine.model}")
            runtime = Runtime(
                model=chosen.model,
                tools=[
                    *(t for t in question_toolkit(mine, stream) if t.name in TOOLS),
                    read_input_tool(mine),
                    search_tool(mine),
                ],
                instructions=told,
                record=StudyRecordPort(mine),
                disclosure=OpenDisclosure() if mine.scope == OPEN else CellDisclosure(),
                role=Role.READER,
                name="reader",
                model_settings=chosen.settings,
                budget=budget_of(mine),
                skills=await skill_source(app_state, workspace, actor),
            )
            cancelled_with_turn(runtime)
            status, said = await reviews.ran(
                runtime,
                f"{asked}\n\nYours: {given.direction}"
                + (f"\nStart from: {given.known}" if given.known.strip() else ""),
            )
        except Exception as error:  # noqa: BLE001 - one reader that fails never costs the others
            # the message of an exception may quote data: only its type is told
            logger.warning("the reader of a direction failed: %s", type(error).__name__)
            status, said = f"an error ({type(error).__name__})", ""
        return stream, status, said

    # current: the same directions asked again are read again, not answered from the last call
    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        title="Read each direction apart",
        current=True,
    )
    async def question_read_directions(directions: list[Direction]) -> Result:
        """Have each direction you are considering (a question, an explanation, a rival of it) read
        by a reader of its own, side by side: it searches, reads and notes papers as you would,
        and knows only what you give it. It takes some minutes. Returns for each direction the
        papers its reader noted, each result with its passage checked against the text, and what
        the reader said. Then join them: set what the directions' papers say of one thing side by
        side, say where they disagree and what would explain it (question_synthesize), and write
        the questions and the rival explanations from that. ``now``: another reader decided this
        paper the other way and that stands; judge it by the ``reason`` and the passages of both,
        and note it again if it should not. ``failed``: that
        direction was not read to its end; read it yourself or ask for it again, and else say in
        your answer that it was not read. ``proposals``: sources that wait for the researcher
        (question_approve_sources)."""
        if not directions:
            raise Refused("give at least one direction")
        async with study_reads(app_state, workspace_id) as db:
            workspace = await db.get(Workspace, workspace_id)
            conditions = runs.conditions_text(await runs.open_run(db, workspace_id))
        told = "\n\n".join(p for p in (INSTRUCTIONS, conditions) if p)
        asked = "The directions of the study:\n" + "\n".join(f"- {d.direction}" for d in directions)
        done = await asyncio.gather(*(read(d, asked, workspace, told) for d in directions))
        async with study_reads(app_state, workspace_id) as db:
            record = await store.load(db, workspace)
        papers, stands = studies.found(record), studies.statuses(record)
        # by id, not from the synthesis: that one leaves out the passages of a paper set aside since
        results = {f.id: f for f in record.items(EvidenceFinding)}
        cards = {c.id: c for c in record.items(SourceCard)}

        def noted(note: dict[str, Any]) -> dict[str, Any]:
            paper = papers[note["paper_id"]]
            other = studies.EXCLUDED if note["kept"] else studies.INCLUDED
            found = [results[i] for i in note.get("findings", []) if i in results]
            return {
                "id": paper.id, "title": frame(paper.title, code), "year": paper.year,
                "kept": note["kept"], "reason": frame(note["reason"], code),
                "read": note.get("read"), "card": note.get("card"),
                **({"now": other} if stands[paper.id] == other else {}),
                "findings": [
                    {**{k: getattr(r, k) for k in ("id", "claim", "direction", "population",
                                                   "measure", "effect", "uncertainty")},
                     "quote": frame(r.passage or cards[r.card].quote, code)}
                    for r in found
                ],
            }  # fmt: skip

        return Result({"directions": [
            {"direction": given.direction,
             **({} if status == "done" else {"failed": f"the reader ended with {status}"}),
             # the last note of a paper is the one its reader stands by
             "papers": [noted(n) for n in {n["paper_id"]: n for n in stream.notes}.values()],
             **({"proposals": stream.proposals} if stream.proposals else {}),
             "said": frame(said, code)}
            for given, (stream, status, said) in zip(directions, done, strict=True)
        ]})  # fmt: skip

    return [question_read_directions]
