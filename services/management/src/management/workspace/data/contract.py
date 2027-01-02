"""The data contract: what must be true of every value of each column if the file were right.

The errors a raw table can have are without number, so nobody looks for each: what a true value
keeps to is short, and code counts the rows that break it (``recheck.breaks``), whichever error
broke them. The assistant's model writes it in a call of its own, from the documents, the
person's own words and how each column lies, when the findings are first read and again when the
person or a document said more: left to the assistant among its other work, it was hardly written.
What breaks it is a finding like any other; no value is changed here."""

from __future__ import annotations

import json
import logging
from hashlib import sha256
from typing import Annotated, Any

from logos_agent import OpenDisclosure, Result, Role, Runtime, tool
from logos_data.objects import Document
from logos_dataset.quotes import quoted
from pydantic import BaseModel, Field
from sqlalchemy import select

from management.workspace import review as reviews
from management.workspace.ask import noter
from management.workspace.configuration import agent_model
from management.workspace.data import service
from management.workspace.data.jobs import KNOWN, jobs_of
from management.workspace.models import StudyRecord, Workspace
from management.workspace.record import SEAL_DECIDED, Actor, study_reads
from management.workspace.settled import person_said
from management.workspace.turns import StudyRecordPort, WorkspaceContext, budget_of

logger = logging.getLogger(__name__)

WRITTEN = "contract.written"
LEVELS, DOCUMENT = 20, 30_000  # the values shown of a column; the characters read of a document

INSTRUCTIONS = (
    "You write the data contract of a table: for each column, what must be true of every cell if "
    "the file were right. You see the documents, the words of the person who has the file and how "
    "each column lies in the file as it is, which may hold errors. Do not describe the file: say "
    "what is right by what the column means, so that a value the meaning forbids stands out even "
    "when the file holds it. Give every column of which something can be said, the outcome too, "
    "in one call of write_contract. Where you wrote one before, give only the columns that what "
    "was said since changes, each whole."
)


class Spelling(BaseModel):
    written: str
    means: Annotated[str, Field(description="The value of the column it is a slip for.")]


class Rule(BaseModel):
    """What holds for one column."""

    column: str
    low: Annotated[
        float | None,
        Field(
            description="The least a right value could ever be by its meaning; a rare real value "
            "must pass. Where 0 cannot be, the least amount above it. Limits the person or a "
            "document gives are these, also when given as "
            "about: what passes them is looked at, not removed. Give both for every number whose "
            "meaning has them, from what you know of the measure too: an age, a share, a grade or "
            "an index on its scale, a count, a physical size. The widest such limits say more than "
            "none. Never the file's own smallest or largest value."
        ),
    ] = None
    high: float | None = None
    written: Annotated[
        str | None,
        Field(description="Of a code, an id, a date or time kept as text: a regular expression "
              "every right value fits whole, its possible years too."),
    ] = None  # fmt: skip
    follows: Annotated[
        str | None,
        Field(description="A column whose value fixes this one: the city of a postcode."),
    ] = None
    missing: Annotated[
        list[str],
        Field(description="The values that stand for not known: codes such as 999, a 0 where 0 "
              "cannot be, words in any language. Of the outcome, whose values you do not see, "
              "give limits that leave such a 0 or code outside."),
    ] = []  # fmt: skip
    spellings: list[Spelling] = []
    said_wrong: Annotated[
        str,
        Field(description="Where the person or a document says that some values of this column are "
              "wrong, or in another unit, and nothing in the file tells which: their own words "
              "for it, copied. Empty where nobody says it: never what you suspect."),
    ] = ""  # fmt: skip
    why: Annotated[str, Field(description="What says so: the document, the person, or what the "
                              "column measures.")]  # fmt: skip


async def _said(context) -> tuple[str, list[dict[str, Any]], bool]:
    """The person's words, what was written before, and whether the seal is decided."""
    async with study_reads(context.app_state, context.workspace_id) as db:
        workspace = await db.get(Workspace, context.workspace_id)
        words = await person_said(db, workspace, own=True)
        rows = list(await db.scalars(
            select(StudyRecord)
            .where(StudyRecord.workspace_id == context.workspace_id,
                   StudyRecord.kind.in_((WRITTEN, SEAL_DECIDED)))
            .order_by(StudyRecord.seq)
        ))  # fmt: skip
    text = "\n".join(
        f"- {x['question']} -> {x['text']}" if x.get("question") else f"- {x['text']}"
        for x in words
    )
    before = [r.payload for r in rows if r.kind == WRITTEN]
    return text, before, any(r.kind == SEAL_DECIDED for r in rows)


def _read(record, document: Document) -> str:
    """The first ``DOCUMENT`` characters of a document, its pages one after another."""
    text, at = "", 0
    while at < min(len(document.text), DOCUMENT):
        page = service.read_document(record, document.sha256, at, 0)
        text, at = text + page["text"], page["end"]
    return text


def _material(record) -> tuple[str, str]:
    """The documents and how the columns lie, as the model may see them; what they rest on."""
    shown = service.columns_view(record, LEVELS, 0)
    fewest = service.cleaning(record).p.min_cell
    for column in shown["columns"]:  # a value of a few rows could be a person: never named
        for held, name in ((column, "levels"), (column.get("words_among_its_numbers"), "words")):
            if held and name in held:
                held[name] = [x for x in held[name] if x["n"] >= fewest]
    text = "\n\n".join(f"DOCUMENT {d.name}:\n{_read(record, d)}" for d in record.items(Document))
    lie = json.dumps([c for c in shown["columns"] if not c.get("personal")], ensure_ascii=False)
    return f"{text}\n\nTHE COLUMNS ({shown['n_rows']} rows):\n{lie}", text


async def write(context) -> str:
    """Have the contract written where what it rests on is new. Why it could not be; else empty."""
    try:
        return await _write(context)
    except KNOWN as error:  # what the outcome's rule breaks, in words the assistant can act on
        return str(error)
    except Exception as error:  # noqa: BLE001 - the findings are read all the same
        logger.warning("the data contract was not written: %s", type(error).__name__)
        return type(error).__name__


async def _write(context) -> str:
    actor = Actor("agent", context.user_id, f"{context.role}:{context.model}")
    by = f"agent:{context.role}"

    async def run(work) -> Any:
        return await jobs_of(context.app_state).run(
            context.app_state, context.workspace_id, work, actor, size=0
        )

    async def hold(rule: Rule) -> None:
        await run(lambda r: service.hold(r, rule.model_dump(), by))

    material, rests = await run(_material)
    said, before, sealed = await _said(context)
    work = await run(service.cleaning)
    table, outcome = work.version.id, work.outcome
    held = {x["column"]: x for b in before for x in b["rules"]}
    key = sha256(f"{table}\n{outcome}\n{rests}\n{said}".encode()).hexdigest()
    if not before or before[-1]["rests_on"] != key:
        kept: dict[str, dict[str, Any]] = {}

        @tool(reads_outcome=False, changes_data=False, decision=False,
              title="Write the data contract")  # fmt: skip
        async def write_contract(columns: list[Rule]) -> Result:
            """What must hold for each column, all in one call."""
            refused = {}
            for rule in columns:
                if rule.said_wrong and not quoted(rule.said_wrong, f"{said}\n{rests}"):
                    refused[rule.column] = "its said_wrong is left out: it must copy their words"
                    rule.said_wrong = ""
                try:
                    if rule.column != outcome:  # its rows are read once the seal is decided
                        await hold(rule)
                    kept[rule.column] = rule.model_dump()
                except KNOWN as error:
                    refused[rule.column] = str(error)
            return Result({"written": len(kept), **({"refused": refused} if refused else {})},
                          words=[*refused, *refused.values()])  # fmt: skip

        async with study_reads(context.app_state, context.workspace_id) as db:
            study = (await db.get(Workspace, context.workspace_id)).project_id
        chosen = await agent_model(context.app_state, context.workspace_id, Role.ASSISTANT, study)
        mine = WorkspaceContext(
            app_state=context.app_state, workspace_id=context.workspace_id, study_id=study,
            kind=context.kind, user_id=context.user_id, role=str(Role.READER),
            model=chosen.name or "none",
        )  # fmt: skip
        status, _ = await reviews.ran(
            Runtime(
                model=chosen.model, tools=[write_contract], instructions=INSTRUCTIONS,
                record=StudyRecordPort(mine), disclosure=OpenDisclosure(), role=Role.READER,
                name="contract", model_settings=chosen.settings, budget=budget_of(mine),
            ),
            f"THE PERSON:\n{said}\n\nTHE OUTCOME: {outcome}\n\n{material}"
            + (f"\n\nYOU WROTE BEFORE:\n{json.dumps(list(held.values()), ensure_ascii=False)}\n"
               "Read each limit against the person's words since: where they say that a right "
               "value can lie a little past it, give the column again with a limit that holds "
               "such a value and still leaves the far ones outside." if held else ""),
        )  # fmt: skip
        if not kept and (status != "done" or not before):  # asked again at the next reading
            return f"the model ended with {status} and wrote nothing"
        held |= kept
        await noter(mine)(
            WRITTEN, f"What must hold was written for {len(kept)} columns; code counts what "
            "breaks it.", rests_on=key, rules=list(kept.values()),
        )  # fmt: skip
    if sealed and outcome in held:
        await hold(Rule(**held[outcome]))
    return ""
