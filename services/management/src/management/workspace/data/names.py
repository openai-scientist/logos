"""The one reading of column names. Before any model works on the project's data
(``exposure.may_see``, the explorers), names nobody has spoken of are read once, by the
assistant's model, and kept as detected (``record_reading``): a person confirms or changes them on
the dataset's page. No value is read here."""

from __future__ import annotations

import asyncio
import json
import logging
import weakref
from collections.abc import Iterable, Mapping
from typing import Any
from uuid import UUID

from logos_agent import OpenDisclosure, Refused, Result, Role, Runtime, tool
from logos_dataset.combine import SOURCE_COLUMN
from sqlalchemy import select

from management.core.errors import APIError
from management.datasets.personal_columns import (
    HOLDS_PERSONAL_DATA,
    Personal,
    columns_of,
    personal_of,
    record_reading,
)
from management.workspace import exposure
from management.workspace import review as reviews
from management.workspace.ask import noter
from management.workspace.configuration import agent_model
from management.workspace.data import service
from management.workspace.data.jobs import jobs_of
from management.workspace.models import Workspace
from management.workspace.record import Actor, study_reads, study_writes
from management.workspace.turns import (
    USAGE,
    StudyRecordPort,
    WorkspaceContext,
    book_usage,
    budget_of,
)

logger = logging.getLogger(__name__)

INSTRUCTIONS = (
    "A research team is about to work on a dataset. You see its column names, no value. "
    f"{HOLDS_PERSONAL_DATA} Call name_personal_columns once with the columns that do, "
    "written as they are given, or with an empty list. The researcher can change your answer."
)
TRIES = 2
_reading: weakref.WeakValueDictionary[UUID, asyncio.Lock] = weakref.WeakValueDictionary()


class _Booked:
    """The record of a reading no Workspace asked for: what it cost is still the project's."""

    def __init__(self, context: WorkspaceContext) -> None:
        self.context = context

    async def append(self, event: Mapping[str, Any]) -> None:
        if event["type"] == USAGE:
            async with study_writes(self.context.app_state) as db:
                await book_usage(db, self.context, event)


async def read(
    app_state, study_id: UUID, user_id: UUID, *, workspace: Workspace | None = None,
    versions: Iterable[UUID] = (),
) -> str:  # fmt: skip
    """Read the names nobody read in the data of the project, or in its ``versions`` alone.
    ``workspace``: the one that needs them, on whose record it is kept. What its assistant says to
    the researcher: what was hidden, or what stays unread and why; empty when nothing was unread."""
    versions = tuple(versions)
    if not await _unread(app_state, study_id, versions):
        return ""
    told: list[str] = []
    # two that need them at once read them once; another project does not wait for it
    async with _reading.setdefault(study_id, asyncio.Lock()):
        for source, personal in (await _unread(app_state, study_id, versions)).items():
            for _ in range(TRIES):
                try:
                    why = await _ask(
                        app_state, study_id, user_id, workspace, source, versions, personal.unread
                    )
                except Exception as error:  # noqa: BLE001 - the work goes on, and says what is hidden
                    logger.warning("the column names were not read: %s", type(error).__name__)
                    why = type(error).__name__
                    if isinstance(error, APIError) and error.code == "AI_SERVICE_BUSY":
                        break  # its client already waited and asked again; the person waits too
                if not why:
                    now = await _personal(app_state, study_id, source, versions)
                    known = (now.known or frozenset()) - {SOURCE_COLUMN}
                    told.append(
                        f"{len(now.hidden)} of {len(known)} columns are hidden from you "
                        "and from every computation as personal data, read from their names: "
                        f"{', '.join(sorted(now.hidden)) or 'none'}. Tell the researcher which. "
                        "One the study needs is theirs to open: Data asks them on a card "
                        "(data_open_columns)."
                    )
                    break
            if why:
                told.append(
                    f"The column names could not be read ({why}), so no value of these columns is "
                    f"shown to you or to any computation: {', '.join(sorted(personal.unread))}. "
                    "Tell the researcher so, and that they can say which hold personal data on "
                    "the dataset's page; the others are shown from then on."
                )
    return "\n".join(told)


async def _read_by(db, source: UUID | None, versions: tuple[UUID, ...]):
    """The dataset versions the data Workspace ``source`` reads now, or ``versions``."""
    if source is None:
        return await exposure.versions_named(db, map(str, versions))
    return await exposure.versions_now(db, source)


async def _personal(app_state, study_id: UUID, source, versions) -> Personal:
    async with study_reads(app_state, source) as db:
        return await personal_of(db, study_id, await _read_by(db, source, versions))


async def _unread(app_state, study_id: UUID, versions) -> dict[UUID | None, Personal]:
    """What holds a name nobody read: ``versions`` (None), or the data Workspaces."""
    sources: list[UUID | None] = [None]
    if not versions:
        async with study_reads(app_state) as db:
            sources = list(await db.scalars(
                select(Workspace.id).where(
                    Workspace.project_id == study_id, Workspace.kind == "data"
                )
            ))  # fmt: skip
    found = {s: await _personal(app_state, study_id, s, versions) for s in sources}
    return {s: personal for s, personal in found.items() if personal.unread}


async def _ask(app_state, study_id, user_id, workspace, source, versions, columns) -> str:
    """One try at the names ``columns``. Why nothing was said, or empty."""
    home = workspace.id if workspace is not None else None
    chosen = await agent_model(app_state, home, Role.ASSISTANT, study_id)
    context = WorkspaceContext(
        app_state=app_state, workspace_id=home, study_id=study_id,
        kind=workspace.kind if workspace is not None else "explore", user_id=user_id,
        role=str(Role.READER), model=chosen.name or "none",
    )  # fmt: skip
    said = False

    @tool(
        reads_outcome=False, changes_data=False, decision=False,
        title="Say which columns hold personal data",
    )  # fmt: skip
    async def name_personal_columns(personal: list[str]) -> Result:
        """The columns that hold personal data, read from their names; empty when none does."""
        nonlocal said
        await _keep(context, personal, source, versions)
        said = True
        return Result({"named": len(personal)})

    runtime = Runtime(
        model=chosen.model, tools=[name_personal_columns], instructions=INSTRUCTIONS,
        record=_Booked(context) if home is None else StudyRecordPort(context),
        disclosure=OpenDisclosure(), role=Role.READER,
        name="names", model_settings=chosen.settings, budget=budget_of(context),
    )  # fmt: skip
    status, _ = await reviews.ran(
        runtime, f"The columns: {json.dumps(sorted(columns), ensure_ascii=False)}"
    )
    return "" if said else f"the model ended with {status} and named nothing"


async def _keep(context, personal: list[str], source: UUID | None, versions) -> None:
    """The reading, written down, for what the Workspace ``source`` published too."""
    async with study_writes(context.app_state, source) as db:
        published = await exposure.versions_published(db, source) if source is not None else []
        held = [*await _read_by(db, source, versions), *published]
        known = {c for v in held for c in await columns_of(db, v)}
        if unknown := [c for c in personal if c not in known]:
            raise Refused(f"no column named {', '.join(unknown)} in the data as it was read")
        await record_reading(db, held, personal)
    if published:  # what the steps made of these columns is told by the recipe, not by name
        actor = Actor("agent", context.user_id, f"{context.role}:{context.model}")
        made = await jobs_of(context.app_state).run(
            context.app_state, source, service.concealed, actor
        )
        async with study_writes(context.app_state, source) as db:
            await record_reading(db, published, made)
    if context.workspace_id is None:
        return
    now = await _personal(context.app_state, context.study_id, source, versions)
    hidden = sorted(now.hidden)
    said = f"{', '.join(hidden)} hold personal data" if hidden else "no column holds personal data"
    await noter(context)(
        "personal.named",
        f"The agent settled: {said}, read from the column names; you may change it.",
        by=f"agent:{context.role}", columns=hidden,
    )  # fmt: skip
