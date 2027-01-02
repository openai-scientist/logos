"""The locked plan run again on the tables the other reasonable cleanings make.

It starts only once a design's main number is frozen (``State.cleanings_needed``) and reads that
again from the record before anything else: the choices are those the data stage left open when it
published the table, the plan is the locked one, and nothing here can go back to either. Each table
is made by code from the version's parent and the recipe on record, every row in the part the seal
put it in (``multiverse.rebuilt``); a table that gives the published one back exactly is what shows
the others are made right. The harness, the scorer, the run function and the plan are those of the
main run, so whatever learns from the data learns inside the same splits.

It writes one record, a run named ``cleanings.CLEANINGS``, that holds the comparison
(``logos_execution.cleanings``) and what names each table: its hash, its recipe's hash and the ids
of the steps. It blocks nothing: a comparison that could not be made says why."""

from __future__ import annotations

import asyncio
import itertools
import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from time import monotonic
from typing import Any
from uuid import UUID

import numpy as np
import pandas as pd
from fastapi.concurrency import run_in_threadpool
from logos_data.objects import Finding, Step
from logos_data.params import params_of
from logos_dataset import multiverse
from logos_dataset.explain import names
from logos_dataset.layers import frame_sha256
from logos_dataset.rebuild import recipe_sha256, table_from_bytes
from logos_dataset.recheck import marked
from logos_dataset.steps import StepRefused
from logos_design import check
from logos_design.model import Protocol
from logos_design.standard import standard_of
from logos_execution import doubts
from logos_execution.cleanings import CLEANINGS, Way, compare, counted, usable
from logos_execution.plan import Part, run_plan
from logos_execution.results import Result, read
from sqlalchemy import select

from management.datasets.models import SEALED_POSITIONS, DatasetVersion
from management.workspace import objects, plain
from management.workspace.data import lifecycle
from management.workspace.data.code import sandboxed
from management.workspace.data.tables import ParentUnreadable, line_table
from management.workspace.execution import service
from management.workspace.models import StudyRecord, Workspace
from management.workspace.opened import mask_of
from management.workspace.record import Actor, study_reads
from management.workspace.results import reading

logger = logging.getLogger("management.workspace.execution")

#: how many tables one comparison runs at once: it leaves slots to the runs of other studies
AT_ONCE = 2


class NotCompared(Exception):  # noqa: N818 - a reason, not an error
    """Why no other cleaning can be set beside the main number, in words for a reader."""


@dataclass
class Open:
    """What the data stage left open when it published the version, and what remakes its table."""

    parent: pd.DataFrame
    steps: list[Step]
    choices: list[dict[str, Any]]
    outcomes: list[str]
    #: the rows of ``parent`` the seal keeps aside; None with no seal
    kept_apart: np.ndarray | None
    cap: int
    #: the findings nobody settled or mended, and how few of their rows are too few to show
    doubts: list[Finding]
    fewest: int
    #: the approved steps that leave no choice (``multiverse.settled``)
    settled: int
    #: published versions this one was made from: their own choices are not taken again
    earlier: int

    @property
    def recipe(self) -> list[dict[str, Any]]:
        return [
            {"step": s.id, "kind": s.kind, "step_class": s.step_class,
             "columns": list(s.columns), "params": dict(s.params)}
            for s in self.steps if s.state == "approved"
        ]  # fmt: skip


async def left_open(app_state, protocol: Protocol) -> Open:
    """The choices the record held when the version was published: a finding or a step written
    since, perhaps after a result was seen, adds none."""
    async with study_reads(app_state, UUID(protocol.data.workspace_id)) as db:
        version = await db.get(DatasetVersion, UUID(str(protocol.data.publication_id)))
        details = version.source_details or {}
        source = await db.get(Workspace, UUID(details["workspace_id"]))
        row = await objects.creation(
            db, source.project_id, details["recipe_object_id"], details["revision"]
        )
        published = await db.scalar(
            select(StudyRecord).where(
                StudyRecord.workspace_id == source.id,
                StudyRecord.kind == lifecycle.PUBLISHED,
                StudyRecord.payload["dataset_version_id"].as_string() == str(version.id),
            )
        )
        if row is None or published is None:
            raise NotCompared("the record does not hold how this table was made")
        steps = [Step(**s) for s in row.payload["data"]["steps"]]
        opened_from = version.parent_version_id
        with reading(source.id, published.run_id):  # other Runs may be open there now
            items = await lifecycle.core_items(db, source.id, before=published.seq)
        read_from = lifecycle.read_from(items, opened_from)
        findings = [
            i for i in items
            if isinstance(i, Finding) and read_from is not None and read_from.id in i.based_on
        ]  # fmt: skip
        outcomes = list(details.get("outcomes") or [])
        line = await lifecycle.whole_line(db, version)
        table = await line_table(
            app_state, db, await db.get(DatasetVersion, opened_from), details.get("inputs") or []
        )
        params = params_of(lifecycle.Held(items))  # type: ignore[arg-type]
    parent = await run_in_threadpool(table_from_bytes, table)
    kept_apart = None
    if protocol.data.sealed is not None:
        held = (details.get("seal_part") or {}).get(SEALED_POSITIONS)
        if not held:
            raise NotCompared("the record does not say which rows are kept aside")
        kept_apart = mask_of(held)[: len(parent)].astype(bool)
    approved = [s for s in steps if s.state == "approved"]
    return Open(
        parent=parent, steps=steps, choices=multiverse.choices_of(steps, findings, outcomes),
        outcomes=outcomes, kept_apart=kept_apart, cap=params.universe_cap,
        doubts=multiverse.left_open(findings), fewest=params.min_cell,
        settled=sum(multiverse.settled(s, outcomes) for s in approved),
        earlier=sum(v.kind == "published" for v in line[:-1]),
    )  # fmt: skip


def _same_kinds(columns: list[str], used: pd.DataFrame, other: pd.DataFrame) -> str | None:
    """Why the locked code cannot read ``other``: a column it needs is not there, or holds text
    where it held numbers."""
    for c in columns:
        if c not in other.columns:
            return f"it leaves no column {c}, which the plan reads"
        was, now = (pd.api.types.is_numeric_dtype(x[c]) for x in (used, other))
        if was != now:
            return f"it leaves {c} as {'numbers' if now else 'text'}, which the plan does not read"
    return None


async def _run_on(
    app_state, protocol: Protocol, member: dict[str, Any], part: Part, rows: pd.DataFrame,
    table: bytes, train_rows: int | None, stop_at: float, sent: dict[str, bytes],
    environment: str | None,
) -> Result | str:  # fmt: skip
    """The locked code on one table: its result, or why it gave none."""
    from management.workspace.design.run import UNAVAILABLE, _sandbox

    plan = run_plan(protocol, part, train_rows=train_rows, standard=standard_of(protocol))
    source = member["run_source"]
    async with service._semaphore(app_state):
        if (left := int(stop_at - monotonic())) < 1:
            return "the time for these runs was over before it could start"
        got = await _sandbox(app_state, service._files(sent, source, plan, table), left)
    if isinstance(got, str):
        return "no sandbox was available" if got == UNAVAILABLE else got
    facts, scores = got
    found = read(protocol, design=member["design_id"], member=member["member"], part=part,
                 facts=facts, scores=scores)  # fmt: skip
    if not found.items:
        return " ".join(found.not_computed) or "it gave no number"
    if found.environment != environment:
        return "it ran on other library versions than the main run"
    checked = check.report(protocol, facts, scores, run_source=source, sent=sent, attempt=1)
    if checked.status != "passed":
        return "its run did not pass the checks of the code"
    locked = protocol.model_dump(mode="json")
    second = await run_in_threadpool(service._second, rows.reset_index(drop=True), locked, found)
    if second.get("state") == "mismatch":
        return f"two computations of it disagree: {second['why']}"
    return found


async def _compared(
    app_state, family: service.Family, design: str, part: Part, main: dict[str, Any], limit: int
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    protocol, member = family.protocols[design], family.member(design)
    # one difference between two runs: the cleaning. Not a platform changed in between
    sent, was = check.sandbox_files(), main.get("code") or {}
    now = {**sent, "runfn.py": member["run_source"].encode("utf-8")}
    if changed := sorted(n for n, body in now.items() if was.get(n) != check.sha256(body)):
        raise NotCompared(f"the platform's {', '.join(changed)} changed since the main run")
    source = UUID(member["data_workspace_id"])
    whole, development = await service._rows(
        app_state, protocol, source, Actor("platform", None, "execution")
    )
    held = await left_open(app_state, protocol)
    recipe, columns = held.recipe, check.columns(protocol)

    def make(of: list[dict[str, Any]]):
        return multiverse.rebuilt(held.parent, of, held.outcomes, held.kept_apart, recipe)

    with sandboxed(app_state):
        again, open_rows = await run_in_threadpool(make, recipe)
        # the published table, made the same way, row for row and part for part
        same_part = np.array_equal(
            again.index.isin(open_rows.index), whole.index.isin(development.index)
        )
        if not same_part or await run_in_threadpool(
            lambda: frame_sha256(again) != frame_sha256(whole)
        ):
            raise NotCompared("the published table could not be made again from its recipe")
        _, train_rows, facts = service._table(protocol, part, whole, development)
        if facts["table_sha256"] != (main.get("data") or {}).get("table_sha256"):
            raise NotCompared("the main run read another table than the one published")
        # the same cells split at another row are another fit and another score
        tables: dict[tuple[str, int | None], int | None] = {
            (facts["table_sha256"], train_rows): None
        }
        environment = Result.model_validate(main["result"]).environment
        made: list[dict[str, Any]] = []
        found: dict[int, Result | str] = {}
        gate, stop_at = asyncio.Semaphore(AT_ONCE), monotonic() + limit

        async def run(i: int, rows: pd.DataFrame, table: bytes, train_rows: int | None) -> None:
            try:
                found[i] = await _run_on(
                    app_state,
                    protocol,
                    member,
                    part,
                    rows,
                    table,
                    train_rows,
                    stop_at,
                    sent,
                    environment,
                )
            except Exception as error:  # noqa: BLE001 - one way that stops is counted, not raised
                logger.warning("a cleaning was not compared", exc_info=True)
                found[i] = f"its run stopped ({type(error).__name__})"
            finally:
                gate.release()

        picks = itertools.islice(multiverse.ways(held.choices), 1, held.cap)
        async with asyncio.TaskGroup() as group:
            for i, picked in enumerate(picks):
                await gate.acquire()
                if monotonic() > stop_at:
                    break
                of = multiverse.recipe_of(recipe, held.choices, picked)
                way = {
                    "changed": {str(n): c["said"][o]
                                for n, (c, o) in enumerate(zip(held.choices, picked, strict=True))
                                if o in c["said"]},
                    "steps": [s["step"] for s in of],
                    "recipe_sha256": recipe_sha256(
                        [{k: v for k, v in s.items() if k != "step"} for s in of]
                    ),
                }  # fmt: skip
                made.append(way)
                try:
                    other, open_rows = await run_in_threadpool(make, of)
                    if why := _same_kinds(columns, whole, other):
                        raise NotCompared(why)
                    table, train_rows, facts = await run_in_threadpool(
                        service._table, protocol, part, other, open_rows
                    )
                except Exception as error:  # noqa: BLE001 - counted among those that failed
                    said = isinstance(error, (NotCompared, StepRefused))
                    found[i] = str(error) if said else (
                        f"its table could not be made ({type(error).__name__})")  # fmt: skip
                    gate.release()
                    continue
                way |= {k: facts[k] for k in ("table_sha256", "development_rows", "sealed_rows")}
                if (sha := (facts["table_sha256"], train_rows)) in tables:
                    way["same_as"] = tables[sha]
                    gate.release()
                    continue
                tables[sha] = i
                rows = other.drop(index=open_rows.index) if part == "sealed" else open_rows
                group.create_task(run(i, rows, table, train_rows))
    result = Result.model_validate(main["result"])
    ways = []
    for i, way in enumerate(made):
        first = way.get("same_as", i)
        got = result if first is None else found[first]
        gave = isinstance(got, Result)
        state = "failed" if not gave else "same_table" if "same_as" in way else "run"
        way["state"] = state
        if state != "same_table":
            way |= {"why": got} if not gave else {
                k: got.model_dump(mode="json")[k]
                for k in ("items", "not_computed", "environment", "hashes")
            }  # fmt: skip
        ways.append(Way(changed=way["changed"], state=state, why=None if gave else got,
                        result=got if gave else None))  # fmt: skip
    comparison = compare(
        protocol, result, ways, possible=multiverse.possible(held.choices),
        about={str(n): c["about"] for n, c in enumerate(held.choices)},
        doubted={str(n): c["doubted"] for n, c in enumerate(held.choices) if "doubted" in c},
        alpha=standard_of(protocol).alpha,
    )  # fmt: skip
    main_rows = whole.drop(index=development.index) if part == "sealed" else development

    def beside() -> dict[str, Any] | None:
        marks: dict[str, pd.Series] = {}
        for f in held.doubts:
            if (rows := marked(whole, f)) is not None:
                words = f"{names(f.columns)} ({f.kind.replace('_', ' ')})"
                here = rows.loc[main_rows.index]
                marks[words] = here | marks[words] if words in marks else here
        return doubts.of_table(
            protocol, main_rows, standard_of(protocol).alpha, marks, held.fewest
        )

    doubted = await run_in_threadpool(beside)
    return {
        **comparison, "settled_steps": held.settled, "earlier_versions": held.earlier,
        **({"doubts": doubted} if doubted else {}),
    }, made  # fmt: skip


async def compare_cleanings(
    app_state, workspace_id: UUID, family: service.Family, design: str, part: Part, job_id: str,
    user_id: UUID,
) -> None:  # fmt: skip
    """The main number of ``design`` beside the other cleanings, on the rows it was read on.
    Refused, on the record, while that number is not frozen."""
    started = datetime.now(UTC)
    named = family.name(design)
    base = {"family": family.ref, "design": design, "part": part, "job_id": job_id,
            "fork": CLEANINGS}  # fmt: skip
    try:
        async with study_reads(app_state, workspace_id) as db:
            state = await service.state_of(db, await db.get(Workspace, workspace_id))
        main = state.done.get((design, part)) or {}
        if state.family is None or state.family.ref != family.ref or "result" not in main:
            raise NotCompared("the main number was not in yet: other cleanings are read after it")
        if not usable(main):
            raise NotCompared("the main run gave no number that can be used")
        limit = await service.run_seconds_limit(app_state, workspace_id)
        found, ways = await _compared(app_state, family, design, part, main, limit)
        payload = {
            "summary": f"{named} on {plain.PART[part]}, on other ways to clean the data. "
            + counted(found),
            "cleanings": found, "ways": ways, "main_sha256": main["result_sha256"],
        }  # fmt: skip
    except Exception as error:  # noqa: BLE001 - the study goes on without it, and says so
        said = isinstance(error, (NotCompared, ParentUnreadable))
        if not said:
            logger.warning("the other cleanings were not compared", exc_info=True)
        payload = {
            "summary": f"{named} was not compared on other ways to clean the data.",
            "failure": str(error) if said else f"it stopped ({type(error).__name__})",
        }
    payload["seconds"] = round((datetime.now(UTC) - started).total_seconds(), 2)
    await service._write(app_state, workspace_id, service.DONE, {**base, **payload}, user_id)
