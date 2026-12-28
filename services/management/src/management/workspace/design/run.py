"""The dry run of a design, as a job of the design Workspace.

1. On the data host, under the data Workspace's lock for a moment: the clean version the design
   pinned, its development rows (the exploration part, or every row with no seal; never the sealed
   part), only the columns the plan needs, and the outcome shuffled (a twin): the dry run checks
   that the code runs and what it builds, not what it finds. Nothing is appended to the data
   Workspace's record: no outcome relation is read, so it is not a look.
2. In the sandbox (the data stage's image, network off), one session: the platform's harness, the
   run function, then the platform's scorer in a second process.
3. The core reads what came back (``logos_design.check.report``) and the job writes
   ``design.dry_run`` to the design Workspace's record.

Without Docker or the image the dry run fails with ``sandbox_unavailable`` and is not counted
against the budget of fixes: code runs only in the sandbox."""

from __future__ import annotations

import asyncio
import io
import json
import logging
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import numpy as np
import pandas as pd
from fastapi.concurrency import run_in_threadpool
from logos_dataset.steps import UNAVAILABLE
from logos_design import check
from logos_design.model import DryRun, Protocol
from logos_design.standard import load, standard_of

from management.core.errors import APIError
from management.workspace import plain
from management.workspace.data import service as data_service
from management.workspace.data.jobs import KNOWN, jobs_of
from management.workspace.data.tables import ParentUnreadable
from management.workspace.design import aggregates
from management.workspace.design import facts as input_facts
from management.workspace.models import Workspace
from management.workspace.record import Actor, append_record, study_reads, study_writes

logger = logging.getLogger("management.workspace.design")

#: A dry run cut at the sandbox's time limit ran the plan: it counts against the budget of fixes,
#: and the same plan would time out again.
TIMED_OUT_MARK = "past the sandbox's time limit"
TIMED_OUT = (
    TIMED_OUT_MARK + " of {seconds} s. The same plan will time out again: run fewer or lighter "
    "models, fewer origins or folds, or ask the Project Manager"
)
STARTED, DONE = "design.dry_run_started", "design.dry_run"
STEP = "design.dry_run_step"


def twin(record, protocol: Protocol) -> tuple[bytes, dict[str, Any]]:
    """On the data host: the development rows of the pinned clean version with the plan's
    columns, the outcome shuffled; as parquet, with what was read (names and counts only)."""
    work = data_service.cleaning(record)
    version = work.clean_version(protocol.data.clean_version_id)
    whole = work.tier2(version)
    return _twin(whole, work.exploration(whole), protocol)


def _twin(
    whole: pd.DataFrame, table: pd.DataFrame, protocol: Protocol
) -> tuple[bytes, dict[str, Any]]:
    part = "exploration part" if len(table) < len(whole) else "every row (no seal)"
    wanted = check.columns(protocol)
    missing = [c for c in wanted if c not in table.columns]
    if missing:
        raise KeyError(missing[0])
    table = table[wanted].reset_index(drop=True)
    outcome = protocol.decisions.outcome or protocol.data.outcome
    seed = int(standard_of(protocol).execution["twin_seed"])
    alike = 0.0
    if outcome:
        if not protocol.validation.group_by:
            alike = _neighbours(table[outcome])
        shuffled = np.random.default_rng(seed).permutation(len(table))
        table[outcome] = table[outcome].to_numpy()[shuffled]
    buffer = io.BytesIO()
    table.to_parquet(buffer)
    body = buffer.getvalue()
    return body, {
        "part": part,
        "rows": int(len(table)),
        "rows_in_version": int(len(whole)),
        "sealed_rows_untouched": int(len(whole) - len(table)),
        "columns": list(wanted),
        "outcome": outcome,
        "outcome_shuffled_with_seed": seed if outcome else None,
        "table_sha256": check.sha256(body),
        **({"neighbours_alike": alike} if alike else {}),
    }


def _neighbours(outcome: pd.Series) -> float:
    """How much more alike the outcome is in rows next to each other in the file than in rows
    twenty apart (so a file sorted by group does not count), 0 when chance explains it: rows in
    time order, or of one unit, that nobody declared."""
    y = outcome.dropna()
    y = (y if pd.api.types.is_numeric_dtype(y) else pd.Series(pd.factorize(y)[0])).to_numpy(float)
    if len(y) < 60 or not (far := float(np.mean((y[20:] - y[:-20]) ** 2))):
        return 0.0
    alike = 1 - float(np.mean(np.diff(y) ** 2)) / far
    return round(alike, 3) if alike > 4.5 / len(y) ** 0.5 else 0.0


async def _sandbox(
    app_state,
    files: dict[str, bytes],
    timeout: int,
    step=None,
    *,
    more: dict | None = None,
    kept: dict[str, bytes | None] | None = None,
) -> tuple[dict, dict] | str:
    """``_sandbox_once``, once more when Docker's exec stream lost a reply while the files were
    copied in: nothing ran yet, so the second start is the same run."""
    from agents.sandbox.errors import ExecTransportError

    try:
        return await _sandbox_once(app_state, files, timeout, step, more=more, kept=kept)
    except ExecTransportError:
        return await _sandbox_once(app_state, files, timeout, step, more=more, kept=kept)


async def _sandbox_once(
    app_state,
    files: dict[str, bytes],
    timeout: int,
    step=None,
    *,
    more: dict | None = None,
    kept: dict[str, bytes | None] | None = None,
) -> tuple[dict, dict] | str:
    """Run the platform's harness, then its scorer, and read what they wrote. ``more``: scripts
    run after them, by name, each mapped to the JSON file it writes; what each wrote replaces its
    entry, or why it did not (a text). A script of ``more`` that fails never fails the run.
    ``kept``: files of the sandbox to hand back as they are, by name, None when not written."""
    from agents.sandbox import Manifest
    from agents.sandbox.entries import File

    from management.workspace.sandbox import client_and_options

    found = client_and_options(app_state)
    if found is None:
        return UNAVAILABLE
    client, options = found
    if step is not None:
        await step(
            "sandbox",
            "Sandbox opened: network off, only the files below inside.",
            {
                "backend": type(client).__name__,
                "image": getattr(options, "image", None),
                "network": getattr(options, "network_mode", None) or "local (tests)",
                "files": sorted(files),
            },
        )
    session = await client.create(
        manifest=Manifest(entries={k: File(content=v) for k, v in files.items()}), options=options
    )
    try:
        async with session:
            for script in ("harness.py", "score.py"):
                if step is not None:
                    await step(
                        "harness" if script == "harness.py" else "scorer",
                        "The platform's harness builds each configuration with the run function "
                        "and fits it on the training fold only."
                        if script == "harness.py"
                        else "The platform's scorer, in its own process, scores the predictions.",
                        {"script": script, "sha256": check.sha256(files[script])},
                    )
                done = await session.exec(f"python3 {script}", timeout=timeout)
                if done.exit_code != 0:
                    lines = done.stderr.decode("utf-8", "replace").strip().splitlines()
                    name = (lines[-1] if lines else "").split(":", 1)[0].strip()
                    name = name if name.isidentifier() else "error"
                    return f"the platform's {script} stopped ({name}, exit code {done.exit_code})"
            facts = json.loads((await session.read(Path("facts.json"))).read())
            scores = json.loads((await session.read(Path("scores.json"))).read())
            for name in list(kept or {}):
                try:
                    kept[name] = (await session.read(Path(name))).read()
                except Exception:  # noqa: BLE001 - not written: the caller does without it
                    kept[name] = None
            for script, written in list((more or {}).items()):
                done = await session.exec(f"python3 {script}", timeout=timeout)
                if done.exit_code != 0:
                    lines = done.stderr.decode("utf-8", "replace").strip().splitlines()
                    name = (lines[-1] if lines else "").split(":", 1)[0].strip()
                    name = name if name.isidentifier() else "error"
                    more[script] = f"{script} stopped ({name}, exit code {done.exit_code})"
                    continue
                more[script] = json.loads((await session.read(Path(written))).read())
            return facts, scores
    finally:
        try:
            await client.delete(session)
        except Exception:  # noqa: BLE001 - a session left behind is the backend's to clean
            pass


def _rehearsed(earlier: list[dict[str, Any]]) -> dict[str, Any]:
    """What each way of answering gave in the design's earlier rehearsals, by ``rehearsal_keys``.
    One the time cut short is left out: it depends on how busy the machine was."""
    return {
        key: found
        for dry in earlier
        for name, key in ((dry.get("provenance") or {}).get("rehearsed") or {}).items()
        if (found := (dry.get("calibration") or {}).get(name)) and "error" not in found
        and all(c.get("missed") is not None for c in found.values() if isinstance(c, dict))
    }  # fmt: skip


def rehearsal_keys(plan: dict[str, Any], table: bytes, harness: bytes) -> dict[str, str]:
    """The name of each way, the platform's own (no code) and those written for the study, with
    the hash of all its rehearsal reads: its code, the rest of the plan, the rows and the harness.
    A change of any of them is another rehearsal; its place, main or beside, is not: only one with
    draws enough is kept."""
    ways = {"platform": None} if plan.get("groups") or plan.get("exposure") else {}
    ways |= {f"own:{way['id']}": way for way in plan.get("beside") or []}
    if plan.get("own_estimator"):
        ways["own"] = plan["own_estimator"]
    rest = {k: v for k, v in plan.items() if k not in ("beside", "own_estimator")}
    rows = check.sha256(table) + check.sha256(harness)
    return {
        name: check.sha256(json.dumps(
            [way, rest, rows], sort_keys=True, default=str
        ).encode("utf-8"))
        for name, way in ways.items()
    }  # fmt: skip


def _out_of_memory(table: bytes, held: list[str]) -> str:
    """What a run ended for want of memory can be mended by: a category held equal is a column
    for each of its values."""
    frame = pd.read_parquet(io.BytesIO(table), columns=held)
    words = [c for c in frame if aggregates.wordy(frame[c])]
    found = aggregates.wide({c: int(frame[c].nunique()) for c in words})
    return " It ran out of memory: the same plan will stop again." + (f" {found}" if found else "")


async def dry_run(
    app_state,
    data_workspace_id: UUID,
    protocol: Protocol,
    run_source: str,
    attempt: int,
    actor: Actor,
    step=None,
    earlier: list[dict[str, Any]] = [],  # noqa: B006 - never changed
) -> DryRun:
    s = standard_of(protocol)
    sent = check.sandbox_files()
    try:
        if protocol.data.publication_id is not None:
            async with study_reads(app_state, data_workspace_id) as db:
                whole, exploration = await input_facts.publication_rows(
                    app_state, db, protocol.data
                )
            table, read = await run_in_threadpool(_twin, whole, exploration, protocol)
        else:
            table, read = await jobs_of(app_state).run(
                app_state, data_workspace_id, lambda record: twin(record, protocol), actor
            )
    except (*KNOWN, ParentUnreadable, APIError) as error:
        return check.report(
            protocol,
            None,
            None,
            run_source=run_source,
            sent=sent,
            attempt=attempt,
            failure=f"The pinned data cannot be read for the dry run ({type(error).__name__}).",
        )
    # the rehearsal makes neighbouring rows alike only where the rows have an order
    rules = protocol.data.constraints
    ordered = any(r.kind in ("time_index", "keep_row_order") for r in rules)
    plan = {**check.plan(protocol, s), "ordered": ordered}
    if read.get("neighbours_alike") and not ordered:
        plan["neighbours"] = read["neighbours_alike"]
    ways = rehearsal_keys(plan, table, sent["harness.py"])
    kept = _rehearsed(earlier)
    known = {name: kept[key] for name, key in ways.items() if key in kept}
    if known:
        plan["rehearsed"] = known
    files = {
        **sent,
        "runfn.py": run_source.encode("utf-8"),
        "plan.json": json.dumps(plan).encode("utf-8"),
        "table.parquet": table,
    }
    data = {
        "data_workspace_id": str(data_workspace_id),
        "clean_version_id": protocol.data.clean_version_id,
        "clean_sha256": protocol.data.clean_sha256,
        **read,
    }
    code = {name: check.sha256(body) for name, body in files.items() if name != "table.parquet"}
    if step is not None:
        await step(
            "data",
            f"Read on the data host: {read['rows']} rows of the {read['part']}, "
            f"{len(read['columns'])} columns; the outcome shuffled, so no result can be seen.",
            data,
        )
    try:
        got = await _sandbox(app_state, files, int(s.execution["timeout_seconds"]), step)
    except Exception as error:  # noqa: BLE001 - the backend failed: its type is enough
        logger.warning("design dry run: sandbox failed: %s", type(error).__name__)
        got = f"the sandbox failed ({type(error).__name__})"
        if type(error).__name__ == "ExecTimeoutError":
            got = TIMED_OUT.format(seconds=int(s.execution["timeout_seconds"]))
    if isinstance(got, str):
        failure = (
            "No sandbox is available: code runs only in the sandbox. Start Docker with the data "
            "stage's image, then run the dry run again."
            if got == UNAVAILABLE
            else f"The dry run stopped: {got}."
        )
        if "exit code 137" in got:
            failure += _out_of_memory(table, plan.get("adjust_for") or [])
        return check.report(
            protocol, None, None, run_source=run_source, sent=sent, attempt=attempt, failure=failure
        )
    facts, scores = got
    found = check.report(
        protocol, facts, scores, run_source=run_source, sent=sent, attempt=attempt, standard=s
    )
    update: dict[str, Any] = {
        "provenance": {
            "data": data,
            "code": code,
            "environment": (scores or {}).get("environment", {}),
            "hashes_checked": (scores or {}).get("hashes", {}),
            **({"rehearsed": ways} if ways else {}),
        }
    }
    # a registered comparison of groups has its precision from the groups' counts and spread: the
    # rehearsal is for models scored on the sealed rows, and has nothing to say of it
    registered = protocol.question_type in ("describe", "compare_groups")
    if found.status == "passed" and protocol.validation.sealed and not registered:
        try:
            noise = await rehearse(app_state, data_workspace_id, protocol, run_source, actor)
        except Exception as error:  # noqa: BLE001 - the plan still runs; only its power is unknown
            logger.warning("design rehearsal failed: %s", type(error).__name__)
            noise = {}
        update["rehearsal"] = noise
        if step is not None:
            await step(
                "rehearsal",
                f"Rehearsed the confirmation on {noise['rows']} development rows: only the noise "
                "of each comparison is kept, never its size."
                if noise
                else "The rehearsal of the confirmation gave no noise: power is not known.",
                noise,
            )
    return found.model_copy(update=update)


#: The bootstrap draws of the rehearsal: enough for a standard error.
REHEARSAL_DRAWS = 400


def rehearsal_table(
    exploration: pd.DataFrame, protocol: Protocol
) -> tuple[bytes, int, dict[str, Any]]:
    """The development rows with their real outcome, the ones to score last: as many as are
    sealed, at most a quarter. The latest rows when the seal keeps the latest, else a random
    draw. With the table, how many rows come before them."""
    sealed = protocol.data.sealed
    assert sealed is not None
    table = exploration[check.columns(protocol)]
    ordered = "order" in sealed.method or "time" in sealed.method
    if not ordered:
        seed = int(standard_of(protocol).execution["twin_seed"])
        table = table.iloc[np.random.default_rng(seed).permutation(len(table))]
    held = min(sealed.rows, len(table) // 4)
    buffer = io.BytesIO()
    table.reset_index(drop=True).to_parquet(buffer)
    facts = {"rows": held, "sealed_rows": sealed.rows, "ordered": ordered}
    return buffer.getvalue(), len(table) - held, facts


def noise_of(scores: dict[str, Any], facts: dict[str, Any]) -> dict[str, Any]:
    """The standard error of each comparison, scaled to the sealed rows. The estimates and the
    draws stop here: whoever plans the study learns how noisy the comparison is, not its result."""
    scale = (facts["rows"] / facts["sealed_rows"]) ** 0.5
    # A widened interval moves only its tails, so the draws' spread alone understates the
    # noise the sealed test will meet: the spread of a random ordering is its floor.
    se = {
        f"{p['compared']}-{p['reference']}": round(
            max(float(np.std(p["draws"], ddof=1)), float(p.get("guess_spread") or 0.0)) * scale, 8
        )
        for p in scores.get("paired") or []
        if p and len(p["draws"]) > 1
    }
    return {"se": se, **facts} if se else {}


async def rehearse(
    app_state, data_workspace_id: UUID, protocol: Protocol, run_source: str, actor: Actor
) -> dict[str, Any]:
    """The sealed scoring once, inside the development rows, for its noise alone. Empty when it
    did not run: the design then says its power is not known."""
    from logos_execution.plan import run_plan

    if protocol.data.publication_id is not None:
        async with study_reads(app_state, data_workspace_id) as db:
            _, exploration = await input_facts.publication_rows(app_state, db, protocol.data)
    else:

        def read(record):
            work = data_service.cleaning(record)
            version = work.clean_version(protocol.data.clean_version_id)
            return work.exploration(work.tier2(version))

        exploration = await jobs_of(app_state).run(app_state, data_workspace_id, read, actor)
    table, before, facts = await run_in_threadpool(rehearsal_table, exploration, protocol)
    s = standard_of(protocol)
    plan = run_plan(protocol, "sealed", train_rows=before, standard=s)
    if not plan.get("paired") or facts["rows"] < 1:
        return {}
    plan["paired"]["draws"] = REHEARSAL_DRAWS
    got = await _sandbox(
        app_state,
        {
            **check.sandbox_files(),
            "runfn.py": run_source.encode("utf-8"),
            "plan.json": json.dumps(plan).encode("utf-8"),
            "table.parquet": table,
        },
        int(s.execution["timeout_seconds"]),
    )
    return {} if isinstance(got, str) else noise_of(got[1], facts)


@dataclass
class DesignJobs:
    tasks: dict[str, asyncio.Task] = field(default_factory=dict)

    def start(
        self,
        app_state,
        design_workspace_id: UUID,
        design_id: str,
        data_workspace_id: UUID,
        protocol: Protocol,
        run_source: str,
        attempt: int,
        actor: Actor,
        earlier: list[dict[str, Any]],
    ) -> str:
        job_id = str(uuid4())

        async def step(kind: str, summary: str, detail: dict[str, Any]) -> None:
            """One stage of the dry run, written as it happens: the stream shows it at once."""
            async with study_writes(app_state, design_workspace_id) as db:
                await append_record(
                    db,
                    design_workspace_id,
                    kind=STEP,
                    object_kind="design.protocol",
                    object_id=design_id,
                    payload={"summary": summary, "job_id": job_id, "step": kind, "detail": detail},
                    actor_kind="platform",
                    actor_user_id=actor.user_id,
                    actor_label=f"platform:{kind}",
                )

        async def job() -> None:
            try:
                result = await dry_run(
                    app_state,
                    data_workspace_id,
                    protocol,
                    run_source,
                    attempt,
                    actor,
                    step,
                    earlier,
                )
            except Exception as error:  # noqa: BLE001 - recorded as a failed dry run
                logger.warning("design dry run failed: %s", type(error).__name__)
                result = check.report(
                    protocol,
                    None,
                    None,
                    run_source=run_source,
                    sent=check.sandbox_files(),
                    attempt=attempt,
                    failure=f"The dry run stopped ({type(error).__name__}).",
                )
            async with study_writes(app_state, design_workspace_id) as db:
                await append_record(
                    db,
                    design_workspace_id,
                    kind=DONE,
                    object_kind="design.protocol",
                    object_id=design_id,
                    payload={
                        "summary": f"Rehearsal on made-up results: {plain.name(result.status)}.",
                        "job_id": job_id,
                        "dry_run": result.model_dump(mode="json"),
                    },
                    actor_kind=actor.kind,
                    actor_user_id=actor.user_id,
                )
            # a rehearsal that ends while the assistant rests is its own to go on from; one it
            # started itself it waits for (design_dry_run)
            failed, by = result.status != "passed", actor.kind
            fixing = getattr(app_state, "design_auto_fix", True) and told(result.model_dump())
            if fixing and (by == "platform" or (by == "user" and failed)):
                from management.workspace.design.initiative import turn_ended

                turn_ended(app_state, design_workspace_id, actor.user_id)

        task = asyncio.create_task(job())
        self.tasks[job_id] = task
        task.add_done_callback(lambda _: self.tasks.pop(job_id, None))
        return job_id

    def stop(self, job_id: str) -> None:
        if (task := self.tasks.pop(job_id, None)) is not None:
            task.cancel()

    async def settle(self) -> None:
        """Wait for every dry run running in this process (tests)."""
        while self.tasks:
            await asyncio.gather(*list(self.tasks.values()), return_exceptions=True)


def design_jobs(app_state) -> DesignJobs:
    found = getattr(app_state, "design_jobs", None)
    if found is None:
        found = DesignJobs()
        app_state.design_jobs = found
    return found


def held(app_state) -> set[str]:
    """The rehearsals this process runs, by id."""
    return set(design_jobs(app_state).tasks)


def running(design) -> bool:
    """Whether a dry run of the design started and has not written its result, within the
    sandbox's time limit (a job lost with the process does not hold the design for ever)."""
    if not design.started:
        return False
    limit = timedelta(seconds=int(load().execution["timeout_seconds"]) * 4 + 120)
    now = datetime.now(UTC)
    return any(now - at.replace(tzinfo=at.tzinfo or UTC) < limit for at in design.started.values())


def _hash(protocol: Protocol) -> str:
    return check.plan_hash(protocol, protocol.run_function_sha256 or "")


def running_this(design, protocol: Protocol) -> str | None:
    """The dry run under way of the plan as it stands, not of one it has left."""
    mine = [j for j in design.started if design.runs_plan.get(j) == _hash(protocol)]
    return mine[-1] if mine and running(design) else None


def failures(design, protocol: Protocol) -> list[dict[str, Any]]:
    """The dry runs of this very plan that ran and did not pass."""
    from management.workspace.design.service import dry_runs_for

    return [d for d in dry_runs_for(design, _hash(protocol)) if counted(d)]


#: without these the run function has nothing to run: every other problem is read beside its result
IMPOSSIBLE = (
    "COLUMN_UNKNOWN", "COLUMN_FORBIDDEN", "DECISION_INVALID", "CHOICE_NOT_ALLOWED",
    "DATA_FACT_MISSING", "DEVIATION_INVALID", "SUBGROUP_INVALID", "OWN_METHOD_INVALID",
)  # fmt: skip


def impossible(problems) -> list:
    """What makes a rehearsal impossible: no other problem of the plan holds one back."""
    return [p for p in problems if p.blocking and p.code in IMPOSSIBLE]


class Blocked(Exception):
    """The decisions block the dry run: what they are."""

    def __init__(self, problems) -> None:
        super().__init__(problems[0].message)
        self.problems = problems


async def begin(app_state, writes, workspace, design, made, actor: Actor) -> dict[str, Any]:
    """Start the dry run of a draft the caller may change: refused while nothing can run
    (``impossible``); one of this very plan that runs is joined, one of a plan it has left stopped.
    Writes ``design.dry_run_started`` in ``writes``'s transaction."""
    from management.core.errors import APIError
    from management.workspace.design.service import DRY_RUN_LOST, run_source

    protocol = made.protocol
    if not check.needs_dry_run(protocol):
        raise APIError(
            409, "NO_DRY_RUN", "An exploration of the table runs no model: nothing to run"
        )
    if first := impossible(made.problems):
        raise Blocked(first)
    failed = failures(design, protocol)
    if going := running_this(design, protocol):
        return {"job_id": going, "attempt": len(failed) + 1}
    for left in design.started:
        design_jobs(app_state).stop(left)
        await append_record(
            writes, workspace.id, kind=DRY_RUN_LOST, actor_kind="platform",
            actor_user_id=actor.user_id, object_id=design.object_id,
            object_kind="design.protocol",
            payload={"job_id": left, "state": "interrupted",
                     "summary": "The plan changed: its rehearsal starts again on the new one."},
        )  # fmt: skip
    job_id = design_jobs(app_state).start(
        app_state,
        workspace.id,
        design.object_id,
        UUID(design.data_workspace_id),
        protocol,
        run_source(design, made),
        len(failed) + 1,
        actor,
        design.dry_runs,
    )
    await append_record(
        writes,
        workspace.id,
        kind=STARTED,
        payload={
            "summary": "The rehearsal on made-up results started.",
            "job_id": job_id,
            "plan_hash": _hash(protocol),
        },
        actor_kind=actor.kind,
        actor_user_id=actor.user_id,
        actor_label=actor.label,
        object_id=design.object_id,
        object_kind="design.protocol",
    )
    return {"job_id": job_id, "attempt": len(failed) + 1}


async def ensure(
    app_state, workspace_id: UUID, design_id: str, actor: Actor, *, again: bool = False
) -> bool:
    """See that the plan as it stands is rehearsed: whether one is under way or was started. None
    is started where its result is known, where the plan runs nothing or where nothing can run;
    ``again``: one that ended without saying anything of the plan (no sandbox) is made again."""
    from management.workspace.design import service

    async with study_writes(app_state, workspace_id) as db:
        design = await service.design_of(db, workspace_id, design_id, for_update=True)
        if design is None or design.status not in service.EDITABLE:
            return False
        if design.status == service.LOCKED or (made := service.filled(design)) is None:
            return False
        protocol = made.protocol
        if running_this(design, protocol):
            return True
        dry = protocol.dry_run
        known = dry is not None and (not again or told(dry.model_dump()))
        if known or not check.needs_dry_run(protocol) or impossible(made.problems):
            return False
        workspace = await db.get(Workspace, workspace_id)
        await begin(app_state, db, workspace, design, made, actor)
        return True


def told(dry: dict[str, Any]) -> bool:
    """Whether a dry run says something of the plan, whatever it says."""
    return dry["status"] == "passed" or counted(dry)


def counted(dry: dict[str, Any]) -> bool:
    """Whether a failed dry run says something of the plan: one that ran in the sandbox and
    failed, did not match or ran past its time limit (not one the sandbox was missing for)."""
    timed_out = any(TIMED_OUT_MARK in p.get("message", "") for p in dry.get("problems", []))
    return dry["status"] != "passed" and (dry.get("rows", 0) > 0 or timed_out)
