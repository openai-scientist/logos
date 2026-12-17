"""The dry run of a design (step B5), as a job of the design Workspace.

1. On the data host, under the data Workspace's lock for a moment: the clean version the design
   pinned, its development rows (the exploration part, or every row with no seal; never the sealed
   part), only the columns the plan needs, and the outcome shuffled (a twin): the dry run checks
   that the code runs and what it builds, not what it finds. Nothing is appended to the data
   Workspace's record: no outcome relation is read, so it is not a look.
2. In the sandbox (the data stage's image, network off), one session: the platform's harness, the
   run function, then the platform's scorer in a second process (BR-ED-16).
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
from logos_design import check
from logos_design.model import DryRun, Finding, Protocol
from logos_design.standard import load, standard_of

from management.core.errors import APIError
from management.workspace.data import service as data_service
from management.workspace.data.jobs import KNOWN, jobs_of
from management.workspace.data.tables import ParentUnreadable
from management.workspace.design import facts as input_facts
from management.workspace.record import Actor, append_record, study_reads, study_writes

logger = logging.getLogger("management.workspace.design")

UNAVAILABLE = "sandbox_unavailable"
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
    if outcome:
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
    }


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
                    return f"the platform's {script} stopped ({name})"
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
                    more[script] = f"{script} stopped ({name if name.isidentifier() else 'error'})"
                    continue
                more[script] = json.loads((await session.read(Path(written))).read())
            return facts, scores
    finally:
        try:
            await client.delete(session)
        except Exception:  # noqa: BLE001 - a session left behind is the backend's to clean
            pass


#: Why Execution could not compute a program, in words (``NotComputedError`` reasons).
_NOT_COMPUTED = {
    "levels": "the exposure does not have exactly two levels",
    "missing_variable": "a column the program reads is not in the data",
    "separation": "the outcome is perfectly separated by the model",
    "unsupported": "the program asks for something the registry does not compute",
    "error": "the model failed to fit",
}


def program_check(table: pd.DataFrame, protocol: Protocol, design_id: str) -> dict[str, Any] | None:
    """Run the program the plan hands on to Execution (``handoff.experiment``) through
    Execution's own registry, on the twin (the outcome shuffled, so no result can be seen):
    whether it computes, and on how many rows. The estimate is never kept. None for a plan whose
    analysis Execution runs from the run function, not a registered program."""
    from logos_analysis.frame import prepare_part, row_variables
    from logos_analysis.program import run_program
    from logos_analysis.registry import Analysis, NotComputedError
    from logos_tables.masks import number_text

    from management.workspace.design.handoff import experiment

    program = experiment(protocol, design_id)
    if program.family is None:
        return None
    keep = list(dict.fromkeys(row_variables(program)))
    try:
        frame, _ = prepare_part(
            table.astype(object).where(table.notna(), None),
            population=program.population,
            drop_rows=program.drop_rows,
            declared_missing={},
            missing_rules=program.missing_codes,
            steps=program.transforms,
            complete_on=keep,
            keep=keep,
        )
        if protocol.data.outcome_kind == "binary" and program.outcome:
            event_column = program.outcome[0]
            values = frame[event_column]
            if pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values):
                frame[event_column] = values.map(number_text)
        ran = run_program(Analysis(row=program, frame=frame, levels={}, seed=1))
    except NotComputedError as error:
        return {"ok": False, "reason": _NOT_COMPUTED.get(error.reason, error.reason), "rows": 0}
    result = ran.result
    if isinstance(result, NotComputedError):
        return {
            "ok": False,
            "reason": _NOT_COMPUTED.get(result.reason, result.reason),
            "rows": len(frame),
        }
    if isinstance(result, str):
        return {"ok": False, "reason": _NOT_COMPUTED.get(result, result), "rows": len(frame)}
    return {
        "ok": True,
        "family": str(program.family),
        "metric": result.metric,
        "rows": int(result.n_used),
    }


async def dry_run(
    app_state,
    data_workspace_id: UUID,
    protocol: Protocol,
    run_source: str,
    attempt: int,
    actor: Actor,
    step=None,
    design_id: str | None = None,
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
    files = {
        **sent,
        "runfn.py": run_source.encode("utf-8"),
        "plan.json": json.dumps(check.plan(protocol, s)).encode("utf-8"),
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
        }
    }
    # the program Execution will run, run once on the twin through Execution's own registry
    if design_id is not None:
        try:
            checked = program_check(pd.read_parquet(io.BytesIO(table)), protocol, design_id)
        except Exception as error:  # noqa: BLE001 - a failure here is a finding, not a crash
            checked = {"ok": False, "reason": type(error).__name__, "rows": 0}
        if checked is not None:
            update["provenance"]["program"] = checked
            if step is not None:
                await step(
                    "program",
                    (
                        f"Ran the program Execution will run, on the twin: it computes "
                        f"({checked['metric'].replace('_', ' ')}) on {checked['rows']} rows."
                    )
                    if checked["ok"]
                    else f"The program Execution will run does not compute: {checked['reason']}.",
                    checked,
                )
            if not checked["ok"]:
                update["status"] = "mismatch"
                update["problems"] = [
                    *found.problems,
                    Finding(
                        code="EX-ED-38",
                        field="dry_run",
                        message="Execution could not compute the program this plan hands on "
                        f"({checked['reason']}): change the groups, the outcome or the "
                        "adjustment so it computes.",
                    ),
                ]
    return found.model_copy(update=update)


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
                    design_id,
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
                        "summary": f"Chạy thử khô: {result.status}.",
                        "job_id": job_id,
                        "dry_run": result.model_dump(mode="json"),
                    },
                    actor_kind=actor.kind,
                    actor_user_id=actor.user_id,
                )
            # a dry run the researcher started that fails goes to their assistant at once; one the
            # assistant started, it waits for itself (design_dry_run_wait)
            fixing = getattr(app_state, "design_auto_fix", True)
            if fixing and actor.kind == "user" and result.status != "passed" and result.rows > 0:
                from management.workspace import ready

                if await ready.guided(app_state, design_workspace_id):
                    await ready.hold(
                        app_state, design_workspace_id, f"design.fix_dry_run:{design_id}",
                        f"ask the assistant to repair the dry run of {design_id}.",
                    )  # fmt: skip
                else:
                    await start_dry_run_fix(
                        app_state, design_workspace_id, actor.user_id, design_id
                    )

        task = asyncio.create_task(job())
        self.tasks[job_id] = task
        task.add_done_callback(lambda _: self.tasks.pop(job_id, None))
        return job_id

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


def running(design) -> bool:
    """Whether a dry run of the design started and has not written its result, within the
    sandbox's time limit (a job lost with the process does not hold the design for ever)."""
    if not design.started:
        return False
    limit = timedelta(seconds=int(load().execution["timeout_seconds"]) * 2 + 120)
    now = datetime.now(UTC)
    return any(now - at < limit for at in design.started.values())


def failures(design, protocol: Protocol) -> list[dict[str, Any]]:
    """The dry runs of this plan that ran and did not pass (BR-ED-19: the budget of fixes)."""
    from management.workspace.design.service import dry_runs_for

    plan_hash = check.plan_hash(protocol, protocol.run_function_sha256 or "")
    return [d for d in dry_runs_for(design, plan_hash) if counted(d)]


class Blocked(Exception):
    """The decisions block the dry run: what they are."""

    def __init__(self, problems) -> None:
        super().__init__(problems[0].message)
        self.problems = problems


async def begin(app_state, writes, workspace, design, made, actor: Actor) -> dict[str, Any]:
    """Start the dry run of a draft the caller may change: refused while the decisions block
    (``Blocked``), while one runs, after a pass on the same plan and past the budget of fixes
    (EX-ED-12). Writes ``design.dry_run_started`` in ``writes``'s transaction."""
    from management.core.errors import APIError
    from management.workspace.design.service import run_source

    protocol = made.protocol
    if not check.needs_dry_run(protocol):
        raise APIError(
            409, "NO_DRY_RUN", "An exploration of the table runs no model: nothing to run"
        )
    first = [
        p
        for p in made.problems
        if p.blocking
        and p.field not in ("dry_run", "critique", "statement")
        and not p.field.startswith("code:")
        and not p.field.startswith("critic:")
        and p.code not in ("EX-ED-12", "EX-ED-24", "EX-ED-14")
    ]
    if first:
        raise Blocked(first)
    if running(design):
        raise APIError(
            409, "DRY_RUN_RUNNING", "A dry run of this design is running", reason="BR-ED-19"
        )
    failed = failures(design, protocol)
    allowed = 1 + int(standard_of(protocol).budgets["dry_run_fixes"])
    if len(failed) >= allowed:
        raise APIError(
            409,
            "DRY_RUN_BUDGET",
            f"The dry run failed {len(failed)} times on this version: it stops here. Turn the "
            "failing configuration off, change the design, or ask the Project Manager",
            reason="EX-ED-12",
        )
    job_id = design_jobs(app_state).start(
        app_state,
        workspace.id,
        design.object_id,
        UUID(design.data_workspace_id),
        protocol,
        run_source(design, made),
        len(failed) + 1,
        actor,
    )
    await append_record(
        writes,
        workspace.id,
        kind=STARTED,
        payload={"summary": "Chạy thử khô bắt đầu.", "job_id": job_id},
        actor_kind=actor.kind,
        actor_user_id=actor.user_id,
        actor_label=actor.label,
        object_id=design.object_id,
        object_kind="design.protocol",
    )
    return {"job_id": job_id, "attempt": len(failed) + 1, "allowed": allowed}


def counted(dry: dict[str, Any]) -> bool:
    """Whether a failed dry run counts against the budget of fixes: one that ran in the sandbox
    and failed, did not match or ran past its time limit (not one the sandbox was missing for)."""
    timed_out = any(TIMED_OUT_MARK in p.get("message", "") for p in dry.get("problems", []))
    return dry["status"] != "passed" and (dry.get("rows", 0) > 0 or timed_out)


async def start_dry_run_fix(app_state, workspace_id: UUID, user_id: UUID, design_id: str) -> None:
    """The assistant is asked to repair a failed dry run of ``design_id``."""
    from management.workspace.design import assistant

    try:
        await assistant.fix_dry_run(app_state, workspace_id, design_id, user_id)
    except Exception as error:  # noqa: BLE001 - the screen offers it by hand
        logger.warning("dry run fix not started: %s", type(error).__name__)
