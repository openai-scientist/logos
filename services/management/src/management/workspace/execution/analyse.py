"""An analysis the assistant writes beside the locked one (``execution.analysis``).

The locked plan is carried out by code; everything else a researcher would look at is the
assistant's: a fork of the plan code does not run (a data limit, a rival's check, another way
to treat missing values), an error analysis, a calibration, a subgroup. The assistant writes the
code; the platform runs it in the sandbox the runs use (the data stage's image, network off), on
the rows the family may read now: the development rows, and once the seal is open the sealed
rows after them. The code reads ``table.parquet`` (and ``plan.json``, ``runfn.py``: the locked
plan and run function) and writes ``result.json``:

    {"items": [{"label": str, "estimate": float, "low": float?, "high": float?, "n": int}],
     "notes": str}

Only aggregates leave: a number per item, each over at least ``Params.min_cell`` rows. It is
run twice, each time in a fresh sandbox: the record says whether the second run gave the same
numbers (an independent re-run, as the platform's matrix asks). Every analysis is recorded with
its code, the hashes of what it read and its result, and is labelled exploration: it never
changes a conclusion of the locked rule."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any
from uuid import UUID

from fastapi.concurrency import run_in_threadpool
from logos_data.params import Params
from logos_design import check
from logos_execution.plan import run_plan

from management.core.errors import APIError
from management.workspace.execution import service
from management.workspace.models import Workspace
from management.workspace.record import Actor, append_record, study_reads, study_writes

MAX_ITEMS = 50
TIMEOUT_SECONDS = 600


def _checked(raw: Any, min_cell: int) -> dict[str, Any]:
    """The result the code wrote, if it is aggregates only; else why not."""
    if not isinstance(raw, dict) or not isinstance(raw.get("items"), list):
        raise ValueError("result.json must hold {'items': [...], 'notes': '...'}")
    items = raw["items"]
    if not 0 < len(items) <= MAX_ITEMS:
        raise ValueError(f"result.json holds 1 to {MAX_ITEMS} items")
    out = []
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("each item is an object")
        label = str(item.get("label") or "").strip()[:200]
        n = item.get("n")
        if not label or not isinstance(n, int) or isinstance(n, bool):
            raise ValueError("each item has a label and n, the rows it is computed over")
        if n < min_cell:
            raise ValueError(f"an item over fewer than {min_cell} rows does not leave the sandbox")
        numbers = {}
        for key in ("estimate", "low", "high"):
            value = item.get(key)
            if value is None and key != "estimate":
                continue
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise ValueError(f"{key} is a number")
            if not math.isfinite(float(value)):
                raise ValueError(f"{key} is finite")
            numbers[key] = float(value)
        out.append({"label": label, "n": n, **numbers})
    return {"items": out, "notes": str(raw.get("notes") or "")[:2000]}


async def _run_once(app_state, files: dict[str, bytes]) -> dict[str, Any] | str:
    from agents.sandbox import Manifest
    from agents.sandbox.entries import File

    from management.workspace.data.sandbox import client_and_options

    found = client_and_options(app_state)
    if found is None:
        return "no sandbox is available: start Docker with the data stage's image"
    client, options = found
    session = await client.create(
        manifest=Manifest(entries={k: File(content=v) for k, v in files.items()}), options=options
    )
    try:
        async with session:
            done = await session.exec("python3 analysis.py", timeout=TIMEOUT_SECONDS)
            if done.exit_code != 0:
                # the last line names the error; its message may quote data, so only its type
                # and the line of analysis.py it was raised on
                lines = done.stderr.decode("utf-8", "replace").strip().splitlines()
                name = (lines[-1] if lines else "").split(":", 1)[0].strip()
                name = name.rsplit(".", 1)[-1]
                at = [
                    x.split("line ", 1)[1].split(",", 1)[0]
                    for x in lines
                    if x.strip().startswith("File ") and 'analysis.py", line ' in x
                ]
                where = f" at line {at[-1]}" if at and at[-1].isdigit() else ""
                return f"the code stopped ({name if name.isidentifier() else 'error'}{where})"
            try:
                return json.loads((await session.read(Path("result.json"))).read())
            except Exception:  # noqa: BLE001 - no file, or not JSON: said, not raised
                return "the code wrote no result.json the platform can read"
    finally:
        try:
            await client.delete(session)
        except Exception:  # noqa: BLE001 - a session left behind is the backend's to clean
            pass


async def analyse(
    app_state,
    workspace: Workspace,
    *,
    design: str,
    part: str,
    purpose: str,
    code: str,
    fork: str | None,
    user_id: UUID,
    actor_label: str,
) -> dict[str, Any]:
    """Run the assistant's code on the rows the family may read, twice, and record it."""
    async with study_reads(app_state, workspace.id) as db:
        state = await service.state_of(db, workspace)
    f = state.family
    if f is None:
        raise APIError(409, "NO_FAMILY", "Accept a link from Experimental Design first")
    if design not in f.protocols:
        raise APIError(404, "NOT_FOUND", f"No design {design} in the family")
    if part not in ("development", "sealed"):
        raise APIError(422, "BAD_PART", "part is development or sealed")
    if part == "sealed" and (state.seal is None or design not in f.confirms):
        raise APIError(
            409, "SEAL_CLOSED",
            "The sealed rows are read only once the researcher opened them, and only for a "
            "design that confirms there",
        )  # fmt: skip
    protocol = f.protocols[design]
    member = f.member(design)
    if fork and fork not in {x.id for x in protocol.forks if x.kept}:
        raise APIError(404, "NOT_FOUND", f"{design} locked no fork {fork}")
    whole, development = await service._rows(
        app_state, protocol, UUID(member["data_workspace_id"]), Actor("user", user_id, "execution")
    )
    table, train_rows, read = await run_in_threadpool(
        service._table, protocol, part, whole, development
    )
    plan = run_plan(protocol, part, train_rows=train_rows)  # type: ignore[arg-type]
    files = {
        "analysis.py": code.encode("utf-8"),
        "table.parquet": table,
        "plan.json": json.dumps(plan).encode("utf-8"),
        "runfn.py": member["run_source"].encode("utf-8"),
    }
    first = await _run_once(app_state, files)
    second = await _run_once(app_state, files) if isinstance(first, dict) else None
    min_cell = Params().min_cell
    failure = None
    result = None
    if isinstance(first, str):
        failure = first
    else:
        try:
            result = _checked(first, min_cell)
        except ValueError as error:
            failure = str(error)
    reproduced = None
    if result is not None:
        try:
            reproduced = isinstance(second, dict) and _checked(second, min_cell) == result
        except ValueError:
            reproduced = False
    body = {
        "family": f.ref,
        "design": design,
        "member": member["member"],
        "part": part,
        "fork": fork,
        "purpose": purpose.strip()[:600],
        "code": code,
        "code_sha256": check.sha256(code),
        "table_sha256": check.sha256(table),
        "plan_sha256": check.sha256(json.dumps(plan, sort_keys=True)),
        "data": read,
        "result": result,
        "failure": failure,
        # what the code could read, by name: so a failed analysis can be written again
        "columns": list(read.get("columns") or []),
        "plan_keys": sorted(plan),
        "reproduced": reproduced,
        "level": "exploration",
        "summary": f"An analysis of {member['member']} on the {part} rows: {purpose[:80]}",
    }
    async with study_writes(app_state, workspace.id) as db:
        row = await append_record(
            db, workspace.id, kind=service.ANALYSIS, payload=body, actor_kind="agent",
            actor_user_id=user_id, actor_label=actor_label,
        )  # fmt: skip
    return {**body, "seq": row.seq}
