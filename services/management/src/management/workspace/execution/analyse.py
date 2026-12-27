"""An analysis the assistant writes beside the locked one (``execution.analysis``).

The locked plan is carried out by code; everything else a researcher would look at is the
assistant's: a fork of the plan code does not run (a data limit, a rival's check, another way
to treat missing values), an error analysis, a calibration, a subgroup. The assistant writes the
code; the platform runs it in the sandbox the runs use (the data stage's image, network off), on
the rows the family may read now: the development rows, and once the seal is open the sealed
rows after them. The code starts as in a notebook (``PRELUDE``): ``table``, ``plan``, ``y``,
``runfn`` (the locked run function), ``folds(config)`` (the run's own predictions of the part,
sent beside the code; when this process no longer holds them, the platform's harness makes them
again on the same splits and seeds),
``predictions(config)`` (the locked model fitted on the development rows, scoring the sealed
ones), ``interval(statistic, rows)`` (a bootstrap that draws whole units, as the plan splits
them) and ``save(items, notes, tables)``, which writes ``result.json``:

    {"items": [{"label": str, "estimate": float, "low": float?, "high": float?, "n": int}],
     "tables": [{"title": str, "rows": [{column: number or text, "n": int}], "x": str?, "y": str?}],
     "notes": str}

A table that names its ``x`` and ``y`` columns is a curve a screen can draw. Only aggregates
leave: a number per item and a row per group, each over at least ``Params.min_cell`` rows. It is
run twice, each time in a fresh sandbox: the record says whether the second run gave the same
numbers (an independent re-run, as the platform's matrix asks). Every analysis is recorded with
its code, the hashes of what it read and its result, and is labelled exploration: it never
changes a conclusion of the locked rule.

What the code prints comes back to the assistant, so it can look before it analyses and correct
its own error: as printed when the data Workspace's data may reach the model
(``exposure.scope_of`` of that Workspace, not of this one, which holds no dataset of its own),
else only the last JSON line, through the rules the data stage's sandbox uses. In that case a
label holds only words of the code or the columns, so it cannot carry a value. The output stays
in the record; the package never holds it."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any
from uuid import UUID

from fastapi.concurrency import run_in_threadpool
from logos_design import check
from logos_execution.forks import variants
from logos_execution.plan import run_plan

from management.core.errors import APIError
from management.workspace.data.jobs import min_cell_of
from management.workspace.execution import service
from management.workspace.exposure import OPEN, STRICT, scope_of
from management.workspace.models import Workspace
from management.workspace.record import Actor, append_record, study_reads, study_writes
from management.workspace.sandbox import disclosure

MAX_ITEMS = 50
MAX_TABLES, MAX_ROWS, MAX_COLUMNS, CELL_CHARS = 8, 100, 12, 80
#: the looks at the sealed rows no plan asked for, per design: they stay few, so that what is
#: found there can still be told from what chance gives to someone who keeps looking
SEALED_LOOKS = 5
OUTPUT_CHARS = 6000
NO_RESULT = "the code saved no result: it only looked"
#: What runs the assistant's code: the names it finds ready, so it writes the analysis only.
PRELUDE = """
import json
import numpy as np
import pandas as pd
import runfn

plan = json.load(open("plan.json"))
table = pd.read_parquet("table.parquet")
y = None
if plan.get("outcome"):
    raw = table[plan["outcome"]]
    if plan.get("kind") == "binary":
        y = (raw.astype(str) == str(plan["positive_class"])).astype(float).where(raw.notna())
    else:
        y = pd.to_numeric(raw, errors="coerce")


def predictions(config, seed=None, without=()):
    n = plan.get("train_rows")
    if not n:
        raise ValueError("predictions() scores the sealed rows; split development rows yourself")
    # a configuration of a comparison of sets of columns reads its own set only
    read = next((c.get("columns") for c in plan["configs"] if c["id"] == config), None)
    read = read or plan["features"]
    unknown = [c for c in without if c not in read]
    if unknown:
        raise ValueError(f"not a feature of the plan: {unknown}")
    x = table[[c for c in read if c not in set(without)]]
    seen = y.iloc[:n].notna()
    target = y.iloc[:n][seen]
    if plan.get("kind") == "binary":
        target = target.astype(int)
    model = runfn.build(config, plan["seed_base"] if seed is None else seed)
    # a tuned configuration searches over folds that keep each unit whole, as the harness fits
    # it: the search reads the units of the rows (I16: a GroupKFold search fitted without them
    # stopped with a ValueError, and no prediction of the locked model reached the analysis)
    # with the harness's own unit keys (``harness.unit_key``: the unit columns as text joined
    # by "|"): GroupKFold places units by their labels, so other labels make other inner folds
    # and the search may pick another setting than the locked model did (I16: codes 0..n-1
    # chose C = 1 where the locked search, on the text keys, chose C = 10)
    if hasattr(model, "cv") and plan.get("group_by"):
        keys = table[plan["group_by"]].astype(str).agg("|".join, axis=1)
        model.fit(x.iloc[:n][seen], target, groups=keys.iloc[:n][seen].to_numpy())
    else:
        model.fit(x.iloc[:n][seen], target)
    rest = x.iloc[n:]
    p = model.predict_proba(rest)[:, 1] if hasattr(model, "predict_proba") else model.predict(rest)
    return pd.DataFrame({"y": y.iloc[n:].to_numpy(), "p": p}, index=rest.index)


_folds = {}


def folds(config):
    known = [c["id"] for c in plan.get("configs") or []]
    if config not in known:
        raise ValueError(f"no configuration {config}: one of {known}")
    import os
    if config not in _folds and os.path.exists(f"pred_{config}.parquet"):
        _folds[config] = pd.read_parquet(f"pred_{config}.parquet")
    if config not in _folds:
        import shutil
        import subprocess
        import sys
        os.makedirs("run", exist_ok=True)
        for name in ("harness.py", "runfn.py", "table.parquet"):
            shutil.copy(name, os.path.join("run", name))
        # this configuration alone: the splits and seeds do not depend on the others
        only = {**plan, "configs": [c for c in plan["configs"] if c["id"] == config]}
        with open(os.path.join("run", "plan.json"), "w") as handle:
            json.dump(only, handle)
        done = subprocess.run([sys.executable, "harness.py"], cwd="run", capture_output=True,
                              text=True)
        if done.returncode:
            raise RuntimeError("the platform's harness stopped: " + done.stderr[-400:])
        path = os.path.join("run", f"pred_{config}.parquet")
        if not os.path.exists(path):
            raise RuntimeError(f"the run made no prediction with {config}")
        _folds[config] = pd.read_parquet(path)
    got = _folds[config]
    at = table.index[got["row"].to_numpy()]
    truth = None if y is None else y.loc[at].to_numpy()
    return pd.DataFrame({"repeat": got["repeat"].to_numpy(), "fold": got["fold"].to_numpy(),
                         "y": truth, "p": got["value"].to_numpy()}, index=at)


units = (
    pd.Series(pd.factorize(pd.MultiIndex.from_frame(table[plan["group_by"]].astype(str)))[0],
              index=table.index)
    if plan.get("group_by") and set(plan["group_by"]) <= set(table.columns)
    else pd.Series(np.arange(len(table)), index=table.index)
)


_intervals = []


def interval(statistic, rows=None, draws=1000, level=0.95):
    rows = table if rows is None else rows
    positions = list(pd.Series(np.arange(len(rows))).groupby(units.loc[rows.index].to_numpy())
                     .indices.values())
    rng = np.random.default_rng(plan["seed_base"])
    drawn = []
    for _ in range(draws):
        pick = rng.integers(len(positions), size=len(positions))
        try:
            drawn.append(float(statistic(rows.iloc[np.concatenate([positions[i] for i in pick])])))
        except (ValueError, ZeroDivisionError):
            continue
    drawn = np.array([d for d in drawn if np.isfinite(d)])
    if len(positions) < 2 or len(drawn) < draws / 2:
        raise ValueError("too few units, or the statistic failed on most draws: no interval")
    _intervals.append({"draws": len(drawn), "units": len(positions), "rows": len(rows)})
    return tuple(float(q) for q in np.quantile(drawn, [(1 - level) / 2, (1 + level) / 2]))


def _cell(value):
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    return str(value)


def save(items=(), notes="", tables=()):
    shown = []
    for t in tables:
        rows = t["rows"]
        rows = rows.to_dict("records") if isinstance(rows, pd.DataFrame) else list(rows)
        kept = [{str(k): _cell(v) for k, v in r.items()} for r in rows]
        for r in kept:
            if isinstance(r.get("n"), float):
                r["n"] = int(r["n"])
        shown.append({"title": str(t["title"]), "rows": kept, "x": t.get("x"), "y": t.get("y")})
    plain = []
    for item in items:
        row = dict(item)
        for key in ("estimate", "low", "high"):
            if row.get(key) is not None:
                row[key] = float(row[key])
        row["n"] = int(row["n"])
        plain.append(row)
    json.dump({"items": plain, "notes": notes, "tables": shown, "intervals": _intervals},
              open("result.json", "w"))


names = {"np": np, "pd": pd, "json": json, "plan": plan, "table": table, "y": y, "runfn": runfn,
         "predictions": predictions, "folds": folds, "units": units, "interval": interval,
         "save": save, "__name__": "__main__"}
exec(compile(open("analysis.py", encoding="utf-8").read(), "analysis.py", "exec"), names)
"""
TIMEOUT_SECONDS = 600
#: the exit code of a process the kernel killed (128 + SIGKILL)
KILLED = 137


def _printed(stdout: str, stderr: str, scope: str, columns: list[str], min_cell: int) -> Any:
    """What the code printed, as far as the model may see it."""
    if scope == OPEN:
        return (stdout + stderr)[-OUTPUT_CHARS:]
    lines = stdout.strip().splitlines()
    try:
        payload = json.loads(lines[-1]) if lines else None
    except ValueError:
        payload = None
    if payload is None:
        return "withheld: print one JSON object of counts and summary statistics on the last line"
    shown, codes = disclosure(min_cell).sift(payload, allowed=frozenset(columns))
    return shown if shown is not None else f"withheld: {', '.join(dict.fromkeys(codes))}"


def _tables(raw: Any, min_cell: int, words: frozenset[str] | None) -> list[dict[str, Any]]:
    """The tables and curves the code wrote, if each row is an aggregate; else why not."""
    if not isinstance(raw, list) or len(raw) > MAX_TABLES:
        raise ValueError(f"tables is a list of at most {MAX_TABLES}")

    def text(value: str) -> str:
        if len(value) > CELL_CHARS:
            raise ValueError(f"a text in a table has at most {CELL_CHARS} characters")
        if words is not None and not set(re.findall(r"\w+", value)) <= words:
            raise ValueError("a text in a table holds only words of the code and the column names")
        return value

    out = []
    for t in raw:
        rows, title = t.get("rows"), str(t.get("title") or "").strip()
        if not title or not isinstance(rows, list) or not 0 < len(rows) <= MAX_ROWS:
            raise ValueError(f"a table has a title and 1 to {MAX_ROWS} rows")
        columns = list(dict.fromkeys(k for r in rows for k in r))
        if len(columns) > MAX_COLUMNS:
            raise ValueError(f"a table has at most {MAX_COLUMNS} columns")
        for c in columns:
            text(c)
        for r in rows:
            n = r.get("n")
            if not isinstance(n, int) or isinstance(n, bool):
                raise ValueError(
                    "each row of a table has n, the rows of the data (not the units) it is "
                    "computed over"
                )
            if n < min_cell:
                raise ValueError(
                    f"a table row over fewer than {min_cell} rows does not leave the sandbox"
                )
            for value in r.values():
                if isinstance(value, str):
                    text(value)
                elif not (value is None or isinstance(value, (bool, int, float))):
                    raise ValueError("a cell of a table is a number or a text")
        axes = {k: t[k] for k in ("x", "y") if t.get(k)}
        if axes and (len(axes) < 2 or not set(axes.values()) <= set(columns)):
            raise ValueError("x and y name two columns of the table, or neither is given")
        out.append({"title": text(title[:CELL_CHARS]), "columns": columns, "rows": rows, **axes})
    return out


def _checked(
    raw: Any, min_cell: int, *, code: str = "", words: frozenset[str] | None = None
) -> dict[str, Any]:
    """The result the code wrote, if it is aggregates only; else why not. ``words``: what a
    label may say when the data may not reach the model. Notes are the code's own words."""
    if not isinstance(raw, dict) or not isinstance(raw.get("items"), list):
        raise ValueError("result.json must hold {'items': [...], 'notes': '...'}")
    items = raw["items"]
    tables = _tables(raw.get("tables") or [], min_cell, words)
    if len(items) > MAX_ITEMS or not (items or tables):
        raise ValueError(f"save at least one item or table, and at most {MAX_ITEMS} items")
    out = []
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("each item is an object")
        label = str(item.get("label") or "").strip()[:200]
        n = item.get("n")
        if not label or not isinstance(n, int) or isinstance(n, bool):
            raise ValueError("each item has a label and n, the rows it is computed over")
        if words is not None and not set(re.findall(r"\w+", label)) <= words:
            raise ValueError("a label holds only words of the code and the column names")
        if n < min_cell:
            raise ValueError(
                f"an item over fewer than {min_cell} rows does not leave the sandbox: n counts "
                "the rows of the data behind it, not the units"
            )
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
        if ("low" in numbers) != ("high" in numbers):
            raise ValueError("an interval has both low and high")
        if "low" in numbers and not numbers["low"] < numbers["high"]:
            raise ValueError("low and high are a computed interval: leave both out without one")
        out.append({"label": label, "n": n, **numbers})
    notes = str(raw.get("notes") or "")[:2000]
    found = {"items": out, "notes": notes if notes in code else ""}
    if drawn := _drawn(raw.get("intervals")):
        found["intervals"] = drawn
    return {**found, "tables": tables} if tables else found


def _drawn(raw: Any) -> list[str]:
    """What each call of ``interval()`` drew, in words: a reader of the code sees only its name."""
    keys = ("draws", "units", "rows")
    if not isinstance(raw, list):
        return []
    calls = [tuple(x.get(k) for k in keys) for x in raw if isinstance(x, dict)]
    return [
        f"interval(): {draws} bootstrap draws of {units} whole units, over {rows} rows"
        for draws, units, rows in dict.fromkeys(calls)
        if all(type(v) is int for v in (draws, units, rows))
    ][:MAX_ITEMS]


async def _run_once(
    app_state,
    files: dict[str, bytes],
    min_cell: int,
    scope: str = STRICT,
    columns: list[str] | None = None,
) -> tuple[Any, Any]:
    """What the code wrote to result.json, or in words why there is none; and what it printed."""
    from agents.sandbox import Manifest
    from agents.sandbox.entries import File

    from management.workspace.sandbox import client_and_options

    found = client_and_options(app_state)
    if found is None:
        return "no sandbox is available: start Docker with the data stage's image", None
    client, options = found
    session = await client.create(
        manifest=Manifest(entries={k: File(content=v) for k, v in files.items()}), options=options
    )
    try:
        async with session:
            done = await session.exec("python3 prelude.py", timeout=TIMEOUT_SECONDS)
            printed = _printed(
                done.stdout.decode("utf-8", "replace"), done.stderr.decode("utf-8", "replace"),
                scope, columns or [], min_cell,
            )  # fmt: skip
            if done.exit_code == KILLED:
                return "the code was killed: it ran out of the sandbox's memory", printed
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
                name = name if name.isidentifier() else "error"
                return f"the code stopped ({name}{where})", printed
            try:
                return json.loads((await session.read(Path("result.json"))).read()), printed
            except ValueError:
                return "the result.json the code wrote is not JSON", printed
            except Exception:  # noqa: BLE001 - no file: said, not raised
                return NO_RESULT, printed
    finally:
        try:
            await client.delete(session)
        except Exception:  # noqa: BLE001 - a session left behind is the backend's to clean
            pass


def sealed_looks_left(state: service.State, design: str) -> int:
    """How many more times the sealed rows may be looked at beside the plan: a look is an
    analysis no locked fork asked for that showed something, saved or printed."""
    seen = [
        a
        for a in state.analyses
        if a["design"] == design
        and a["part"] == "sealed"
        and not a.get("fork")
        and (a.get("result") or a.get("failure") == NO_RESULT)
    ]
    return max(0, SEALED_LOOKS - len(seen))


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
    answers: str | None = None,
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
    if part == "sealed" and state.reading is None:
        raise APIError(
            409, "NOT_READ",
            "The sealed rows are analysed only after the family is read by its locked rules: a "
            "look before that could steer how the result is told",
        )  # fmt: skip
    if part == "sealed" and not fork and not sealed_looks_left(state, design):
        raise APIError(
            409, "SEALED_LOOKS_SPENT",
            f"The sealed rows of {design} were looked at {SEALED_LOOKS} times beside the plan: "
            "go on with the development rows",
        )  # fmt: skip
    if answers and answers not in state.points():
        raise APIError(404, "NOT_FOUND", f"No point {answers} in a review of this work")
    protocol = f.protocols[design]
    member = f.member(design)
    if fork and fork not in {x.id for x in protocol.forks if x.kept}:
        raise APIError(404, "NOT_FOUND", f"{design} locked no fork {fork}")
    variant = next((v for v in variants(protocol) if v.id == fork), None)
    if variant is not None and variant.kind in ("same", "none"):
        raise APIError(409, "FORK_IS_THE_MAIN", f"{fork} is not run: {variant.why}")
    if variant is not None and variant.kind != "agent":
        raise APIError(
            409, "FORK_IS_CODES", f"the platform carries out {fork} itself: read it in the reading"
        )  # fmt: skip
    whole, development = await service._rows(
        app_state, protocol, UUID(member["data_workspace_id"]), Actor("user", user_id, "execution")
    )
    table, train_rows, read = await run_in_threadpool(
        service._table, protocol, part, whole, development
    )
    plan = run_plan(protocol, part, train_rows=train_rows)  # type: ignore[arg-type]
    files = {
        "prelude.py": PRELUDE.encode("utf-8"),
        "analysis.py": code.encode("utf-8"),
        "table.parquet": table,
        "plan.json": json.dumps(plan).encode("utf-8"),
        "runfn.py": member["run_source"].encode("utf-8"),
        "harness.py": check.sandbox_files()["harness.py"],
        **service.predictions_of(
            app_state, service.predictions_key(read["table_sha256"], plan, member["run_source"])
        ),
    }
    async with study_reads(app_state, UUID(member["data_workspace_id"])) as db:
        source = await db.get(Workspace, UUID(member["data_workspace_id"]))
        scope = STRICT if source is None else await scope_of(db, source)
        min_cell = await min_cell_of(app_state, db, UUID(member["data_workspace_id"]))
    columns = [str(c) for c in read.get("columns") or []]
    first, printed = await _run_once(app_state, files, min_cell, scope, columns)
    second = (await _run_once(app_state, files, min_cell))[0] if isinstance(first, dict) else None
    words = None
    if scope != OPEN:
        # a single digit numbers a group; a longer number could be a value
        words = frozenset(re.findall(r"\w+", " ".join([code, *columns, *"0123456789"])))
    failure = None
    result = None
    if isinstance(first, str):
        failure = first
    else:
        try:
            result = _checked(first, min_cell, code=code, words=words)
        except ValueError as error:
            failure = str(error)
    reproduced = None
    if result is not None:
        try:
            reproduced = isinstance(second, dict) and (
                _checked(second, min_cell, code=code, words=words) == result
            )
        except ValueError:
            reproduced = False
    body = {
        "family": f.ref,
        "design": design,
        "member": member["member"],
        "part": part,
        "fork": fork,
        "answers": answers or None,
        "purpose": purpose.strip()[:600],
        "code": code,
        "code_sha256": check.sha256(code),
        "table_sha256": check.sha256(table),
        "plan_sha256": check.sha256(json.dumps(plan, sort_keys=True)),
        "data": read,
        "result": result,
        "failure": failure,
        # what the code could read, by name: so a failed analysis can be written again
        "columns": columns,
        "output": printed,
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
