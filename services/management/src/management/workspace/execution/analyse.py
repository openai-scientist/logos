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

import asyncio
import json
import logging
import math
import re
from inspect import getsource
from pathlib import Path
from typing import Any
from uuid import UUID

from fastapi.concurrency import run_in_threadpool
from logos_data.cells import ids, is_class, main_unit, together, unit_codes, unit_columns
from logos_design import check
from logos_design.runfn import NO_PREPROCESSING
from logos_design.standard import alpha_of
from logos_execution.forks import variants
from logos_execution.independent import compare, platform_numbers, reported_numbers
from logos_execution.plan import run_plan
from logos_execution.results import GUESS

from management.core.errors import APIError
from management.workspace import plain
from management.workspace.data.jobs import min_cell_of
from management.workspace.execution import service
from management.workspace.exposure import OPEN, STRICT, scope_of
from management.workspace.models import Workspace
from management.workspace.record import Actor, append_record, study_reads, study_writes
from management.workspace.sandbox import disclosure

logger = logging.getLogger("management.workspace.execution")

MAX_ITEMS = 50
MAX_TABLES, MAX_ROWS, MAX_COLUMNS, CELL_CHARS = 8, 100, 12, 80
OUTPUT_CHARS = 6000
NO_RESULT = "the code saved no result: it only looked"
NO_SANDBOX = "no sandbox is available: start Docker with the data stage's image"
#: What runs the assistant's code: the names it finds ready, so it writes the analysis only.
#: the start of a line the prelude writes to stderr each time the code reads the runs' results
RESULTS_READ = "logos:results_read "

PRELUDE = (
    "\n"
    + "\n\n".join(map(getsource, (is_class, together, ids, unit_columns, unit_codes, main_unit)))
    + """
import io
import json
import os
import sys
import numpy as np
import pandas as pd
import runfn

# the runs' results reach the code only through folds(): their predictions and the harness that
# makes them again are held here, off the disk, and each read is marked as it happens, on the
# stderr this process started with
_marks = sys.stderr


def _results_read(what):
    _marks.write(chr(10) + RESULTS_READ + json.dumps(what) + chr(10))
    _marks.flush()


# the locked model fitted by the code itself, through runfn.build: marked as it happens. Not a
# read of the runs' results, but it may give their own numbers again: a finding for the person
_build = runfn.build


def _locked_build(*args, **kwargs):
    _results_read({"fitted": str(args[0] if args else kwargs.get("config_id"))})
    return _build(*args, **kwargs)


runfn.build = _locked_build


def _stderr_file():
    try:
        found = os.fstat(_marks.fileno())
        return [found.st_dev, found.st_ino]
    except (OSError, ValueError):
        return None


# what the prelude checks when the code ends: its marks still go where they went at the start
_kept = (_results_read, _marks, _locked_build, _stderr_file())


_held = {}
for _name in [n for n in os.listdir(".") if n.startswith("pred_") or n == "harness.py"]:
    with open(_name, "rb") as _handle:
        _held[_name] = _handle.read()
    os.remove(_name)

plan = json.load(open("plan.json"))
table = pd.read_parquet("table.parquet")
y = None
if plan.get("outcome"):
    raw = table[plan["outcome"]]
    if plan.get("kind") == "binary":
        y = pd.Series(is_class(raw, plan["positive_class"]).astype(float), raw.index)
        y = y.where(raw.notna())
    else:
        y = pd.to_numeric(raw, errors="coerce")


def _units():
    import ast

    body = ast.parse(_held["harness.py"]).body if plan.get("group_by") else []
    key = [n for n in body if isinstance(n, ast.FunctionDef) and n.name == "unit_key"]
    if not key:
        return None
    scope = {**globals(), "TABLE": table, "PLAN": plan}
    exec(compile(ast.Module(key, []), "harness", "exec"), scope)
    return scope["unit_key"]()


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
    model = _build(config, plan["seed_base"] if seed is None else seed)
    # a search over folds that keep each unit whole reads the units, by the harness's own key
    units = _units() if hasattr(model, "cv") else None
    groups = {} if units is None else {"groups": units.iloc[:n][seen].to_numpy()}
    model.fit(x.iloc[:n][seen], target, **groups)
    rest = x.iloc[n:]
    p = model.predict_proba(rest)[:, 1] if hasattr(model, "predict_proba") else model.predict(rest)
    return pd.DataFrame({"y": y.iloc[n:].to_numpy(), "p": p}, index=rest.index)


_folds = {}


def folds(config):
    known = [c["id"] for c in plan.get("configs") or []]
    if config not in known:
        raise ValueError(f"no configuration {config}: one of {known}")
    _results_read({"folds": config})
    if config not in _folds and f"pred_{config}.parquet" in _held:
        _folds[config] = pd.read_parquet(io.BytesIO(_held[f"pred_{config}.parquet"]))
    if config not in _folds:
        import shutil
        import subprocess
        import sys
        os.makedirs("run", exist_ok=True)
        for name in ("runfn.py", "table.parquet"):
            shutil.copy(name, os.path.join("run", name))
        with open(os.path.join("run", "harness.py"), "wb") as handle:
            handle.write(_held["harness.py"])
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
            shutil.rmtree("run", ignore_errors=True)
            raise RuntimeError(f"the run made no prediction with {config}")
        _folds[config] = pd.read_parquet(path)
        shutil.rmtree("run", ignore_errors=True)  # what the harness wrote stays off the disk
    got = _folds[config]
    at = table.index[got["row"].to_numpy()]
    truth = None if y is None else y.loc[at].to_numpy()
    return pd.DataFrame({"repeat": got["repeat"].to_numpy(), "fold": got["fold"].to_numpy(),
                         "y": truth, "p": got["value"].to_numpy()}, index=at)


units = pd.Series(np.arange(len(table)), index=table.index)
if plan.get("group_by") and set(plan["group_by"]) <= set(table.columns):
    _named = unit_columns(table, plan["group_by"], plan.get("group_together"))
    _codes = unit_codes(_named, list(_named))
    units = pd.Series(_codes[main_unit(_codes)], index=table.index)


_intervals = []


def interval(statistic, rows=None, draws=1000, level=None):
    level = 1 - plan["alpha"] if level is None else level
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
    _intervals.append({"draws": len(drawn), "units": len(positions), "rows": len(rows),
                       "level": level})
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
try:
    exec(compile(open("analysis.py", encoding="utf-8").read(), "analysis.py", "exec"), names)
finally:
    # the end of the code, marked with whether the prelude's marks were left as they were: a
    # code that ends the process or takes the stderr leaves no such mark
    _intact = (globals().get("_results_read") is _kept[0] and globals().get("_marks") is _kept[1]
               and runfn.build is _kept[2] and _stderr_file() == _kept[3])
    _kept[0]({"prelude": "finished", "intact": bool(_intact)})
""".replace("RESULTS_READ", repr(RESULTS_READ))
)
TIMEOUT_SECONDS = 600
#: the exit code of a process the kernel killed (128 + SIGKILL)
KILLED = 137


def _printed(stdout: str, stderr: str, scope: str, columns: list[str], min_cell: int) -> Any:
    """What the code printed, as far as the model may see it."""
    if scope == OPEN:
        said = stdout + stderr
        cut = len(said) - OUTPUT_CHARS
        return said if cut <= 0 else f"[the first {cut} characters are cut]\n{said[cut:]}"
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
    said = str(raw.get("notes") or "")
    notes = said if said in code else ""
    if said and not (items or tables or notes):
        raise ValueError(
            "the notes hold values the code filled in, and notes are fixed words of the code: "
            "save each number as an item (label, n, estimate)"
        )
    if len(items) > MAX_ITEMS or not (items or tables or notes):
        raise ValueError(f"save an item, a table or notes, and at most {MAX_ITEMS} items")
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
    found = {"items": out, "notes": notes}
    if drawn := _drawn(raw.get("intervals")):
        found["intervals"] = drawn
    return {**found, "tables": tables} if tables else found


def _drawn(raw: Any) -> list[str]:
    """What each call of ``interval()`` drew, in words: a reader of the code sees only its name."""
    keys = ("draws", "units", "rows", "level")
    if not isinstance(raw, list):
        return []
    calls = [tuple(x.get(k) for k in keys) for x in raw if isinstance(x, dict)]
    return [
        f"interval(): {draws} bootstrap draws of {units} whole units, over {rows} rows, "
        f"for a {level:.4g} interval"
        for draws, units, rows, level in dict.fromkeys(calls)
        if all(type(v) is int for v in (draws, units, rows)) and type(level) is float
    ][:MAX_ITEMS]


async def _run_once(
    app_state,
    files: dict[str, bytes],
    min_cell: int,
    scope: str = STRICT,
    columns: list[str] | None = None,
) -> tuple[Any, Any, list[Any], int | None]:
    """What the code wrote to result.json, or in words why there is none; what it printed; what
    of the runs' results it read (the prelude's marks, taken out of what it printed); and the
    code's exit code (None: it did not run)."""
    from management.workspace.sandbox import client_and_options, opened

    found = client_and_options(app_state)
    if found is None:
        return NO_SANDBOX, None, [], None
    async with opened(found, files) as session:
        done = await session.exec("python3 prelude.py", timeout=TIMEOUT_SECONDS)
        stderr, read = marks(done.stderr.decode("utf-8", "replace"))
        printed = _printed(
            done.stdout.decode("utf-8", "replace"), stderr, scope, columns or [], min_cell,
        )  # fmt: skip
        return (await _outcome(session, done, stderr)), printed, read, done.exit_code


def _is_read(mark: Any) -> bool:
    return isinstance(mark, dict) and "folds" in mark


def watch(runs: list[list[Any]], *, ran: bool = True) -> dict[str, Any]:
    """What the prelude saw beside the reads of the runs' results, over the runs of one analysis:
    the configurations whose locked model the code fitted itself (``runfn.build``), whether the
    prelude reached the end of the code with its marks as they were, and the findings this
    makes. A code that fits the locked model may give the runs' own numbers again; a prelude
    that did not finish, or whose marks were changed, may have missed a read. Each is said, for
    the person to judge: none refuses the analysis."""
    fitted = sorted({str(m["fitted"]) for one in runs for m in one
                     if isinstance(m, dict) and "fitted" in m})  # fmt: skip
    ends = [[m for m in one if isinstance(m, dict) and m.get("prelude") == "finished"]
            for one in runs]  # fmt: skip
    finished = all(ends) if ran and runs else None
    intact = None if not finished else all(m.get("intact") is True for e in ends for m in e)
    findings = []
    broken = [m["unreadable"] for one in runs for m in one
              if isinstance(m, dict) and "unreadable" in m]  # fmt: skip
    if broken:
        findings.append(
            f"{len(broken)} mark(s) of the prelude could not be read (the code wrote into or "
            f"beside them: {broken[0]!r}): what it marked read may be incomplete"
        )  # fmt: skip
    if fitted:
        findings.append(
            f"the code fitted the locked model itself (runfn.build: {', '.join(fitted)}), not "
            "through folds(): it may give the runs' own numbers again, so it may have seen a "
            "result the record does not mark as seen; whether it did is for the person to judge"
        )  # fmt: skip
    if finished is False:
        findings.append(
            "the prelude did not reach the end of the code (the code ended the process, or was "
            "stopped, or took the stderr its marks go to): what it marked read may be incomplete"
        )  # fmt: skip
    elif intact is False:
        findings.append(
            "the code changed the prelude's marks (its marking function, its stderr or "
            "runfn.build): what it marked read may be incomplete"
        )  # fmt: skip
    return {"locked_model_fitted": fitted,
            "prelude": None if finished is None else {"finished": finished, "intact": intact},
            "findings": findings}  # fmt: skip


def marks(stderr: str) -> tuple[str, list[Any]]:
    """What the code printed to stderr, and what of the runs' results the prelude marked read."""
    # the prelude starts each mark on a line of its own, whatever the code printed before it
    mark = re.compile(r"\n" + re.escape(RESULTS_READ) + r"(.*)\r?\n")
    return mark.sub("", stderr), [_mark(x) for x in mark.findall(stderr)]


def _mark(text: str) -> Any:
    """One mark of the prelude; one that does not read (the code wrote in the middle of it, or
    wrote a line of its own that looks like one) is kept as unreadable, a finding of ``watch``."""
    try:
        return json.loads(text)
    except (ValueError, RecursionError):  # a line nested too deep is no mark either
        return {"unreadable": text[:200]}


async def _outcome(session, done, stderr: str) -> Any:
    """What the code left: its result.json, or in words why there is none."""
    if done.exit_code == KILLED:
        return "the code was killed: it ran out of the sandbox's memory"
    if done.exit_code != 0:
        # the last line names the error; its message may quote data, so only its type
        # and the line of analysis.py it was raised on
        lines = stderr.strip().splitlines()
        name = (lines[-1] if lines else "").split(":", 1)[0].strip()
        name = name.rsplit(".", 1)[-1]
        at = [
            x.split("line ", 1)[1].split(",", 1)[0]
            for x in lines
            if x.strip().startswith("File ") and 'analysis.py", line ' in x
        ]
        where = f" at line {at[-1]}" if at and at[-1].isdigit() else ""
        name = name if name.isidentifier() else "error"
        return f"the code stopped ({name}{where})"
    try:
        return json.loads((await session.read(Path("result.json"))).read())
    except ValueError:
        return "the result.json the code wrote is not JSON"
    except Exception:  # noqa: BLE001 - no file: said, not raised
        return NO_RESULT


def sealed_looks(state: service.State, design: str) -> int:
    """How many times the sealed rows were looked at beside the plan: a look is an analysis that
    showed something, saved or printed, also when its code then stopped. The first one of each
    locked fork is the plan's own."""
    shown = [
        a
        for a in state.analyses
        if a["design"] == design
        and a["part"] == "sealed"
        and (a.get("result") or a.get("output") or a.get("failure") == NO_RESULT)
    ]
    planned = {a["fork"] for a in shown if a.get("fork")}
    return len(shown) - len(planned)


def reads_the_runs(code: str) -> bool:
    """Whether the code names ``folds(config)``: a check before it runs, so the record says so
    even when the code fails before the call. What it reads at run time is the prelude's marks
    (``RESULTS_READ``): ``folds`` under any name, through getattr or the namespace, is marked
    when called, and the runs' predictions and harness are held off the disk, so there is no file
    of theirs to open. Beside the reads (``watch``): a fit of the locked model through
    ``runfn.build`` is marked as it happens, and the prelude marks the end of the code with
    whether its marks were left as they were (its marking function, its stderr, ``runfn.build``);
    a missing or changed end is a finding. What no mark can catch, code that fits the same model
    without ``runfn.build`` (from ``plan.json``) or that deceives the prelude (it runs in the same
    process, so it can silence a mark and write its end as if nothing happened), the platform's
    own check catches from outside (``independent_check``) when the analysis reports the runs'
    numbers."""
    return re.search(r"\bfolds\s*\(", code) is not None


#: why the check waits: the numbers it compares with are the frozen run's
PENDING = (
    "the locked run of these rows has frozen no result yet: the platform compares when it does"
)


def independent_check(analysis: dict[str, Any], frozen: dict[str, Any] | None) -> dict[str, Any]:
    """The platform's own check of what an analysis reported, made outside its process: its
    numbers set beside the locked plan's own scoring of the same rows, the frozen run's
    (``logos_execution.independent``). It reuses the run, so it fits nothing again: what it
    costs is a comparison of numbers, a few milliseconds, 0.03 s for the largest report (9,600
    table cells against 1,000 numbers of the run), off the event loop. ``status``: ``found`` (the
    analysis reported the runs' numbers, past chance), ``not_found``, ``pending`` (no frozen run
    yet: compared when it lands) or ``not_run`` (``why`` says why). ``unmarked``: found though
    the prelude marked no read of the runs' results, so the record counts the analysis as
    having seen them. The numbers of record stay the frozen run's (``of_record``), never the
    analysis's."""
    marked = bool(analysis.get("results_read"))
    if frozen is None or "result" not in frozen:
        return {"status": "pending", "why": PENDING, "marked": marked, "unmarked": False}
    of_record = {
        "record_seq": frozen.get("seq"),
        "result_sha256": frozen.get("result_sha256"),
        "plan_sha256": frozen.get("plan_sha256"),
        "scored_by": "the platform's harness and scorer, in a sandbox the analysis never ran in",
    }
    base = {"marked": marked, "unmarked": False, "of_record": of_record}
    if (frozen.get("data") or {}).get("table_sha256") != (analysis.get("data") or {}).get(
        "table_sha256"
    ):
        why = "the frozen run read other rows than the analysis: nothing to compare"
        return {**base, "status": "not_run", "why": why}
    reported = reported_numbers(analysis.get("result"), analysis.get("output"))
    if not reported:
        return {**base, "status": "not_run", "why": "the analysis reported no number to compare"}
    # the configurations that learn nothing score from the outcome alone: never compared
    skip = {GUESS} | {
        c["id"] for c in (frozen.get("plan") or {}).get("configs") or []
        if c.get("model") in NO_PREPROCESSING
    }  # fmt: skip
    folds = (frozen.get("shown") or {}).get("folds") or {}
    alpha = alpha_of(frozen.get("plan") or {})
    found = compare(reported, platform_numbers(frozen["result"], folds, skip, alpha))
    return {**base, **found, "status": "found" if found["found"] else "not_found",
            "unmarked": bool(found["found"] and not marked)}  # fmt: skip


def check_finding(check: dict[str, Any]) -> list[str]:
    """What the check says for the person, when the analysis gave the runs' numbers unmarked."""
    if not check.get("unmarked"):
        return []
    first = check["matches"][0]
    return [
        f"the analysis reported {check['matched']} number(s) the locked runs scored too (e.g. "
        f"{first['reported']} = {first['value']:.6g}, the runs' {first['platform']}), more than "
        f"chance gives (p = {check['p_value']:.2g}), though no read of the runs' results was "
        "marked: the platform counts it as having seen them. The numbers of record are the "
        f"frozen run's (record #{check['of_record']['record_seq']})"
    ]


async def check_pending(
    app_state, workspace_id: UUID, design: str | None = None, part: str | None = None
) -> int:
    """Compare the analyses (of ``design`` on ``part``, or every one) that waited for their
    frozen run, once it is there: called by the run as it ends (in its background task), by an
    analysis right after it is recorded, and before the family is read or packaged, so none is
    left pending. The comparison runs before the lock; each result is written under it, only for
    an analysis still pending then, so two callers never write it twice. How many it wrote."""
    async with study_reads(app_state, workspace_id) as db:
        workspace = await db.get(Workspace, workspace_id)
        state = await service.state_of(db, workspace)
    if state.family is None:
        return 0
    todo = [
        (a, state.done[(a["design"], a["part"])])
        for a in state.analyses
        if _pending(a) and (design is None or (a["design"], a["part"]) == (design, part))
        and "result" in state.done.get((a["design"], a["part"]), {})
    ]  # fmt: skip
    checks = {a["seq"]: await run_in_threadpool(independent_check, a, frozen) for a, frozen in todo}
    if not checks:
        return 0
    written = 0
    async with study_writes(app_state, workspace_id) as db:
        held = await db.get(Workspace, workspace_id, with_for_update=True, populate_existing=True)
        now = await service.state_of(db, held)
        still = {a["seq"]: a for a in now.analyses if _pending(a)}
        for seq, check in checks.items():
            if seq not in still:
                continue
            a = still[seq]
            await append_record(
                db, workspace_id, kind=service.CHECKED, actor_kind="platform",
                actor_user_id=None, actor_label="execution",
                payload={"family": now.family.ref, "design": a["design"], "part": a["part"],
                         "analysis": seq, "independent_check": check,
                         "findings": check_finding(check),
                         "summary": "The platform checked an analysis against the "
                         f"frozen run: {check['status']}."},
            )  # fmt: skip
            written += 1
    return written


def _pending(analysis: dict[str, Any]) -> bool:
    return (analysis.get("independent_check") or {}).get("status") == "pending"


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
        raise APIError(409, "NO_FAMILY", "The researcher accepts a link from Design first")
    if design not in f.protocols:
        held = ", ".join(f.protocols)
        raise APIError(404, "NOT_FOUND", f"No design {design} in the family: one of {held}")
    if part == "sealed" and (state.seal is None or design not in f.confirms):
        raise APIError(
            409, "SEAL_CLOSED",
            "The sealed rows are read only once the researcher opened them, and only for a "
            "design that confirms there: use part development",
        )  # fmt: skip
    if part == "sealed" and state.reading is None:
        raise APIError(
            409, "NOT_READ",
            "The sealed rows are analysed only after the family is read by its locked rules: a "
            "look before that could steer how the result is told. Use part development until then",
        )  # fmt: skip
    protocol = f.protocols[design]
    member = f.member(design)
    if fork and fork not in (kept := [x.id for x in protocol.forks if x.kept]):
        there = f"one of {', '.join(kept)}, or none" if kept else "leave it out"
        raise APIError(404, "NOT_FOUND", f"{design} locked no fork {fork}: {there}")
    told = {}
    planned = next((v for v in variants(protocol) if v.id == fork), None)
    if planned is not None and planned.kind != "agent":
        # one the platform settles itself keeps the platform's result
        read = "read its result with execution_read (part overview, name forks)"
        why = planned.why if planned.kind in ("same", "none") else read
        told = {"next": f"Kept as an exploration beside {fork}, which the platform settles: {why}"}
        fork = None
    precheck = reads_the_runs(code)
    if precheck:
        # the out-of-fold predictions of the runs are their result: reading them is seeing it
        await service.results_seen(app_state, workspace.id, state, "execution_analyse",
                                   Actor("agent", user_id, actor_label))  # fmt: skip
    whole, development = await service._rows(
        app_state, protocol, UUID(member["data_workspace_id"]), Actor("user", user_id, "execution")
    )
    table, train_rows, read = await run_in_threadpool(
        service._table, protocol, part, whole, development
    )
    plan = run_plan(protocol, part, train_rows=train_rows)  # type: ignore[arg-type]
    # the run's predictions and the check against it are held by the run's own table; the
    # assistant looks at these rows with every column the plan could have read beside it
    hidden = await service.concealed(
        app_state, protocol, UUID(member["data_workspace_id"]), Actor("user", user_id, "execution")
    )
    leaking = protocol.data.leaking()
    beside = [
        c.name
        for c in protocol.data.columns
        if c.name not in leaking and c.name in whole.columns and c.name not in hidden
    ]
    seen, _, wide = await run_in_threadpool(
        service._table, protocol, part, whole, development, beside
    )
    read = {**read, "columns": wide["columns"]}
    files = {
        "prelude.py": PRELUDE.encode("utf-8"),
        "analysis.py": code.encode("utf-8"),
        "table.parquet": seen,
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
        if hidden.intersection(wide["columns"]):  # the plan itself reads one: aggregates only
            scope = STRICT
        min_cell = await min_cell_of(app_state, db, UUID(member["data_workspace_id"]))
    columns = [str(c) for c in read.get("columns") or []]
    # twice, side by side, each in a sandbox of its own: the two must give the same numbers
    (first, printed, marked, exit_code), (second, _, again, _) = await asyncio.gather(
        _run_once(app_state, files, min_cell, scope, columns),
        _run_once(app_state, files, min_cell),
    )
    runs_marked = [marked, again]
    read_runs = []
    for one in runs_marked:
        read_runs += [x for x in one if _is_read(x) and x not in read_runs]
    watched = watch(runs_marked, ran=not (isinstance(first, str) and first.startswith(NO_SANDBOX)))
    if read_runs and not precheck:
        # read at run time, whatever the code calls it: recorded before the analysis, so the
        # analysis itself counts as after the results were seen
        await service.results_seen(app_state, workspace.id, state, "execution_analyse",
                                   Actor("agent", user_id, actor_label))  # fmt: skip
    words = None
    if scope != OPEN:
        # a single digit numbers a group; a longer number could be a value
        words = frozenset(re.findall(r"\w+", " ".join([code, *columns, *"0123456789"])))
    failure = None
    result = None
    # how the analysis stopped, when it did: the code broke or saved nothing (``error``), or a
    # rule of the platform held its result back (``refusal``)
    stopped_by = None
    if isinstance(first, str):
        failure = first
        stopped_by = "unavailable" if first.startswith(NO_SANDBOX) else "error"
    else:
        try:
            result = _checked(first, min_cell, code=code, words=words)
        except ValueError as error:
            failure = str(error)
            stopped_by = "refusal"
    reproduced = None
    if result is not None:
        try:
            reproduced = isinstance(second, dict) and (
                _checked(second, min_cell, code=code, words=words) == result
            )
        except ValueError:
            reproduced = False
    # the platform's own check, outside the code's process: did the analysis report the runs'
    # numbers? Against the frozen run of these rows, read again now that the code has run
    async with study_reads(app_state, workspace.id) as db:
        now = await service.state_of(db, workspace)
    platform = await run_in_threadpool(
        independent_check,
        {"result": result, "output": printed, "data": read, "results_read": read_runs},
        now.done.get((design, part)),
    )
    if platform["unmarked"] and not (read_runs or precheck):
        await service.results_seen(app_state, workspace.id, state, "execution_check",
                                   Actor("platform", None, "execution"))  # fmt: skip
    watched["findings"] = [*watched["findings"], *check_finding(platform)]
    body = {
        "family": f.ref,
        "design": design,
        "member": member["member"],
        "part": part,
        "fork": fork,
        "purpose": purpose.strip(),
        "code": code,
        "code_sha256": check.sha256(code),
        "table_sha256": check.sha256(seen),
        "plan_sha256": service.plan_sha256(plan),
        "data": read,
        "result": result,
        "failure": failure,
        "exit_code": exit_code,
        "stopped_by": stopped_by,
        # what the code could read, by name: so a failed analysis can be written again
        "columns": columns,
        "output": printed,
        # what of the runs' results the code read, as the prelude marked it at run time
        "results_read": read_runs,
        # what else the prelude saw at run time: the locked model fitted by the code itself, and
        # whether its marks were left as they were; each a finding, never a refusal
        **watched,
        # the platform's own check of the numbers reported, against the frozen run
        "independent_check": platform,
        "plan_keys": sorted(plan),
        "reproduced": reproduced,
        "level": "exploration",
        "summary": f"An analysis on {plain.PART[part]}: {purpose[:80]}",
    }
    async with study_writes(app_state, workspace.id) as db:
        row = await append_record(
            db, workspace.id, kind=service.ANALYSIS, payload=body, actor_kind="agent",
            actor_user_id=user_id, actor_label=actor_label,
        )  # fmt: skip
    if platform["status"] == "pending":
        # the run may have frozen while this was written: the run's own check came too early
        try:
            await check_pending(app_state, workspace.id, design, part)
        except Exception:  # noqa: BLE001 - left pending: the reading and the package check again
            logger.warning("execution check after analysis %s failed", row.seq, exc_info=True)
    return {**body, **told, "seq": row.seq}
