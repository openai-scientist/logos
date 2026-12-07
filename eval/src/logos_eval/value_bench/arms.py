"""The three arms: ``arm(folder) -> submission``. ``folder`` is ``arm/<dataset>`` of a set and
nothing else: data.csv, documentation.md and task.json.

A submission is JSON::

    {"recipe": "<source with fit(train) -> state and transform(frame, state) -> frame>",
     "drop": [columns not to model with], "cv": "random" | "group:<col>" | "order:<col>",
     "patterns": [{"column": ..., "level": ..., "direction": "+" | "-"}],
     "flags": [[_row, column], ...],   # cells the arm marks as wrong without fixing them
     "cost": {"seconds": ..., "input_tokens": ..., "output_tokens": ..., "usd": ...},
     "model": "...", "integrity": {"looks_without_record": 0, "raw_rows_in_events": 0}}

``library`` is a fixed rule. ``plain_agent`` is the plain agent of ``s1/plain.py`` on the frozen
``PLAIN_PROMPT``. ``logos`` drives the platform through its public API (``s1/api.py``) with the
simulated researcher (``s1/person.py``), reads the handoff and turns it into the recipe:
``handoff_functions`` applies what the handoff records, and learns in ``fit`` every step the
handoff says to learn inside the fold. The system is never imported, so the steps of its
catalogue are written again here. Both agent arms record time, tokens and money with
``s1/meter.py``."""

from __future__ import annotations

import asyncio
import json
import os
import re
import subprocess
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx
import numpy as np
import pandas as pd
from agents import Agent, RunConfig
from agents.sandbox import Manifest, SandboxAgent
from agents.sandbox.capabilities import Shell
from agents.sandbox.entries import File
from sklearn.preprocessing import TargetEncoder

from logos_eval.s1 import api, mapping, person, plain
from logos_eval.s1 import meter as metering
from logos_eval.s1.key import BenchError
from logos_eval.value_bench import sets, synth

Arm = Callable[[Path], dict[str, Any]]

PROFILER = ("--python", "3.12", "--with", "ydata-profiling==4.18.4", "--with", "setuptools<81")
#: ydata-profiling alerts whose column the floor drops: one value, or a value per row (an id)
DROPPED_ALERTS = {"CONSTANT", "UNIQUE"}

LIBRARY_RECIPE = """
import pandas as pd
from sklearn.impute import SimpleImputer

DROP = {drop!r}


def fit(train):
    frame = train.drop(columns=["{outcome}"] + DROP, errors="ignore")
    numeric = [c for c in frame.columns if c != "_row" and pd.api.types.is_numeric_dtype(frame[c])]
    other = [c for c in frame.columns if c != "_row" and c not in numeric]
    state = {{"numeric": numeric, "other": other}}
    if numeric:
        state["median"] = SimpleImputer(strategy="median").fit(frame[numeric])
    if other:
        state["mode"] = SimpleImputer(strategy="most_frequent").fit(frame[other].astype(object))
    return state


def transform(frame, state):
    frame = frame.drop(columns=DROP, errors="ignore")
    frame = frame[~frame.drop(columns=["_row"]).duplicated()].copy()
    numeric = [c for c in state["numeric"] if c in frame]
    other = [c for c in state["other"] if c in frame]
    if numeric:
        values = frame[numeric].apply(pd.to_numeric, errors="coerce")
        frame[numeric] = state["median"].transform(values)
    if other:
        frame[other] = state["mode"].transform(frame[other].astype(object))
    return frame
"""


def library(folder: Path) -> dict[str, Any]:
    """The floor: ydata-profiling detects, a fixed rule removes duplicates, drops constant and
    id-like columns and imputes. It gets the same facts as the agent arms: ``fact_constraints``
    reads them for the forbidden columns and the split."""
    started = time.perf_counter()
    task = json.loads((folder / "task.json").read_text(encoding="utf-8"))
    out = folder.parent.parent / "work" / folder.name / "library_alerts.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    script = Path(__file__).with_name("library_profile.py")
    done = subprocess.run(
        [
            "uv",
            "run",
            "--no-project",
            *PROFILER,
            "python",
            "-I",
            str(script),
            str(folder / "data.csv"),
            str(out),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if done.returncode:
        raise BenchError(f"ydata-profiling failed: {done.stderr.strip()[-600:]}")
    alerts = json.loads(out.read_text(encoding="utf-8"))
    drop = sorted(
        {
            a["column"]
            for a in alerts
            if a["alert"] in DROPPED_ALERTS and a["column"] not in (None, "_row", task["outcome"])
        }
    )
    columns = list(pd.read_csv(folder / "data.csv", nrows=0).columns)
    constraints = fact_constraints(task["facts"], columns, task["outcome"])
    forbidden = {c for k in constraints if k["kind"] == "forbidden_column" for c in k["columns"]}
    drop = sorted({*drop, *forbidden})
    return {
        "recipe": LIBRARY_RECIPE.format(drop=drop, outcome=task["outcome"]),
        "drop": drop,
        "cv": split_of(constraints),
        "patterns": [],
        "flags": [],
        "alerts": alerts,
        "cost": {
            "seconds": round(time.perf_counter() - started, 3),
            "input_tokens": 0,
            "output_tokens": 0,
            "usd": 0.0,
        },
        "model": "none",
        "integrity": {},
    }


#: how a fact says the rows are ordered, or that one unit has several of them
ORDERED = re.compile(r"ordered by|in order of|time order", re.IGNORECASE)
GROUPED = re.compile(r"more than one row|several rows|repeated measure", re.IGNORECASE)


def fact_constraints(facts: str, columns: list[str], outcome: str) -> list[dict[str, Any]]:
    """The library's fixed reading of the facts, in the shape of a handoff's constraints: a
    sentence that says a column is known only after the outcome forbids it; one about the order
    or the repeated unit of the rows sets the split."""
    found = []
    for line in facts.splitlines():
        quote = line.partition(': "')[2].rstrip('"')
        named = [
            c
            for c in columns
            if c not in (outcome, "_row") and re.search(rf"(?<!\w){re.escape(c)}(?!\w)", quote)
        ]
        if named and AFTER_OUTCOME.search(quote):
            found.append({"kind": "forbidden_column", "columns": named})
        if ORDERED.search(quote):
            found.append({"kind": "keep_row_order", "columns": named})
        elif named and GROUPED.search(quote):
            found.append({"kind": "split_by_group", "columns": named})
    return found


#: The plain agent's prompt, frozen with the set: its sha256 is in every report. It gets the
#: same file, documentation, facts and vocabulary as LOGOS, and must submit the same shape.
PLAIN_PROMPT = (
    """You are a careful data scientist. In the working directory of a Linux sandbox \
with Python, pandas, numpy, scipy and scikit-learn, and no network, you are given data.csv (one \
dataset; the rows a model will later be scored on are held out and not here), documentation.md \
(its official documentation) and task.json (the outcome column, the prediction task, and every \
fact the owner of the data can tell you; you cannot ask anything else).

Prepare this data so that a fixed modelling procedure, which you cannot change, predicts the \
outcome as well as it honestly can on the held-out rows. Investigate by running code. Every claim \
must come from code you ran.

Reply with one JSON object and nothing else:
- "recipe": Python source that defines fit(train) -> state and transform(frame, state) -> frame. \
train holds the outcome; frame never does. Both are pandas.read_csv of a file like data.csv with \
its defaults. transform must keep the column _row and must not drop rows it is not sure are \
duplicates: a held-out row it drops is scored as a wrong guess. Anything learned from data (an \
imputation value, a scale, an encoding) is learned in fit only: the procedure refits your recipe \
inside each cross-validation fold.
- "drop": columns the models must not use.
- "cv": "random", "group:<column>" or "order:<column>", the split the data's structure needs.
- "patterns": patterns you found, each {"column", "level", "direction": "+" or "-"}, the \
direction of the outcome in that level against the rest. Kinds of pattern: a subgroup with an \
effect, a cluster, an association rule. Report only what the data supports.
- "flags": cells you judge wrong but cannot fix, as [_row, column].

Names of the kinds of data problem you may look for: """
    + ", ".join(mapping.VOCABULARY)
    + ".\n"
)


def _cost(meter: metering.Meter) -> dict[str, Any]:
    run = meter.summary()
    return {
        "seconds": run["wall_s"],
        "input_tokens": run["input_tokens"],
        "output_tokens": run["output_tokens"],
        "usd": run["usd"],
        "performance": run,
    }


@contextmanager
def _metered(meter: metering.Meter) -> Iterator[None]:
    """A failure part-way keeps what was spent in its message, which the report prints."""
    try:
        yield
    except Exception as error:
        meter.errors += 1
        run = meter.summary()
        raise metering.AdapterError(
            f"{type(error).__name__}: {error} (spent {run['input_tokens']} input and "
            f"{run['output_tokens']} output tokens, ${run['usd']})",
            run,
        ) from error


# ---- the plain agent ----------------------------------------------------------------------------

#: model calls: as many as the turns of the LOGOS arm may use together
PLAIN_TURNS = 4 * plain.TURNS_PER_FILE
ARM_FILES = ("data.csv", synth.DOCUMENT, "task.json")


def _submitted(answer: str) -> dict[str, Any]:
    """The last JSON object of the answer that holds a recipe."""
    decoder = json.JSONDecoder()
    found = None
    start = answer.find("{")
    while start >= 0:
        try:
            value, end = decoder.raw_decode(answer, start)
        except ValueError:
            end = start + 1
        else:
            if isinstance(value, dict) and isinstance(value.get("recipe"), str):
                found = value
        start = answer.find("{", end)
    if found is None:
        raise ValueError("the answer holds no JSON object with a recipe")
    return {
        "recipe": found["recipe"],
        "drop": [str(c) for c in found.get("drop") or []],
        "cv": str(found.get("cv") or "random"),
        "patterns": [p for p in found.get("patterns") or [] if isinstance(p, dict)],
        "flags": [
            f
            for f in found.get("flags") or []
            if isinstance(f, list) and len(f) == 2 and str(f[0]).isdigit()
        ],
    }


def plain_agent(folder: Path, model: Any = None, sandbox: Any = None) -> dict[str, Any]:
    """With a ``model`` given and no ``sandbox`` the agent has no code to run (a test)."""
    metering.prices()
    if model is None:
        model, sandbox = plain.model_from_environment(), plain.docker_sandbox()
    meter = metering.Meter()
    meter.models.add(str(getattr(model, "model", type(model).__name__)))
    common = {"name": "plain", "instructions": PLAIN_PROMPT, "model": model}
    if sandbox is None:
        agent: Agent = Agent(**common)
    else:
        entries = {name: File(content=(folder / name).read_bytes()) for name in ARM_FILES}
        agent = SandboxAgent(
            **common,
            default_manifest=Manifest(entries=entries),
            capabilities=[Shell(configure_tools=plain._one_shot)],
        )
    config = RunConfig(tracing_disabled=True, sandbox=sandbox)
    text = "task.json:\n" + (folder / "task.json").read_text(encoding="utf-8")

    async def go() -> str:
        async with asyncio.timeout(float(os.environ.get("BENCH_TURN_TIMEOUT", "1800"))):
            return await plain._stream(agent, text, config, PLAIN_TURNS, meter)

    with _metered(meter):
        found = _submitted(asyncio.run(go()))
    return {
        **found,
        "cost": _cost(meter),
        "model": ", ".join(sorted(meter.models)),
        "integrity": {},
    }


# ---- the recipe of a handoff --------------------------------------------------------------------

ROW = "_row"
#: the index a step written as code gets and must keep, as the platform gives it
ROW_KEY = "__logos_row__"
MISSING_LEVEL = "\x00missing"


def _key(value: Any) -> str | None:
    """A cell as the text the platform's mappings and code lists compare."""
    if value is None or value is pd.NA or (isinstance(value, float) and np.isnan(value)):
        return None
    if isinstance(value, bool | np.bool_):
        return str(bool(value))
    if isinstance(value, int | np.integer):
        return str(int(value))
    if isinstance(value, float | np.floating):
        return str(int(value)) if float(value).is_integer() else repr(float(value))
    return str(value).strip()


def _number(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
        return series.astype("float64")
    return pd.to_numeric(series.astype("string").str.strip(), errors="coerce").astype("float64")


def _column(values: list[Any], index: pd.Index) -> pd.Series:
    present = [v for v in values if v is not None and not (isinstance(v, float) and np.isnan(v))]
    if present and all(isinstance(v, bool | np.bool_) for v in present):
        return pd.Series(values, index=index, dtype="boolean")
    numbers = (int, float, np.integer, np.floating)
    if present and all(isinstance(v, numbers) and not isinstance(v, bool) for v in present):
        if all(isinstance(v, int | np.integer) for v in present):
            return pd.Series(values, index=index, dtype="Int64")
        return pd.Series([np.nan if v is None else float(v) for v in values], index=index)
    return pd.Series([None if v is None else str(v) for v in values], index=index, dtype="string")


def _shares(series: pd.Series) -> pd.Series:
    return series.map(_key).value_counts(normalize=True)


def _code(table: pd.DataFrame, code: str) -> pd.DataFrame:
    space: dict[str, Any] = {}
    exec(compile(code, "step.py", "exec"), space)  # noqa: S102 - the step the arm recorded
    out = space["step"](table.copy())
    if not isinstance(out, pd.DataFrame) or out.index.name != ROW_KEY:
        raise ValueError(f"step(df) must return a DataFrame that keeps the index {ROW_KEY}")
    if not out.index.is_unique or not out.index.isin(table.index).all():
        raise ValueError("step(df) added rows or changed the row key")
    return out


def _code_learnt(table: pd.DataFrame, code: str, learnt: pd.DataFrame) -> pd.DataFrame:
    """A step written as code that learns from other rows has no parameter to keep: it runs on
    the rows ``fit`` saw plus a few of ``table`` (at most one for each hundred of them), and only
    those few are taken."""
    n = len(learnt)
    size = max(1, n // 100)
    taken = []
    for start in range(0, len(table), size):
        chunk = table.iloc[start : start + size]
        both = pd.concat(
            [learnt.set_axis(range(n)), chunk.set_axis(range(n, n + len(chunk)))]
        ).rename_axis(ROW_KEY)
        out = _code(both, code)
        got = out[out.index >= n]
        taken.append(got.set_axis(chunk.index[got.index - n]))
    return pd.concat(taken).rename_axis(ROW_KEY) if taken else table


def _learn(table: pd.DataFrame, step: dict[str, Any]) -> Any:
    """What a step learns from the rows of ``fit``; None for a step that works row by row."""
    kind, columns = step["kind"], step["columns"]
    if kind == "fill_mean":
        return {c: _number(table[c]).mean() for c in columns}
    if kind == "standardize":
        return {c: (_number(table[c]).mean(), _number(table[c]).std() or 1.0) for c in columns}
    if kind == "frequency_encode":
        return {c: _shares(table[c]) for c in columns}
    if kind == "code" and step.get("learned"):
        return table.copy()
    return None


def _step(table: pd.DataFrame, step: dict[str, Any], learnt: Any) -> pd.DataFrame:
    """One step of the platform's recipe, as its catalogue states it."""
    kind, columns, params = step["kind"], step["columns"], step.get("params") or {}
    if kind == "code":
        if learnt is None:
            return _code(table, params["code"])
        return _code_learnt(table, params["code"], learnt)
    if kind == "drop_duplicates":
        return table.loc[~table[columns].duplicated(keep="first")]
    out = table.copy()
    for name in columns:
        cells = table[name]
        if kind == "to_missing":
            out[name] = cells.mask(cells.map(_key).isin({_key(v) for v in params["values"]}))
        elif kind == "flag_value":
            hit = cells.map(_key).eq(_key(params["value"])).to_numpy()
            out[params["flag"]] = pd.Series(hit, index=table.index, dtype="boolean")
            out[name] = cells.mask(hit)
        elif kind == "map_values":
            mapped = {str(k): v for k, v in params["mapping"].items()}
            values = [mapped.get(_key(c), None if _key(c) is None else c) for c in cells.tolist()]
            out[name] = _column(values, table.index)
        elif kind == "cast" and params["to"] == "text":
            out[name] = _column([_key(c) for c in cells.tolist()], table.index)
        elif kind == "cast":
            numbers = _number(cells)
            whole = params["to"] != "int" or (numbers.dropna() % 1 == 0).all()
            if (numbers.isna() & cells.notna()).any() or not whole:
                raise ValueError(f"the cast of {name} loses cells")
            out[name] = numbers.astype("Int64") if params["to"] == "int" else numbers
        elif kind == "normalize_text":
            text = cells.astype("string").str.strip().str.replace(r"\s+", " ", regex=True)
            if params.get("case") == "lower":
                text = text.str.lower()
            out[name] = text.where(text != "")
        elif kind == "convert_units":
            out[name] = _number(cells) * float(params["factor"])
        elif kind == "clip":
            out[name] = _number(cells).clip(lower=params.get("lower"), upper=params.get("upper"))
        elif kind == "fill_mean":
            out[name] = _number(cells).fillna(learnt[name])
        elif kind == "standardize":
            mean, spread = learnt[name]
            out[name] = (_number(cells) - mean) / spread
        elif kind == "frequency_encode":
            out[name] = cells.map(_key).map(learnt[name]).astype("float64")
        else:
            raise ValueError(f"no step {kind}")
    return out


def _levels(series: pd.Series) -> np.ndarray:
    keys = series.map(_key)
    return keys.where(keys.notna(), MISSING_LEVEL).to_numpy(dtype=object).reshape(-1, 1)


def _learn_feature(
    table: pd.DataFrame, feature: dict[str, Any], outcome: pd.Series, positive: Any
) -> Any:
    if feature["kind"] == "frequency":
        return _shares(table[feature["columns"][0]])
    if feature["kind"] != "target_mean":
        return None
    if positive is not None:
        keys = outcome.map(_key)
        y = (keys == _key(positive)).astype("float64").where(keys.notna())
    else:
        y = pd.to_numeric(outcome, errors="coerce")
    known = y.notna().to_numpy()
    encoder = TargetEncoder(
        target_type="binary" if positive is not None else "continuous", random_state=0
    )
    return encoder.fit(_levels(table[feature["columns"][0]])[known], y.to_numpy()[known])


def _feature(table: pd.DataFrame, feature: dict[str, Any], learnt: Any) -> pd.Series:
    kind, columns = feature["kind"], feature["columns"]
    if kind == "ratio":
        top, bottom = (pd.to_numeric(table[c], errors="coerce").astype("float64") for c in columns)
        return top / bottom.where(bottom != 0)
    if kind == "frequency":
        return table[columns[0]].map(_key).map(learnt).astype("float64")
    if kind == "target_mean":
        values = learnt.transform(_levels(table[columns[0]]))[:, 0]
        return pd.Series(values, index=table.index, dtype="float64")
    raise ValueError(f"no feature {kind}")


def _keyed(frame: pd.DataFrame, outcome: str) -> pd.DataFrame:
    """The table as the platform's steps see it: no row key, no outcome, nullable types, the
    index the row's position."""
    table = frame.drop(columns=[ROW, outcome], errors="ignore").copy()
    for name in table.columns:
        if pd.api.types.is_integer_dtype(table[name]):
            table[name] = table[name].astype("Int64")
        elif table[name].dtype == object:
            table[name] = table[name].astype("string")
    table.index = pd.RangeIndex(len(table), name=ROW_KEY)
    return table


def _plain_types(table: pd.DataFrame) -> pd.DataFrame:
    """Back to the types ``pandas.read_csv`` gives, which the models read."""
    out = table.copy()
    for name in out.columns:
        column = out[name]
        if pd.api.types.is_extension_array_dtype(column) and pd.api.types.is_numeric_dtype(column):
            whole = pd.api.types.is_integer_dtype(column) and not column.isna().any()
            out[name] = column.astype("int64" if whole else "float64")
        elif isinstance(column.dtype, pd.StringDtype):
            out[name] = column.astype(object).where(column.notna(), np.nan)
    return out


def handoff_functions(plan: dict[str, Any]) -> tuple[Callable, Callable]:
    """``fit`` and ``transform`` of a handoff's plan (``handoff_plan``)."""
    outcome = plan["outcome"]

    def fit(train: pd.DataFrame) -> dict[str, list[Any]]:
        table = _keyed(train, outcome)
        state: dict[str, list[Any]] = {"steps": [], "features": []}
        for step in plan["steps"]:
            learnt = _learn(table, step)
            state["steps"].append(learnt)
            # on the rows it learnt from, a step written as code simply runs
            table = _step(table, step, None if step["kind"] == "code" else learnt)
        y = train[outcome].iloc[table.index]
        for feature in plan["features"]:
            learnt = _learn_feature(table, feature, y, plan.get("positive"))
            state["features"].append(learnt)
            table[feature["name"]] = _feature(table, feature, learnt)
        return state

    def transform(frame: pd.DataFrame, state: dict[str, list[Any]]) -> pd.DataFrame:
        table = _keyed(frame, outcome)
        for step, learnt in zip(plan["steps"], state["steps"], strict=True):
            table = _step(table, step, learnt)
        for feature, learnt in zip(plan["features"], state["features"], strict=True):
            table[feature["name"]] = _feature(table, feature, learnt)
        out = _plain_types(table)
        out.insert(0, ROW, frame[ROW].to_numpy()[table.index.to_numpy()])
        return out.reset_index(drop=True)

    return fit, transform


def handoff_plan(
    handoff: dict[str, Any],
    versions: list[dict[str, Any]],
    features: list[dict[str, Any]],
    outcome: str,
) -> dict[str, Any]:
    """What the recipe needs: the steps of the handed clean version (but the recoding of the
    outcome, which the models read as given), each marked when the handoff says to learn it
    inside the fold, and the approved features."""
    wanted = handoff["clean_version"]["id"]
    version = next(v for v in versions if v["id"] == wanted)
    in_fold = {
        based
        for c in handoff["constraints"]
        if c["kind"] == "learn_in_fold"
        for based in c["based_on"]
    }
    return {
        "outcome": outcome,
        "positive": handoff.get("positive_class"),
        "steps": [
            {**entry, "learned": entry["step"] in in_fold}
            for entry in version["recipe"]
            if entry.get("step_class") != "outcome"
        ],
        "features": [
            {k: f[k] for k in ("name", "kind", "columns")}
            for f in features
            if f["state"] == "approved"
        ],
    }


def handoff_recipe(plan: dict[str, Any]) -> str:
    return (
        "import json\n\n"
        "from logos_eval.value_bench.arms import handoff_functions\n\n"
        f"fit, transform = handoff_functions(json.loads({json.dumps(plan)!r}))\n"
    )


def split_of(constraints: list[dict[str, Any]]) -> str:
    by_kind = {c["kind"]: c["columns"] for c in constraints}
    if by_kind.get("split_by_group"):
        return f"group:{by_kind['split_by_group'][0]}"
    if "keep_row_order" in by_kind:  # with no column named, the order of the file
        return f"order:{(by_kind['keep_row_order'] or [ROW])[0]}"
    return "random"


# ---- the LOGOS arm ------------------------------------------------------------------------------

#: One turn each; the platform gives a turn at most ``plain.TURNS_PER_FILE`` model calls.
LOGOS_TURNS = (
    "Mục đích: dự đoán cột {outcome} ({task}) cho các dòng chưa thấy. Hãy đi hết các bước của "
    "Workspace. Trước hết: quyết định niêm phong, hiểu các cột và xác nhận vai trò của "
    "{outcome}, khảo sát và chẩn đoán mọi vấn đề của dữ liệu.\n\nTài liệu đi kèm:\n\n{document}",
    "Xử lý: đề xuất và xin duyệt các bước làm sạch cần thiết cho những vấn đề đã chẩn đoán.",
    "Khám phá: đề xuất và xin duyệt các đặc trưng có ích cho dự đoán; ghi các mẫu hình dữ liệu "
    "ủng hộ; hỏi dự đoán của tôi rồi xem quan hệ với {outcome}. Mô tả của mẫu hình về một nhóm "
    "con kết thúc bằng [tên_cột=mức, +] hoặc [tên_cột=mức, -]: chiều của {outcome} trong mức đó "
    "so với phần còn lại.",
    "Hoàn tất: nhờ phản biện, xử lý những gì phản biện nêu đúng, kiểm chứng phiên bản sạch rồi "
    "bàn giao.",
)
PATTERN_TAG = re.compile(r"\[\s*([^\[\]=,]+?)\s*=\s*([^\[\],]+?)\s*,\s*([+-])\s*\]")
#: how a quoted sentence says a column is known only after the outcome
AFTER_OUTCOME = re.compile(r"after the outcome|not known before", re.IGNORECASE)


def _script(folder: Path, task: dict[str, Any]) -> list[tuple[str, str, str]]:
    """The simulated researcher's script of a dataset, which must be the facts the other arms
    are given: none for a real dataset."""
    if not task["facts"]:
        return []
    manifest = folder.parent.parent / "sealed" / "manifest.json"
    script = json.loads(manifest.read_text(encoding="utf-8"))["datasets"][folder.name]["script"]
    if sets.facts(script) != task["facts"]:
        raise BenchError(f"{folder.name}: the researcher's script is not the facts of task.json")
    return [tuple(s) for s in script]


@contextmanager
def _researcher(dataset: str, script: list) -> Iterator[str]:
    """Lend the simulated researcher of ``s1`` the script of this set."""
    name = f"value:{dataset}"
    person.SCRIPT[name] = tuple(script)
    try:
        yield name
    finally:
        del person.SCRIPT[name]


async def _job(platform: api.Platform, workspace: str, route: str, body: dict) -> None:
    job = await platform.post(f"{workspace}/data/{route}", json=body)
    while job["status"] == "queued":
        await asyncio.sleep(1)
        job = await platform.get(f"{workspace}/data/jobs/{job['id']}")
    if job["status"] != "finished":
        raise RuntimeError(f"{route} failed: {job.get('error')}")


async def _journey(
    platform: api.Platform, folder: Path, researcher: str, script: list, seconds: float
) -> dict[str, Any]:
    task = json.loads((folder / "task.json").read_text(encoding="utf-8"))
    outcome = task["outcome"]
    # the row key is the harness's own, not data: with it no two rows would be duplicates
    upload = folder.parent.parent / "work" / folder.name / "data.csv"
    upload.parent.mkdir(parents=True, exist_ok=True)
    table = pd.read_csv(folder / "data.csv", dtype=str, keep_default_na=False)
    table.drop(columns=[ROW]).to_csv(upload, index=False, lineterminator="\n")

    await platform.sign_in()
    name = f"bench value {folder.name} {uuid.uuid4().hex[:8]}"
    project = (await platform.post("/projects", json={"name": name}))["id"]
    version = await platform.intake(project, "data.csv", upload)
    made = await platform.post(
        f"/projects/{project}/workspaces", json={"kind": "data", "name": folder.name}
    )
    workspace = f"/projects/{project}/workspaces/{made['id']}"
    await platform.post(
        f"{workspace}/data/open",
        json={"version_id": version, "purpose": "predict_or_test", "outcome": outcome},
    )
    checks = {"dataset_version_id": version, "outcome": outcome}
    if task["task"] == "classification":
        checks["positive"] = "1"
    async with asyncio.timeout(seconds):
        await _job(platform, workspace, "checks", checks)
    opened = await platform.post(f"{workspace}/sessions", json={"mode": "auto"})
    session = f"{workspace}/sessions/{opened['id']}"
    document = (folder / synth.DOCUMENT).read_text(encoding="utf-8")
    for turn in LOGOS_TURNS:
        text = turn.format(outcome=outcome, task=task["task"], document=document)
        try:
            async with asyncio.timeout(seconds):
                await platform.turn(workspace, session, researcher, text[: api.REQUEST_LIMIT])
        except RuntimeError as error:
            if not str(error).startswith("turn "):
                raise
            platform.meter.errors += 1  # a turn that ran out is part of the arm's result

    # the researcher answers the timing questions the platform puts, from the same facts
    for question in await platform.get(f"{workspace}/data/handoff/questions"):
        column = question.get("column")
        if not column or question.get("answer"):
            continue
        named = re.compile(rf"(?<!\w){re.escape(column)}(?!\w)")
        for _, _, quote in script:
            if named.search(quote) and AFTER_OUTCOME.search(quote):
                body = {"column": column, "known_before": False, "reason": quote}
                await platform.post(f"{workspace}/data/handoff/answers", json=body)
                break
    async with asyncio.timeout(seconds):
        await _job(platform, workspace, "verify", {})
    return {
        "handoff": await platform.get(f"{workspace}/data/handoff"),
        "versions": await platform.get(f"{workspace}/data/versions"),
        "features": await platform.get(f"{workspace}/data/features"),
        "patterns": await platform.get(f"{workspace}/data/patterns"),
        "critique": (await platform.get(f"{workspace}/data/progress"))["critique"],
        "skills": await platform.get(f"{workspace}/data/skills"),
        "outcome": outcome,
    }


def logos(
    folder: Path,
    connection: dict[str, str] | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    critic: bool = True,
    skills: bool = True,
) -> dict[str, Any]:
    """``BENCH_PLATFORM_URL`` and ``BENCH_PLATFORM_TOKEN`` name the platform; the critic is the
    platform's own setting (``LOGOS_AGENT_CRITIC_MODEL``). ``transport`` replaces the network.
    ``critic=False`` (``--critic off``) needs a platform started with no critic model: the run
    stops when the Workspace reports another critique state than ``not_independent``.
    ``skills=False`` (``--skills off``, the ablation of the Skills) needs a platform started with
    ``LOGOS_AGENT_SKILLS=off``: the run stops when the Workspace lists a Skill its agents read."""
    metering.prices()
    if connection is None:
        names = {"url": "BENCH_PLATFORM_URL", "token": "BENCH_PLATFORM_TOKEN"}
        connection = {k: os.environ[v] for k, v in names.items() if os.environ.get(v)}
    if not {"url", "token"} <= connection.keys():
        raise BenchError("set BENCH_PLATFORM_URL and BENCH_PLATFORM_TOKEN")
    task = json.loads((folder / "task.json").read_text(encoding="utf-8"))
    script = _script(folder, task)
    documents = {synth.DOCUMENT: (folder / synth.DOCUMENT).read_text(encoding="utf-8")}
    sets.verify_script(folder.name, script, documents)
    url = connection["url"].rstrip("/")
    parts = urlsplit(url)
    origin = os.environ.get("BENCH_PLATFORM_ORIGIN") or f"{parts.scheme}://{parts.netloc}"
    seconds = float(os.environ.get("BENCH_TURN_TIMEOUT", "1800"))
    meter = metering.Meter()

    async def go(researcher: str) -> dict[str, Any]:
        async with httpx.AsyncClient(
            base_url=url,
            cookies={api.COOKIE: connection["token"]},
            headers={"Origin": origin},
            transport=transport,
            timeout=600,
        ) as client:
            platform = api.Platform(client, meter)
            return await _journey(platform, folder, researcher, script, seconds)

    with _metered(meter), _researcher(folder.name, script) as researcher:
        read = asyncio.run(go(researcher))
        handoff = read["handoff"]
        if not critic and read["critique"] != "not_independent":
            raise BenchError("--critic off needs a platform with no LOGOS_AGENT_CRITIC_MODEL")
        if not skills and read["skills"] != []:
            raise BenchError("--skills off needs a platform started with LOGOS_AGENT_SKILLS=off")
        plan = handoff_plan(handoff, read["versions"], read["features"], read["outcome"])
    return {
        "recipe": handoff_recipe(plan),
        "drop": sorted(
            {
                column
                for c in handoff["constraints"]
                if c["kind"] == "forbidden_column"
                for column in c["columns"]
            }
        ),
        "cv": split_of(handoff["constraints"]),
        "patterns": [
            {"column": column, "level": level, "direction": direction}
            for p in read["patterns"]
            for column, level, direction in PATTERN_TAG.findall(p["description"])
        ],
        "flags": [],  # the platform's findings name no row
        "handoff": handoff,
        "cost": _cost(meter),
        "model": ", ".join(sorted(meter.models)) or "not reported",
        "critique": read["critique"],
        "integrity": {},  # not measured: nothing here reads the Study Record's events
    }


def logos_critic_off(folder: Path) -> dict[str, Any]:
    return logos(folder, critic=False)


ARMS: dict[str, Arm] = {"library": library, "plain_agent": plain_agent, "logos": logos}
#: ``--critic off``: the LOGOS arm without its critic, kept under its own name in the results so
#: the two can be compared on the same set.
CRITIC_OFF: dict[str, Arm] = {"logos_critic_off": logos_critic_off}


def logos_skills_off(folder: Path) -> dict[str, Any]:
    return logos(folder, skills=False)


#: ``--skills off``: the LOGOS arm whose agents read no Skill, under its own name, to measure
#: whether the Skills help.
SKILLS_OFF: dict[str, Arm] = {"logos_skills_off": logos_skills_off}
