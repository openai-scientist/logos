"""Explorer: one route that runs Data Formulator's DataTransformationAgent on an exploration table.

The model is reached through the Platform model gateway with a short-lived lease. No key is read
from the environment, and nothing sensitive (lease, full question, rows) is logged.
"""

import asyncio
import base64
import hashlib
import io
import json
import logging
import math
import os
import queue
import re
import shutil
import tempfile
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from importlib import metadata
from types import SimpleNamespace
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import anyio
import httpx
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, model_validator

log = logging.getLogger("explorer")

MAX_ROWS = 200
#: The explanation call: result rows it sees, tokens it may spend, seconds it may take.
EXPLAIN_ROWS = 30
EXPLAIN_TOKENS = 200
EXPLAIN_SECONDS = float(os.environ.get("EXPLORER_EXPLAIN_SECONDS", "20"))
EXPLAIN_MAX_CHARS = 600
TIMEOUT_SECONDS = float(os.environ.get("EXPLORER_TIMEOUT_SECONDS", "120"))

app = FastAPI(title="logos-explorer")
_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="explore")
_run_lock = threading.Lock()  # one agent run at a time: a run's sandbox worker is stopped after it


class NamedTable(BaseModel):
    name: str = Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
    table: list[dict[str, Any]] | str


class ExploreRequest(BaseModel):
    table: list[dict[str, Any]] | str | None = None
    table_name: str | None = Field(default=None, pattern=r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
    tables: list[NamedTable] | None = Field(default=None, min_length=1, max_length=5)
    question: str = Field(min_length=1)
    gateway_base: str
    lease: str
    model: str
    coding_rules: str = ""
    language_instruction: str = ""
    sample: list[dict[str, Any]] = Field(default_factory=list)
    #: A follow-up: the parent answer's dialog (as this service returned it) and a sample of its
    #: result rows. Data Formulator's follow-up updates the parent's script over the same input
    #: table, so the parent's result table is rebuilt here by that script, not sent.
    dialog: list[dict[str, Any]] | None = None
    data_sample: list[dict[str, Any]] | None = None
    #: False when the caller asks /explain-result for the explanation itself, to stream it.
    explain: bool = True
    #: Reply as NDJSON: the agent's output as the model writes it ({"event": "code"}), then
    #: {"event": "result"} with the answer /explore returns otherwise.
    stream: bool = False

    @model_validator(mode="after")
    def validate_tables(self):
        if self.tables is not None:
            if self.table is not None or self.table_name is not None:
                raise ValueError("Use either tables or table and table_name")
            if len({item.name for item in self.tables}) != len(self.tables):
                raise ValueError("Table names must be unique")
        elif self.table is None or self.table_name is None:
            raise ValueError("table and table_name are required")
        return self

    def inputs(self) -> list[NamedTable]:
        if self.tables is not None:
            return self.tables
        return [NamedTable(name=self.table_name, table=self.table)]


_SAMPLE_ROWS = re.compile(r"Sample Data \(first (\d+) rows\)")
FOLLOWUP_SAMPLE_ROWS = 10


class InsightRequest(BaseModel):
    chart: dict[str, Any]
    rows: list[dict[str, Any]] = Field(max_length=MAX_ROWS)
    gateway_base: str
    lease: str
    model: str


class ExplanationTable(BaseModel):
    name: str
    rows: int = Field(ge=0)


class ExplanationFacts(BaseModel):
    rows_read: int = Field(ge=0)
    part: str
    hidden_columns: list[str]
    tables: list[ExplanationTable]


class ExplainRequest(BaseModel):
    question: str = Field(min_length=1)
    code: str
    refined_goal: dict[str, Any] | None = None
    rows: list[dict[str, Any]] = Field(max_length=MAX_ROWS)
    row_count: int = Field(ge=0)
    columns: list[str]
    facts: ExplanationFacts
    language: str | None = None
    gateway_base: str
    lease: str
    model: str
    #: Reply as NDJSON: the explanation's JSON as the model writes it ({"event": "text"}), then
    #: {"event": "result"} with what /explain returns otherwise, or {"event": "error"}.
    stream: bool = False


class MethodStep(BaseModel):
    title: str
    detail: str
    formula: str | None
    code_lines: tuple[int, int] | None


class ExplanationDetail(BaseModel):
    language: str
    result: str
    method: list[MethodStep]
    why: str
    meaning: str
    caveats: list[str]


class AnalyzeRequest(ExploreRequest):
    max_steps: int = Field(default=6, ge=1, le=8)


class _Usage:
    """The tokens one request spent on the model, over all its calls. The caller books them."""

    def __init__(self) -> None:
        self.input = 0
        self.output = 0

    def add(self, reported: Any) -> None:
        """``reported``: the ``usage`` of an answer, an object or a dict; anything else is 0."""

        def count(name: str) -> int:
            found = reported.get(name) if isinstance(reported, dict) else getattr(reported, name, 0)
            return found if type(found) is int and found > 0 else 0

        self.input += count("prompt_tokens")
        self.output += count("completion_tokens")

    def totals(self) -> dict[str, int]:
        return {"input_tokens": self.input, "output_tokens": self.output}

    def told(self) -> dict[str, dict[str, int]]:
        """What a reply says of it: nothing when no call reported any."""
        return {"usage": self.totals()} if self.input or self.output else {}


def _counted(call: Any, usage: _Usage) -> Any:
    """A completion call of the client that adds what each answer cost to ``usage``."""

    def pieces(chunks: Any) -> Any:
        try:
            for chunk in chunks:
                usage.add(getattr(chunk, "usage", None))
                # the piece that reports the usage may carry no text
                if getattr(chunk, "choices", True):
                    yield chunk
        finally:
            close = getattr(chunks, "close", None)
            if close:
                close()

    def counted(*args: Any, **kwargs: Any) -> Any:
        if kwargs.get("stream"):
            return pieces(call(*args, **{"stream_options": {"include_usage": True}, **kwargs}))
        answer = call(*args, **kwargs)
        usage.add(getattr(answer, "usage", None))
        return answer

    return counted


def _model_client(req: Any, usage: _Usage) -> Any:
    """Data Formulator's client for the request's model; its calls are counted in ``usage``."""
    from data_formulator.agents.client_utils import Client

    client = Client("openai", req.model, req.lease, req.gateway_base)
    for name in ("get_completion", "get_completion_with_tools"):
        if hasattr(client, name):
            setattr(client, name, _counted(getattr(client, name), usage))
    return client


class _SafeClient:
    """Keep provider exception text away from agent logs and responses."""

    def __init__(self, client, *, deadline=None, cancelled=None):
        self.client = client
        self.deadline = deadline
        self.cancelled = cancelled

    def _remaining(self):
        if self.cancelled is not None and self.cancelled.is_set():
            raise RuntimeError("Model request cancelled")
        if self.deadline is None:
            return None
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise RuntimeError("Model request deadline exceeded")
        return remaining

    def __getattr__(self, name):
        attribute = getattr(self.client, name)
        if name not in ("get_completion", "get_completion_with_tools"):
            return attribute

        def call(*args, **kwargs):
            try:
                remaining = self._remaining()
                if remaining is not None:
                    requested = kwargs.get("timeout")
                    kwargs["timeout"] = (
                        min(remaining, requested)
                        if isinstance(requested, (int, float)) and requested > 0
                        else remaining
                    )
                    kwargs["num_retries"] = 0
                    if kwargs.get("stream"):
                        requested_stream = kwargs.get("stream_timeout")
                        kwargs["stream_timeout"] = (
                            min(kwargs["timeout"], requested_stream)
                            if isinstance(requested_stream, (int, float)) and requested_stream > 0
                            else kwargs["timeout"]
                        )
                result = attribute(*args, **kwargs)
            except Exception:  # noqa: BLE001 - upstream errors may contain credentials
                raise RuntimeError("Model request failed") from None
            if not kwargs.get("stream"):
                self._remaining()
                return result

            def stream():
                try:
                    iterator = iter(result)
                    while True:
                        self._remaining()
                        try:
                            chunk = next(iterator)
                        except StopIteration:
                            break
                        self._remaining()
                        yield chunk
                except Exception:  # noqa: BLE001 - upstream stream may contain credentials
                    raise RuntimeError("Model stream failed") from None
                finally:
                    close = getattr(result, "close", None)
                    if close:
                        try:
                            close()
                        except Exception:  # noqa: BLE001 - close errors may expose provider details
                            log.warning("model stream close failed")

            return stream()

        return call


def _box_spec(chart: dict[str, Any]) -> dict[str, Any]:
    """The Vega-Lite picture of a box plot that is summed up already (see ``_box_summary``)."""
    x = {"field": _field(chart["encodings"]["x"]), "type": "nominal"}
    measure = chart["config"].get("measure") or "value"

    def between(low: str, high: str) -> dict[str, Any]:
        return {
            "x": x,
            "y": {"field": low, "type": "quantitative", "title": measure, "scale": {"zero": False}},
            "y2": {"field": high},
        }

    median = {"field": "median", "type": "quantitative"}
    return {
        "encoding": {"x": x, "y": {"field": "median", "type": "quantitative"}},
        "width": {"step": 60},
        "layer": [
            {"mark": "rule", "encoding": between("lowest", "highest")},
            {
                "mark": {"type": "bar", "size": 34, "color": "#9ecae9"},
                "encoding": between("lower_quarter", "upper_quarter"),
            },
            {
                "mark": {"type": "tick", "size": 34, "thickness": 3, "color": "black"},
                "encoding": {"x": x, "y": median},
            },
        ],
    }


@app.post("/insight")
def insight(req: InsightRequest) -> dict[str, Any]:
    """Render the supplied result and ask the image-capable model for an insight."""
    from data_formulator.agents.agent_chart_insight import ChartInsightAgent
    from vl_convert import vegalite_to_png

    try:
        spec = dict(req.chart)
        if (spec.get("config") or {}).get("whiskers"):
            spec = _box_spec(spec)
        elif "chart_type" in spec:
            block, _ = _chart_result(
                {"content": {"rows": req.rows}, "refined_goal": {"chart": spec}}, 1
            )
            spec = block["chart"]
        spec["data"] = {"values": req.rows}
        png = vegalite_to_png(spec)
    except Exception as exc:
        raise HTTPException(422, detail={"code": "INSIGHT_UNAVAILABLE"}) from exc
    encoding = spec.get("encoding") or {}
    fields = [
        value["field"]
        for value in encoding.values()
        if isinstance(value, dict) and isinstance(value.get("field"), str)
    ]
    mark = spec.get("mark", "boxplot" if "layer" in spec else "chart")
    chart_type = str(mark.get("type", "chart") if isinstance(mark, dict) else mark)
    usage = _Usage()

    def unavailable() -> HTTPException:
        # the call may have spent tokens all the same
        return HTTPException(422, detail={"code": "INSIGHT_UNAVAILABLE", **usage.told()})

    try:
        client = _SafeClient(_model_client(req, usage))
        results = ChartInsightAgent(client=client).run(
            base64.b64encode(png).decode(), chart_type, fields
        )
    except Exception as exc:
        # Providers can include credentials in errors. Do not return or log the exception.
        raise unavailable() from exc
    result = results[0] if results else {}
    if result.get("status") != "ok":
        raise unavailable()
    title, takeaways = result.get("title"), result.get("takeaways")
    if not isinstance(title, str) or not isinstance(takeaways, list):
        raise unavailable()
    if req.lease:
        title = title.replace(req.lease, "[lease]")
        takeaways = [str(item).replace(req.lease, "[lease]") for item in takeaways]
    return {"title": title, "takeaways": takeaways, **usage.told()}


DETAIL_SYSTEM = (
    "Return a JSON object with language, result, method, why, meaning and caveats. "
    "Write in English. Result, why and meaning are Markdown; caveats is a list "
    "of strings. Method is a list of objects with title, detail, formula (string or null), "
    "and code_lines (two line numbers or null). Explain filters, grouping, aggregation and "
    "derived formulas from the code and concepts. Use only numbers present in result rows, "
    "row_count, facts or the chart's config (its trends are fitted over every row) for claims "
    "about data; code line references and formulas may use code. "
    "Do not infer causes; explicitly mark any hypothesis. Mention relevant limitations: "
    "rows read, missing or excluded rows when known, exploration-only data and hidden "
    "outcomes when the facts say so; do not treat correlation as causation. "
    "The reader already sees the result table and chart: do not copy the result rows into a "
    "table. Write prose and name the few values that matter (the largest, the smallest, a "
    "notable gap). Use a Markdown table only to compare a handful of values side by side, at "
    "most 6 rows and 4 columns. "
    "The reader does not know what you were given: never write of a requested display, a chart "
    "configuration, or supplied facts, rows or code; say what the data and the chart show. "
    "Never disclose credentials. Return only JSON."
)


def _detail(client: Any, req: ExplainRequest, on_text: Any = None) -> dict[str, Any]:
    from data_formulator.agents.agent_code_explanation import CodeExplanationAgent

    concepts = CodeExplanationAgent(
        client=client, workspace=None, language_instruction=req.language or ""
    ).run([], req.code)
    data = req.model_dump(exclude={"gateway_base", "lease", "model", "stream"})
    data["concepts"] = concepts[0].get("concepts", []) if concepts else []
    writer = client
    if on_text is not None:
        writer = _streamed(SimpleNamespace(get_completion=client.get_completion), on_text)
    response = writer.get_completion(
        messages=[
            {"role": "system", "content": DETAIL_SYSTEM},
            {"role": "user", "content": json.dumps(data, ensure_ascii=False, default=str)},
        ],
        response_format={"type": "json_object"},
    )
    detail = ExplanationDetail.model_validate_json(
        response.choices[0].message.content or ""
    ).model_dump(mode="json")

    def clean(value):
        if isinstance(value, str):
            return value.replace(req.lease, "") if req.lease else value
        if isinstance(value, list):
            return [clean(item) for item in value]
        if isinstance(value, dict):
            return {key: clean(item) for key, item in value.items()}
        return value

    return clean(detail)


class ResultExplanationRequest(BaseModel):
    question: str = Field(min_length=1)
    refined_goal: dict[str, Any] = Field(default_factory=dict)
    rows: list[dict[str, Any]] = Field(max_length=MAX_ROWS)
    gateway_base: str
    lease: str
    model: str


def _explanation_pieces(req: ResultExplanationRequest, usage: _Usage):
    """The explanation's text as the model writes it (an OpenAI-compatible stream)."""
    messages = _explain_messages(req.question, req.refined_goal, req.rows)
    if messages is None:
        return
    with (
        httpx.Client(timeout=EXPLAIN_SECONDS) as http,
        http.stream(
            "POST",
            req.gateway_base.rstrip("/") + "/chat/completions",
            headers={"Authorization": f"Bearer {req.lease}"},
            json={
                "model": req.model,
                "messages": messages,
                "max_tokens": EXPLAIN_TOKENS,
                "stream": True,
                "stream_options": {"include_usage": True},
            },
        ) as response,
    ):
        response.raise_for_status()
        if "text/event-stream" not in response.headers.get("content-type", "").lower():
            response.read()
            answer = response.json()
            usage.add(answer.get("usage"))
            yield str(answer["choices"][0]["message"]["content"] or "")
            return
        for line in response.iter_lines():
            data = line[5:].strip() if line.startswith("data:") else ""
            if not data or data == "[DONE]":
                continue
            chunk = json.loads(data)
            usage.add(chunk.get("usage"))
            for choice in chunk.get("choices") or []:
                if choice.get("index", 0) != 0:
                    continue
                piece = (choice.get("delta") or {}).get("content")
                if isinstance(piece, str) and piece:
                    yield piece


@app.post("/explain-result")
def explain_result(req: ResultExplanationRequest) -> StreamingResponse:
    """The plain-language explanation of an answer's result, streamed as SSE ``data: {"text"}``
    events while the model writes it, then ``data: {"usage"}``; an ``error`` event ends a stream
    that failed, and the caller keeps the answer without an explanation."""

    def events():
        usage = _Usage()
        try:
            for piece in _explanation_pieces(req, usage):
                if req.lease:
                    piece = piece.replace(req.lease, "")
                yield f"data: {json.dumps({'text': piece}, ensure_ascii=False)}\n\n"
            if spent := usage.told():
                yield f"data: {json.dumps(spent)}\n\n"
        except Exception as exc:  # noqa: BLE001 - the explanation is optional; never leak why
            log.warning("explanation stream failed: %s", type(exc).__name__)
            failed = {"code": "EXPLANATION_FAILED", **usage.told()}
            yield f"event: error\ndata: {json.dumps(failed)}\n\n"

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"},
    )


@app.post("/explain")
def explain(req: ExplainRequest) -> Any:
    if req.stream:
        return _explain_stream(req)
    usage = _Usage()
    try:
        detail = _detail(_SafeClient(_model_client(req, usage)), req)
    except Exception:  # noqa: BLE001 - never leak provider errors or credentials
        raise HTTPException(502, detail={"code": "EXPLANATION_FAILED", **usage.told()}) from None
    return {"explanation_detail": detail, **usage.told()}


def _explain_stream(req: ExplainRequest) -> StreamingResponse:
    """/explain as NDJSON: the explanation's text as the model writes it, then the explanation."""
    pieces: queue.Queue = queue.Queue()
    usage = _Usage()

    def write() -> dict[str, Any]:
        client = _SafeClient(_model_client(req, usage))
        detail = _detail(client, req, pieces.put)
        return {"explanation_detail": detail, **usage.told()}

    future = _pool.submit(write)

    def line(event: dict[str, Any]) -> str:
        return json.dumps(jsonable_encoder(event), ensure_ascii=False) + "\n"

    def events():
        started = time.monotonic()
        while not (future.done() and pieces.empty()):
            if time.monotonic() - started > TIMEOUT_SECONDS:
                break
            try:
                piece = pieces.get(timeout=0.1)
            except queue.Empty:
                continue
            if piece is None:
                yield line({"event": "text", "reset": True})
            else:
                yield line(
                    {"event": "text", "text": piece.replace(req.lease, "") if req.lease else piece}
                )
        try:
            result = future.result(timeout=max(0.0, TIMEOUT_SECONDS - (time.monotonic() - started)))
        except Exception:  # noqa: BLE001 - never leak provider errors or credentials
            yield line({"event": "error", "code": "EXPLANATION_FAILED", **usage.told()})
            return
        yield line({"event": "result", "data": result})

    return StreamingResponse(
        events(),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"},
    )


def _frame(table: list[dict[str, Any]] | str) -> pd.DataFrame:
    if isinstance(table, str):
        return pd.read_parquet(io.BytesIO(base64.b64decode(table)))
    return pd.DataFrame.from_records(table)


EXPLAIN_SYSTEM = (
    "You explain the result of a data question to a non-technical reader. You are given the "
    "question, the refined goal, the result's columns and its first rows (not the source data). "
    "Answer in Markdown, in English, in this shape: ONE lead sentence "
    "(at most 25 words) that states the main finding, then, only when they add something, at "
    "most 4 short bullets, each on its own line starting with '- ', with the facts that support "
    "it. Never go through the rows one by one, not even most of them: the reader sees the table. "
    "Pick the few that matter (the top, the bottom, a notable gap). "
    "Round the numbers: percentages to 1 decimal, other decimals to 2 significant decimals, "
    "thousands separators on large amounts, never in an id, a code or a year (student 1001, not "
    "1,001). Take every number from the rows shown; do not guess "
    "causes, do not mention code, no headings, no tables, no bold. "
    "If the rows shown are only part of the result, say nothing about the rest. "
    "Speak of the data alone: never mention the goal, the instructions, the chart's settings, or "
    "that facts, rows or code were given to you."
)


def _passes_through(source: pd.DataFrame, row_count: int, columns: list[str]) -> bool:
    """The answer is the source table shown again (as many rows, no new column): nothing to
    explain."""
    return (
        row_count > 0
        and row_count == len(source)
        and bool(columns)
        and all(str(c) in {str(x) for x in source.columns} for c in columns)
    )


def _tidy(text: str, limit: int) -> str:
    """The text with each line's spaces collapsed and blank lines dropped, cut to ``limit``
    characters at a line (bullet) boundary; a first line longer than that is cut as it is."""
    lines = [" ".join(line.split()) for line in text.splitlines()]
    kept: list[str] = []
    for line in (x for x in lines if x):
        if len("\n".join([*kept, line])) > limit:
            break
        kept.append(line)
    return "\n".join(kept) if kept else (lines and next((x for x in lines if x), ""))[:limit]


def _chart_facts(chart: Any) -> str:
    """What the chart shows that its rows do not say, for the one who explains it."""
    if not isinstance(chart, dict) or not isinstance(chart.get("config"), dict):
        return ""
    encodings, config = chart.get("encodings") or {}, chart["config"]
    x, y = _field(encodings.get("x")), _field(encodings.get("y"))
    facts = []
    for trend in config.get("trends") or []:
        of = f" for {trend['label']}" if trend.get("label") else ""
        slope, share = trend.get("slope"), trend.get("explained")
        change = f"{y} changes by {slope:.3g} for each 1 more of {x}" if slope is not None else ""
        spread = f"it accounts for {share:.0%} of the spread of {y}" if share is not None else ""
        said = "; ".join(part for part in (change, spread) if part)
        facts.append(f"The chart draws a trend line{of} fitted over {trend['count']} rows: {said}.")
    if config.get("averaged"):
        facts.append("Each result row is the average of rows_averaged neighbouring table rows.")
    if config.get("whiskers"):
        facts.append(
            f"Each result row sums up every {config.get('measure')} of one {x} for a box plot, "
            f"whose whiskers go {config['whiskers']}. unusual_rows counts the "
            f"{config.get('unusual_rows')}, a common rule of thumb."
        )
    return f"Chart: {' '.join(facts)}\n" if facts else ""


def _explain_messages(
    question: str, refined: dict[str, Any], rows: list[dict]
) -> list[dict[str, str]] | None:
    """The explanation prompt over the question and the first result rows; None without rows."""
    shown = rows[:EXPLAIN_ROWS]
    if not shown:
        return None
    goal = refined.get("detailed_instruction") or refined.get("display_instruction") or ""
    user = (
        f"Question: {question}\n"
        f"Refined goal: {str(goal)[:500]}\n"
        f"Columns: {', '.join(str(c) for c in shown[0])}\n"
        f"{_chart_facts(refined.get('chart'))}"
        f"Result rows (first {len(shown)} of {len(rows)} returned):\n"
        f"{json.dumps(shown, default=str, ensure_ascii=False)}"
    )
    return [
        {"role": "system", "content": EXPLAIN_SYSTEM},
        {"role": "user", "content": user},
    ]


def _explain(
    client: Any, req: ExploreRequest, refined: dict[str, Any], rows: list[dict]
) -> str | None:
    """One small model call over the question and the first result rows; None on any failure."""
    messages = _explain_messages(req.question, refined, rows)
    if messages is None:
        return None
    try:
        response = client.get_completion(
            messages=messages, max_tokens=EXPLAIN_TOKENS, timeout=EXPLAIN_SECONDS, num_retries=0
        )
        text = response.choices[0].message.content
    except Exception as exc:  # noqa: BLE001 - the explanation is optional; the answer stands without it
        log.warning("explanation failed: %s", type(exc).__name__)
        return None
    text = str(text or "")
    if req.lease:
        text = text.replace(req.lease, "")
    return _tidy(text, EXPLAIN_MAX_CHARS) or None


def _error(message: str) -> dict[str, Any]:
    return {"status": "error", "message": message[:300]}


def _remove(root: str) -> None:
    shutil.rmtree(root, ignore_errors=True)
    if os.path.exists(root):
        log.warning("explorer workspace was not removed")


def _release_sandbox_workers() -> None:
    """A warm sandbox worker keeps the request's workspace as its working directory; stop it."""
    from data_formulator.sandbox.local_sandbox import _worker_pool

    with _worker_pool._lock:
        idle = list(_worker_pool._available)
        _worker_pool._available.clear()
        _worker_pool._all[:] = [w for w in _worker_pool._all if w not in idle]
    for proc, conn in idle:
        _worker_pool.discard(proc, conn)
        proc.join(timeout=5)


def _streamed(client: Any, on_text: Any) -> Any:
    """Make the client's completion stream from the model, handing each piece of the text to
    ``on_text`` (and None when a new completion starts), and still return a whole response."""
    original = client.get_completion

    def streamed(*args: Any, **kwargs: Any) -> Any:
        if kwargs.get("stream"):
            return original(*args, **kwargs)
        chunks = original(*args, **{**kwargs, "stream": True})
        on_text(None)
        pieces: list[str] = []
        for chunk in chunks:
            for choice in getattr(chunk, "choices", None) or []:
                if (getattr(choice, "index", 0) or 0) != 0:
                    continue
                piece = getattr(getattr(choice, "delta", None), "content", None)
                if isinstance(piece, str) and piece:
                    pieces.append(piece)
                    on_text(piece)
        message = SimpleNamespace(role="assistant", content="".join(pieces))
        return SimpleNamespace(
            choices=[SimpleNamespace(index=0, message=message, finish_reason="stop")]
        )

    client.get_completion = streamed
    return client


def _measured(client: Any, seen: list[dict[str, int]]) -> Any:
    """Wrap the client's completion call to record how large each prompt was and how many sample
    rows it carried."""
    original = client.get_completion

    def counted(*args: Any, **kwargs: Any) -> Any:
        messages = kwargs.get("messages") or (args[0] if args else [])
        text = "\n".join(str(m.get("content")) for m in messages if isinstance(m, dict))
        found = _SAMPLE_ROWS.search(text)
        seen.append({"prompt_chars": len(text), "sample_rows": int(found.group(1)) if found else 0})
        return original(*args, **kwargs)

    client.get_completion = counted
    return client


#: The most and fewest bins a histogram answer gets.
HISTOGRAM_BINS = (5, 30)


def _field(value: Any) -> str | None:
    if isinstance(value, dict):
        value = value.get("field")
    return value if isinstance(value, str) and value else None


def _nice_width(span: float, bins: int) -> float:
    """A bin width of 1, 2 or 5 times a power of ten near span / bins."""
    raw = span / bins
    power = 10 ** math.floor(math.log10(raw))
    return next(step * power for step in (1, 2, 5, 10) if step * power >= raw)


def _number(value: float) -> str:
    return f"{value:g}" if value != int(value) else str(int(value))


def _value_step(values: pd.Series) -> float | None:
    """The common step of whole-number values when a bar per step fits in the most bins a
    histogram gets; None for other values, which are cut into bins."""
    if not (values == values.round()).all():
        return None
    low = int(values.min())
    step = math.gcd(*(int(v) - low for v in values.unique()))
    if step == 0:
        return 1.0
    return float(step) if (int(values.max()) - low) // step + 1 <= HISTOGRAM_BINS[1] else None


def _is_histogram(chart: dict[str, Any]) -> bool:
    return bool(re.search(r"histogram", str(chart.get("chart_type") or ""), re.IGNORECASE))


def _bin_histogram(frame: pd.DataFrame, chart: dict[str, Any]) -> dict[str, Any] | None:
    """A histogram answer as counts per bin over every row of ``frame``, and the bar chart of
    them; None when the chart is not a histogram of one numeric field. Data Formulator leaves
    histograms unbinned for the chart to bin, but its rows are cut to MAX_ROWS and every row
    of a table is never shown, so the bins are counted here."""
    if not _is_histogram(chart):
        return None
    encodings = chart.get("encodings") or {}
    x, color = _field(encodings.get("x")), _field(encodings.get("color"))
    if x is None or x not in frame.columns or (color and color not in frame.columns):
        return None
    values = pd.to_numeric(frame[x], errors="coerce")
    kept = values.notna()
    values = values[kept]
    if values.empty:
        return None
    low, high = float(values.min()), float(values.max())
    step = _value_step(values)
    if step is not None:
        # Whole numbers on a common step (scores of 10, 20, … 100): a bar per value, so no
        # bin is empty only because it falls between two values.
        width, start = step, low
        count = round(float(high - low) / step) + 1
        index = ((values - start) / width).round().astype(int)
        labels = [_number(start + i * width) for i in range(count)]
    else:
        auto = len(np.histogram_bin_edges(values, bins="auto")) - 1
        bins = min(max(auto, HISTOGRAM_BINS[0]), HISTOGRAM_BINS[1])
        width = _nice_width(high - low, bins) if high > low else 1.0
        start = math.floor(low / width) * width
        count = max(1, math.floor((high - start) / width) + 1)
        edges = [start + i * width for i in range(count + 1)]
        index = np.minimum(((values - start) // width).astype(int), count - 1)
        labels = [f"{_number(edges[i])}–{_number(edges[i + 1])}" for i in range(count)]
    measure = "count" if x != "count" else "rows"
    groups = frame.loc[kept, color].astype(str) if color else pd.Series("", index=values.index)
    counted = pd.DataFrame({"bin": index, "group": groups}).value_counts().to_dict()
    rows = []
    for group in sorted({g for _, g in counted}) if color else [""]:
        for i, label in enumerate(labels):
            row: dict[str, Any] = {x: label}
            if color:
                row[color] = group
            row[measure] = int(counted.get((i, group), 0))
            rows.append(row)
    encoded = {"x": x, "y": measure, **({"color": color} if color else {})}
    return {
        "rows": rows,
        "chart": {"chart_type": "Bar Chart", "encodings": encoded, "config": {}},
        "binned": {
            "field": x,
            "width": width,
            "start": start,
            "bins": count,
            "rows": int(kept.sum()),
        },
    }


#: The most categories a box plot answer gets, and the most groups with a trend line each.
BOXES = 24
TREND_GROUPS = 8
#: The category of a box plot that has none.
ONE_BOX = "group"
#: How many box heights beyond the box a value counts as unusual (Tukey's rule).
OUTLIER_REACH = 1.5
#: The points a scatter of the whole table is averaged down to, and the fewest rows behind each.
AVERAGED_POINTS = 15
AVERAGED_ROWS = 5
#: The points a curved trend line is drawn with.
TREND_POINTS = 21


def _measured_axes(
    frame: pd.DataFrame, encodings: dict[str, Any], *, category: bool
) -> tuple[str, str] | None:
    """The x and y of a chart whose y (and, without ``category``, x) is a numeric column; a chart
    lying on its side is turned upright. None when the fields do not fit."""
    x, y = _field(encodings.get("x")), _field(encodings.get("y"))
    if x is None or y is None or x == y or not {x, y} <= set(frame.columns):
        return None

    def numeric(name: str) -> bool:
        given = frame[name].dropna()
        return not given.empty and bool(pd.to_numeric(given, errors="coerce").notna().all())

    if category and numeric(x) and not numeric(y):
        x, y = y, x
    return (x, y) if numeric(y) and (category or numeric(x)) else None


def _box_summary(frame: pd.DataFrame, chart: dict[str, Any]) -> dict[str, Any] | None:
    """A box plot answer as five numbers per category over every row of ``frame``; None when the
    chart is not a box plot it can draw. The rows of an answer are cut to MAX_ROWS, so a box drawn
    from them would describe only the first of them."""
    if not re.search(r"box ?plot|strip", str(chart.get("chart_type") or ""), re.IGNORECASE):
        return None
    encodings = chart.get("encodings") or {}
    given = [name for name in (_field(encodings.get("x")), _field(encodings.get("y"))) if name]
    if len(given) == 1:
        # one column on its own is one box over the whole table
        frame = frame.assign(**{ONE_BOX: "All rows"})
        encodings = {"x": ONE_BOX, "y": given[0]}
    axes = _measured_axes(frame, encodings, category=True)
    if axes is None:
        return None
    x, y = axes
    values = pd.DataFrame(
        {
            "name": frame[x].astype(object).where(frame[x].notna(), "(empty)").astype(str),
            "value": pd.to_numeric(frame[y], errors="coerce"),
        }
    ).dropna()
    groups = values.groupby("name", sort=True)["value"]
    if not 0 < groups.ngroups <= BOXES:
        return None
    rows = []
    for name, group in groups:
        low, q1, middle, q3, high = (float(group.quantile(at)) for at in (0, 0.25, 0.5, 0.75, 1))
        reach = OUTLIER_REACH * (q3 - q1)
        rows.append(
            {
                x: name,
                "lowest": round(low, 6),
                "lower_quarter": round(q1, 6),
                "median": round(middle, 6),
                "upper_quarter": round(q3, 6),
                "highest": round(high, 6),
                "rows": len(group),
                "unusual_rows": int((~group.between(q1 - reach, q3 + reach)).sum()),
            }
        )
    encoded = {"x": x, "y": "median"}
    return {
        "rows": rows,
        "chart": {
            "chart_type": "Boxplot",
            "encodings": encoded,
            "config": {
                "measure": y,
                **({"title": f"Spread of {y}"} if x == ONE_BOX else {}),
                "whiskers": "from the lowest to the highest value, no outliers left out",
                "unusual_rows": f"values more than {OUTLIER_REACH} box heights outside the box",
            },
        },
    }


def _trend(x: np.ndarray, y: np.ndarray, config: dict[str, Any]) -> dict[str, Any] | None:
    """The trend line through every point: its method, slope (a straight line only), the share of
    y's spread it accounts for, and the points to draw it with. None when it cannot be fitted."""
    method = str(config.get("regressionMethod") or "linear").lower()
    if method in ("log", "pow") and (x <= 0).any():
        return None
    if method in ("exp", "pow") and (y <= 0).any():
        return None
    try:
        order = {"quad": 2, "poly": min(6, max(1, int(config.get("polyOrder") or 3)))}.get(
            method, 1
        )
    except (TypeError, ValueError):
        order = 3
    if len(x) < order + 2 or len(np.unique(x)) <= order:
        return None
    on_x = np.log if method in ("log", "pow") else (lambda v: v)
    on_y = np.log if method in ("exp", "pow") else (lambda v: v)
    back = np.exp if method in ("exp", "pow") else (lambda v: v)
    fitted = np.polynomial.Polynomial.fit(on_x(x), on_y(y), order)

    def at(v: np.ndarray) -> np.ndarray:
        return back(fitted(on_x(v)))

    straight = order == 1 and method not in ("log", "exp", "pow")
    drawn = np.linspace(x.min(), x.max(), 2 if straight else TREND_POINTS)
    heights = at(drawn)
    spread = float(((y - y.mean()) ** 2).sum())
    if not np.isfinite(heights).all():
        return None
    share = 1 - float(((y - at(x)) ** 2).sum()) / spread if spread > 0 else None
    return {
        "slope": float((heights[1] - heights[0]) / (drawn[1] - drawn[0])) if straight else None,
        "explained": None if share is None else min(1.0, max(0.0, share)),
        "count": len(x),
        "line": [{"x": float(a), "y": float(b)} for a, b in zip(drawn, heights, strict=True)],
    }


def _point_summary(
    frame: pd.DataFrame, chart: dict[str, Any], *, whole_table: bool
) -> dict[str, Any] | None:
    """What a scatter or regression answer says over every row of ``frame``. Its trend lines are
    fitted here, because the rows shown are only the first MAX_ROWS. When the points are the
    table's own rows (``whole_table``), which are never shown, each point becomes the average of
    neighbouring rows instead. None when there is nothing to add."""
    chart_type = str(chart.get("chart_type") or "")
    trended = bool(re.search(r"regress", chart_type, re.IGNORECASE))
    if not trended and not (whole_table and re.search(r"scatter", chart_type, re.IGNORECASE)):
        return None
    encodings, config = chart.get("encodings") or {}, dict(chart.get("config") or {})
    axes = _measured_axes(frame, encodings, category=False)
    if axes is None:
        return None
    x, y = axes
    color = _field(encodings.get("color"))
    if color not in frame.columns or color in axes or frame[color].nunique() > TREND_GROUPS:
        color = None
    points = pd.DataFrame(
        {
            "x": pd.to_numeric(frame[x], errors="coerce").astype(float),
            "y": pd.to_numeric(frame[y], errors="coerce").astype(float),
            "group": frame[color].astype(str) if color else "",
        }
    ).dropna()
    if points.empty:
        return None
    groups = [(str(name), group) for name, group in points.groupby("group", sort=True)]
    out: dict[str, Any] = {}
    if trended:
        fits = [
            (name, _trend(group["x"].to_numpy(), group["y"].to_numpy(), config))
            for name, group in groups
        ]
        config["trends"] = [{"label": name or None, **fit} for name, fit in fits if fit]
    if whole_table:
        rows = []
        for name, group in groups:
            parts = min(AVERAGED_POINTS, len(group) // AVERAGED_ROWS)
            if parts < 2:
                continue
            part = pd.qcut(group["x"].rank(method="first"), parts, labels=False)
            for _, near in group.groupby(part):
                row: dict[str, Any] = {
                    x: round(float(near["x"].mean()), 3),
                    y: round(float(near["y"].mean()), 3),
                    "rows_averaged": len(near),
                }
                rows.append({**row, color: name} if color else row)
        if not rows:
            return None
        config["averaged"] = True
        out["rows"] = rows
    encoded = {"x": x, "y": y, **({"color": color} if color else {})}
    out["chart"] = {"chart_type": chart_type, "encodings": encoded, "config": config}
    return out


def _over_every_row(
    workspace: Any, content: dict[str, Any], chart: dict[str, Any], sources: list[pd.DataFrame]
) -> dict[str, Any] | None:
    """The chart of an answer counted, summed up or fitted over all its rows, when it needs them."""
    if not re.search(
        r"histogram|box ?plot|strip|regress|scatter",
        str(chart.get("chart_type") or ""),
        re.IGNORECASE,
    ):
        return None
    table = (content.get("virtual") or {}).get("table_name")
    if not table:
        return None
    frame = workspace.read_data_as_df(table)
    whole = any(
        _passes_through(source, len(frame), [str(c) for c in frame.columns]) for source in sources
    )
    try:
        return (
            _bin_histogram(frame, chart)
            or _box_summary(frame, chart)
            or _point_summary(frame, chart, whole_table=whole)
        )
    except (ValueError, TypeError, np.linalg.LinAlgError) as exc:
        # the answer still stands without it, drawn from the rows it shows
        log.warning("chart over every row failed: %s", type(exc).__name__)
        return None


def _put_summary(result: dict[str, Any], summed: dict[str, Any]) -> None:
    """The answer with its rows and chart replaced by what they come to over every row."""
    refined_goal = result.get("refined_goal") or {}
    if "rows" in summed:
        result["content"]["rows"] = summed["rows"]
        result["content"]["virtual"]["row_count"] = len(summed["rows"])
    refined_goal["chart"] = summed["chart"]
    if "binned" in summed:
        refined_goal["binned"] = summed["binned"]
    result["refined_goal"] = refined_goal


def _run_agent(
    req: ExploreRequest, root: str, on_text: Any = None, usage: _Usage | None = None
) -> dict[str, Any]:
    from data_formulator.agents.agent_data_transform import DataTransformationAgent
    from data_formulator.datalake.workspace import Workspace

    seen: list[dict[str, int]] = []
    if not _run_lock.acquire(blocking=False):
        return {"status": "error", "code": "EXPLORER_BUSY", "message": "Explorer is busy."}
    try:
        explanation = None
        try:
            workspace = Workspace("local:explorer", root_dir=root)
            inputs = req.inputs()
            frames = [_frame(item.table) for item in inputs]
            for item, frame in zip(inputs, frames, strict=True):
                workspace.write_parquet(frame, item.name)
            client = _measured(_model_client(req, usage or _Usage()), seen)
            if on_text is not None:
                client = _streamed(client, on_text)
            client = _SafeClient(client)
            agent = DataTransformationAgent(
                client=client,
                workspace=workspace,
                agent_coding_rules=req.coding_rules,
                language_instruction=req.language_instruction,
            )
            tables = [{"name": item.name} for item in inputs]
            if req.dialog:
                result = agent.followup(
                    tables,
                    req.dialog,
                    (req.data_sample or req.sample)[:FOLLOWUP_SAMPLE_ROWS],
                    req.question,
                )[0]
            else:
                result = agent.run(tables, req.question)[0]
            agent_seen = list(seen)
            if result.get("status") == "ok":
                refined_goal = result.get("refined_goal") or {}
                chart = refined_goal.get("chart")
                chart = chart if isinstance(chart, dict) else {}
                summed = _over_every_row(workspace, result["content"], chart, frames)
                if summed is not None:
                    _put_summary(result, summed)
                got = result["content"]
                got_rows = got["rows"][:MAX_ROWS]
                got_columns = list(got_rows[0]) if got_rows else []
                if req.explain and not any(
                    _passes_through(frame, int(got["virtual"]["row_count"]), got_columns)
                    for frame in frames
                ):
                    explanation = _explain(client, req, result.get("refined_goal") or {}, got_rows)
        finally:
            _release_sandbox_workers()
    finally:
        _run_lock.release()
    if result.get("status") != "ok":
        return _error(str(result.get("content") or "The agent did not produce a result."))
    content = result["content"]
    rows = content["rows"][:MAX_ROWS]
    refined = result.get("refined_goal") or {}
    dialog = result.get("dialog") or []
    digest = json.dumps(dialog, default=str, sort_keys=True)
    return {
        "status": "ok",
        "code": result.get("code", ""),
        "rows": rows,
        "row_count": int(content["virtual"]["row_count"]),
        "columns": list(rows[0]) if rows else [],
        "chart": refined.get("chart"),
        "refined_goal": refined,
        "dialog": dialog,
        "dialog_digest": hashlib.sha256(digest.encode()).hexdigest(),
        "explanation": explanation,
        "output_variable": refined.get("output_variable"),
        "model_saw": {
            "calls": len(agent_seen),
            "sample_rows": max((c["sample_rows"] for c in agent_seen), default=0),
            "prompt_chars": sum(c["prompt_chars"] for c in agent_seen),
        },
        "df_version": metadata.version("data_formulator"),
    }


def _outcome(future: Any, timeout: float) -> dict[str, Any]:
    try:
        return future.result(timeout=max(0.0, timeout))
    except FutureTimeout:
        return _error("The exploration timed out.")
    except Exception as exc:  # noqa: BLE001 - the agent and gateway fail many ways; reply, not crash
        return _error(f"{type(exc).__name__}: {exc}")


def _explore_stream(req: ExploreRequest) -> StreamingResponse:
    """/explore as NDJSON: each piece the model writes, then the answer."""
    started = time.monotonic()
    pieces: queue.Queue = queue.Queue()
    root = tempfile.mkdtemp(prefix="explorer_")
    usage = _Usage()
    future = _pool.submit(_run_agent, req, root, pieces.put, usage)

    def line(event: dict[str, Any]) -> str:
        return json.dumps(jsonable_encoder(event), ensure_ascii=False) + "\n"

    def events():
        try:
            while not (future.done() and pieces.empty()):
                if time.monotonic() - started > TIMEOUT_SECONDS:
                    break
                try:
                    piece = pieces.get(timeout=0.1)
                except queue.Empty:
                    continue
                if piece is None:
                    yield line({"event": "code", "reset": True})
                else:
                    yield line(
                        {
                            "event": "code",
                            "text": piece.replace(req.lease, "") if req.lease else piece,
                        }
                    )
            out = _outcome(future, TIMEOUT_SECONDS - (time.monotonic() - started))
        finally:
            _remove(root)
        yield line({"event": "result", "data": _finish(req, out, started, usage)})

    return StreamingResponse(
        events(),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"},
    )


def _finish(
    req: ExploreRequest, out: dict[str, Any], started: float, usage: _Usage
) -> dict[str, Any]:
    out.update(usage.told())
    if out["status"] != "ok" and req.lease:
        # a provider's auth error can echo the key it was given: the lease never leaves in a reply
        out["message"] = out["message"].replace(req.lease, "[lease]")
    log.info(
        "explore status=%s question_chars=%d row_count=%s seconds=%.2f",
        out["status"],
        len(req.question),
        out.get("row_count"),
        time.monotonic() - started,
    )
    return out


@app.post("/explore")
def explore(req: ExploreRequest) -> Any:
    if req.stream:
        return _explore_stream(req)
    started = time.monotonic()
    root = tempfile.mkdtemp(prefix="explorer_")
    usage = _Usage()
    try:
        out = _outcome(_pool.submit(_run_agent, req, root, None, usage), TIMEOUT_SECONDS)
    finally:
        _remove(root)
    return _finish(req, out, started, usage)


class _UnsupportedChartType(ValueError):
    pass


def _chart_result(
    result: dict[str, Any], number: int, *, summed: bool = False
) -> tuple[dict, dict]:
    """One chart of a report. ``summed``: the chart was counted or fitted over every row already
    and is passed on as it is named, for the page to draw."""
    from data_formulator.workflows.create_vl_plots import (
        assemble_vegailte_chart,
        coerce_field_type,
        get_chart_template,
        resolve_field_type,
    )

    content = result["content"]
    rows = content.get("rows", [])[:MAX_ROWS]
    frame = pd.DataFrame.from_records(rows)
    chart = (result.get("refined_goal") or {}).get("chart") or {}
    chart_type = chart.get("chart_type", "Bar Chart")
    if not get_chart_template(chart_type):
        raise _UnsupportedChartType()
    encodings = chart.get("encodings") or {}
    channels = {
        channel: {
            "field": field,
            "type": coerce_field_type(chart_type, channel, resolve_field_type(frame[field], field)),
        }
        for channel, field in encodings.items()
        if field and field in frame.columns
    }
    if summed:
        spec = chart
    else:
        spec = assemble_vegailte_chart(frame, chart_type, channels, config=chart.get("config"))
        spec.pop("data", None)
    identifier = f"chart-{number}"
    title = (result.get("refined_goal") or {}).get("display_instruction") or identifier
    block = {
        "type": "chart",
        "chart_id": identifier,
        "title": title,
        "chart": spec,
        "rows": rows,
        "row_count": int(content.get("virtual", {}).get("row_count", len(rows))),
        "columns": list(frame.columns),
        "code": result.get("code", ""),
        "insight": None,
        "evidence": {
            "refined_goal": result.get("refined_goal") or {},
            "rows_complete": (
                content.get("virtual", {}).get("row_count") is not None
                and int(content["virtual"]["row_count"]) <= len(rows)
            ),
            "source_use": "unverified",
        },
    }
    table_ref = content.get("virtual", {}).get("table_name", identifier)
    descriptor = {
        "chart_id": identifier,
        "chart_type": chart_type,
        "encodings": encodings,
        "table_ref": table_ref,
        "chart_data": {"name": table_ref, "rows": rows},
        "code": result.get("code", ""),
    }
    return block, descriptor


def _table_result(result: dict[str, Any], number: int) -> dict:
    content = result["content"]
    rows = content.get("rows", [])[:MAX_ROWS]
    row_count = content.get("virtual", {}).get("row_count")
    return {
        "type": "table",
        "title": (result.get("refined_goal") or {}).get("display_instruction")
        or f"Result {number}",
        "rows": rows,
        "row_count": int(row_count) if row_count is not None else len(rows),
        "columns": list(rows[0]) if rows else [],
        "code": result.get("code", ""),
        "evidence": {
            "refined_goal": result.get("refined_goal") or {},
            "rows_complete": row_count is not None and int(row_count) <= len(rows),
            "source_use": "unverified",
            "chart_unavailable": True,
        },
    }


def _report_blocks(
    text: str, charts: list[dict], tables: dict[str, dict] | None = None
) -> list[dict]:
    by_id = {chart["chart_id"]: chart for chart in charts} | (tables or {})
    used = set()
    blocks = []
    last = 0
    for match in re.finditer(r"!\[([^\]]*)\]\((?:chart|table)://([^\)]+)\)", text):
        if text[last : match.start()].strip():
            blocks.append({"type": "markdown", "text": text[last : match.start()].strip()})
        if match.group(2) in by_id:
            blocks.append(by_id[match.group(2)])
            used.add(match.group(2))
        last = match.end()
    if text[last:].strip():
        blocks.append({"type": "markdown", "text": text[last:].strip()})
    blocks.extend(c for c in charts if c["chart_id"] not in used)
    return blocks


def _release_report(state):
    if not state["released"]:
        state["released"] = True
        _run_lock.release()


def _analyze(req: AnalyzeRequest, state: dict):
    from data_formulator.agents.agent_report_gen import ReportGenAgent
    from data_formulator.agents.data_agent import DataAgent
    from data_formulator.datalake.workspace import Workspace

    root = None
    stage = "workspace"

    def emit(event):
        payload = json.dumps(event, default=str, ensure_ascii=False)
        return (payload.replace(req.lease, "[lease]") if req.lease else payload) + "\n"

    try:
        root = tempfile.mkdtemp(prefix="explorer_report_")
        workspace = Workspace("local:explorer", root_dir=root)
        inputs = req.inputs()
        frames = [_frame(item.table) for item in inputs]
        for item, frame in zip(inputs, frames, strict=True):
            workspace.write_parquet(frame, item.name)
        tables = [{"name": item.name} for item in inputs]
        client = _SafeClient(
            _model_client(req, state.setdefault("usage", _Usage())),
            deadline=state.get("deadline", time.monotonic() + TIMEOUT_SECONDS),
            cancelled=state.get("cancelled"),
        )
        agent = DataAgent(client=client, workspace=workspace, max_iterations=req.max_steps)
        charts, descriptors, fallback_tables = [], [], []
        stage = "exploration"
        last_error = False
        for event in agent.run(tables, req.question):
            kind = event.get("type")
            if kind == "clarify":
                yield emit(
                    {
                        "type": "error",
                        "code": "REPORT_CLARIFICATION_REQUIRED",
                        "stage": stage,
                        "message": "The report requires clarification.",
                    }
                )
                yield emit(
                    {"type": "final", "status": "error", "code": "REPORT_CLARIFICATION_REQUIRED"}
                )
                return
            if kind == "delegate":
                last_error = False
                break
            if kind == "tool_start" and event.get("tool") == "explore":
                yield emit(
                    {
                        "type": "progress",
                        "phase": "explore",
                        "label": event.get("purpose") or "Exploring",
                    }
                )
            elif kind == "action":
                yield emit(
                    {
                        "type": "progress",
                        "phase": "explore",
                        "label": event.get("display_instruction") or "Exploring",
                    }
                )
            elif kind == "result" and event.get("status") == "success":
                last_error = False
                stage = "chart"
                result = event["content"]["result"]
                named = (result.get("refined_goal") or {}).get("chart") or {}
                summed = _over_every_row(workspace, result["content"], named, frames)
                if summed is not None:
                    _put_summary(result, summed)
                try:
                    block, descriptor = _chart_result(
                        result, len(charts) + 1, summed=summed is not None
                    )
                except _UnsupportedChartType:
                    fallback_tables.append(_table_result(result, len(fallback_tables) + 1))
                    stage = "exploration"
                    yield emit(
                        {
                            "type": "progress",
                            "phase": "explore",
                            "label": "Chart unavailable; result table retained",
                        }
                    )
                    continue
                stage = "exploration"
                charts.append(block)
                descriptors.append(descriptor)
                yield emit({"type": "chart", "chart": block})
            elif kind in ("completion", "explain"):
                last_error = False
                yield emit(
                    {"type": "progress", "phase": "summary", "label": "Exploration complete"}
                )
            elif kind == "error":
                last_error = True
                yield emit(
                    {"type": "progress", "phase": "error", "label": "An exploration step failed"}
                )
        if last_error:
            yield emit(
                {
                    "type": "error",
                    "code": "REPORT_EXPLORATION_FAILED",
                    "stage": stage,
                    "message": "Report exploration failed.",
                }
            )
            yield emit({"type": "final", "status": "error", "code": "REPORT_EXPLORATION_FAILED"})
            return
        stage = "report_generation"
        yield emit({"type": "progress", "phase": "report", "label": "Writing report"})
        chunks, report_tables = [], {}
        for event in ReportGenAgent(client=client, workspace=workspace).run(
            tables, descriptors, req.question
        ):
            if event.get("type") == "text_delta":
                chunks.append(event.get("content", ""))
            elif event.get("type") == "embed_chart":
                chunks.append(f"![{event.get('caption', '')}](chart://{event.get('chart_id', '')})")
            elif event.get("type") == "embed_table":
                table_id = str(event.get("table_id", ""))
                rows = list(event.get("rows") or [])
                report_tables[table_id] = {
                    "type": "table",
                    "title": event.get("title") or table_id,
                    "rows": rows[:50],
                    "row_count": event.get("row_count", len(rows)),
                    "columns": event.get("columns") or (list(rows[0]) if rows else []),
                }
                chunks.append(f"![](table://{table_id})")
        narrative = "".join(chunks)
        if narrative.startswith("Error generating report:"):
            yield emit(
                {
                    "type": "error",
                    "code": "REPORT_GENERATION_FAILED",
                    "stage": stage,
                    "message": "Report generation failed.",
                }
            )
            yield emit({"type": "final", "status": "error", "code": "REPORT_GENERATION_FAILED"})
            return
        if not narrative.strip():
            yield emit(
                {
                    "type": "error",
                    "code": "REPORT_EMPTY",
                    "stage": stage,
                    "message": "Report generation returned no content.",
                }
            )
            yield emit({"type": "final", "status": "error", "code": "REPORT_EMPTY"})
            return
        stage = "report_assembly"
        summary = next(
            (
                line.strip()
                for line in narrative.splitlines()
                if line.strip() and not line.lstrip().startswith(("#", "!["))
            ),
            "",
        )[:500]
        report = {
            "title": req.question,
            "summary": summary,
            "blocks": _report_blocks(narrative, charts, report_tables) + fallback_tables,
            "evidence": {
                "df_version": metadata.version("data_formulator"),
                "source_use": "unverified",
                "narrative_verified": False,
            },
        }
        for block in report["blocks"]:
            yield emit({"type": "report_block", "block": block})
        yield emit({"type": "report", "report": report})
        yield emit({"type": "final", "status": "ok"})
    except Exception as exc:  # noqa: BLE001 - agent failures are sanitized at this boundary
        frames = [
            (os.path.basename(f.filename), f.lineno)
            for f in traceback.extract_tb(exc.__traceback__)
            if os.path.basename(f.filename) in {"app.py", "create_vl_plots.py"}
        ]
        log.warning(
            "report failed: stage=%s exception=%s frames=%s", stage, type(exc).__name__, frames
        )
        yield emit(
            {
                "type": "error",
                "code": "REPORT_EXECUTION_FAILED",
                "stage": stage,
                "message": "Report generation failed.",
            }
        )
        yield emit({"type": "final", "status": "error", "code": "REPORT_EXECUTION_FAILED"})
    finally:
        try:
            _release_sandbox_workers()
        finally:
            if root is not None:
                _remove(root)
            _release_report(state)


@app.post("/analyze")
def analyze(req: AnalyzeRequest):
    if not _run_lock.acquire(blocking=False):
        return JSONResponse(status_code=409, content={"code": "EXPLORER_BUSY"})
    state = {"released": False}
    return _ReportResponse(_stream_analyze(req, state), state)


async def _stream_analyze(req: AnalyzeRequest, state: dict):
    iterator = _analyze(req, state)
    pending = None
    deadline = time.monotonic() + TIMEOUT_SECONDS
    state["deadline"] = deadline
    state["cancelled"] = threading.Event()
    usage = state["usage"] = _Usage()
    told = usage.totals()

    def spent() -> str | None:
        """A line with the tokens spent so far, when they changed: the reader may be stopped at
        any time and still has to book them."""
        nonlocal told
        if usage.totals() == told:
            return None
        told = usage.totals()
        return json.dumps({"type": "usage", **told}) + "\n"

    def close_after_call(_future):
        try:
            iterator.close()
        finally:
            _release_report(state)

    try:
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                state["cancelled"].set()
                yield (
                    json.dumps(
                        {
                            "type": "error",
                            "code": "REPORT_TIMEOUT",
                            "stage": "timeout",
                            "message": "Report generation timed out.",
                        }
                    )
                    + "\n"
                )
                yield (
                    json.dumps({"type": "final", "status": "error", "code": "REPORT_TIMEOUT"})
                    + "\n"
                )
                break
            pending = _pool.submit(next, iterator, None)
            try:
                event = await asyncio.wait_for(
                    asyncio.shield(asyncio.wrap_future(pending)), remaining
                )
            except TimeoutError:
                state["cancelled"].set()
                state["deferred"] = True
                pending.add_done_callback(close_after_call)
                pending = None
                yield (
                    json.dumps(
                        {
                            "type": "error",
                            "code": "REPORT_TIMEOUT",
                            "stage": "timeout",
                            "message": "Report generation timed out.",
                        }
                    )
                    + "\n"
                )
                yield (
                    json.dumps({"type": "final", "status": "error", "code": "REPORT_TIMEOUT"})
                    + "\n"
                )
                break
            pending = None
            if line := spent():
                yield line
            if event is None:
                break
            yield event
    finally:
        if pending is not None:
            state["cancelled"].set()
            state["deferred"] = True
            pending.add_done_callback(close_after_call)
        elif not state.get("deferred"):
            with anyio.CancelScope(shield=True):
                await anyio.to_thread.run_sync(iterator.close)
                _release_report(state)


class _ReportResponse(StreamingResponse):
    def __init__(self, content, state):
        super().__init__(content, media_type="application/x-ndjson")
        self.state = state

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            with anyio.CancelScope(shield=True):
                await self.body_iterator.aclose()
                if not self.state.get("deferred"):
                    _release_report(self.state)
