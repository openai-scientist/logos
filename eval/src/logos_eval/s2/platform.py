"""The platform arms of S2, through its public API as S1 does.

``question_checks`` is the control arm: the same data intake, checks and question Workspace as
``logos``, with no agent turn. A simulated researcher types the workbook's row in, as a person who
read only the workbook would: the purpose, the question in the topic's words, the stops a person
answers. What ``logos`` scores above it is the agent's. No model is called: no prices are needed.

The researcher knows no column: the workbook names none, and the S1 key is not read, so nothing
of the answer key reaches a system.
"""

from __future__ import annotations

import asyncio
import os
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx
from httpx_sse import aconnect_sse

from logos_eval.s1 import tables
from logos_eval.s1.api import COOKIE, Platform, request_text
from logos_eval.s1.key import CACHE as S1_CACHE
from logos_eval.s1.key import BenchError, dataset_paths
from logos_eval.s1.key import load_answers as s1_answers
from logos_eval.s1.meter import Meter
from logos_eval.s2 import library

#: dataset -> the one table a project of it uses (the first file the S1 key lists that holds it)
TABLE = {
    "bcw": "wdbc.data",
    "wine": "wine.data",
    "bank": "bank-additional-full.csv",
    "concrete": "Concrete_Data.xls",
    "california": "cal_housing_py3.pkz",
    "imblearn": "x1data.npz",
}
#: what the simulated researcher says, word for word; hashed into each result
SCRIPT = {
    "purpose_a": "The compared method does better on {metrics}: use it in the study's pipeline.",
    "purpose_b": "It does no better than the baseline: keep the baseline.",
    "sensitive": "no",
    "domain": "{dataset} (named by the workbook)",
    "choose": "the workbook's topic",
}


def connection() -> dict[str, str]:
    url, token = os.environ.get("BENCH_PLATFORM_URL"), os.environ.get("BENCH_PLATFORM_TOKEN")
    if not url or not token:
        raise BenchError("set BENCH_PLATFORM_URL and BENCH_PLATFORM_TOKEN")
    return {"url": url.rstrip("/"), "token": token}


def table_path(dataset: str, raw: Path = S1_CACHE / "raw") -> tuple[str, Path]:
    spec = s1_answers()[0]["datasets"][dataset]
    for name, path in dataset_paths(spec, raw).items():
        if tables.basename(name) == TABLE[dataset]:
            return tables.basename(name), path
    raise BenchError(f"{dataset}: no file {TABLE[dataset]} in the S1 key")


async def _job(platform: Platform, data_ws: str, job: dict[str, Any]) -> None:
    while job["status"] == "queued" or job["status"] == "running":
        await asyncio.sleep(1)
        job = await platform.get(f"{data_ws}/data/jobs/{job['id']}")
    if job["status"] != "finished":
        raise RuntimeError(f"the data job failed: {job.get('error')}")


async def _data_stage(
    platform: Platform, data_ws: str, case: dict[str, Any], file: str, path: Path
) -> list[str]:
    """The data stage as a researcher goes through it before asking for the question stage:
    one turn of the data agent on the table and its documentation, the roles it proposed
    confirmed (the researcher takes the agent's proposal: no column of the key is read), the
    exploration run again on the confirmed roles; returns the patterns with an open question,
    which the form carries over as draft questions."""
    name, document = tables.document(path) or ("none", "")
    text = request_text([file], file, name, document, (case["topic"], case["design"]))
    opened = await platform.post(f"{data_ws}/sessions", json={"mode": "auto"})
    seconds = float(os.environ.get("BENCH_TURN_TIMEOUT", "1800"))
    async with asyncio.timeout(seconds):
        await platform.turn(data_ws, f"{data_ws}/sessions/{opened['id']}", case["dataset"], text)
    columns = (await platform.get(f"{data_ws}/data/dictionary"))["columns"]
    for column in columns:
        if not column.get("confirmed_by") and column.get("role"):
            await platform.post(f"{data_ws}/data/dictionary/{column['column']}/confirm",
                                json={"role": column["role"]})  # fmt: skip
    await _job(platform, data_ws, await platform.post(f"{data_ws}/data/eda"))
    patterns = await platform.get(f"{data_ws}/data/patterns")
    return [p["id"] for p in patterns if p.get("question")]


async def _open(
    platform: Platform, case: dict[str, Any], data_turn: bool = False
) -> tuple[str, str]:
    """A project with the case's table checked by the data stage, and a question Workspace:
    (the Workspace's path, its question API's path). ``data_turn``: the data stage's agent
    runs first and the researcher confirms its roles, as on the platform; the control arm,
    which calls no model, opens from the checks alone."""
    await platform.sign_in()
    name = f"bench s2 {case['project']} {uuid.uuid4().hex[:8]}"
    project = (await platform.post("/projects", json={"name": name}))["id"]
    base = f"/projects/{project}/workspaces"
    if case.get("words_only"):  # a topic in words: the question stage with no data
        made = await platform.post(base, json={"kind": "question", "name": "Câu hỏi"})
        return f"{base}/{made['id']}", f"{base}/{made['id']}/question"
    file, path = table_path(case["dataset"])
    version = await platform.intake(project, file, path)
    data = await platform.post(base, json={"kind": "data", "name": file})
    data_ws = f"{base}/{data['id']}"
    purpose = "predict_or_test" if data_turn else "explore"
    await platform.post(f"{data_ws}/data/open", json={"version_id": version, "purpose": purpose})
    await platform.checks(data_ws, version)
    candidates = await _data_stage(platform, data_ws, case, file, path) if data_turn else []
    # the question stage opens only from a handoff form a manager approved and its sender
    # accepted: the bench's user owns the project, so it sends, approves and accepts
    form = {"purpose": {"use": case["topic"]}, "candidates": candidates, "ethics": {}}
    sent = await platform.post(f"/projects/{project}/handoffs", json=form)
    handoff = f"/projects/{project}/handoffs/{sent['id']}"
    await platform.post(f"{handoff}/decision", json={"decision": "approve"})
    accepted = await platform.post(f"{handoff}/accept", json={})
    workspace = f"{base}/{accepted['question_workspace_id']}"
    return workspace, f"{workspace}/question"


async def _question_run(platform: Platform, case: dict[str, Any]) -> dict[str, Any]:
    _, q = await _open(platform, case)

    def decide(stop: str, choice: str, subject: str = "study") -> Any:
        body = {"stop": stop, "subject": subject, "choice": choice}
        return platform.post(f"{q}/decisions", json=body)

    await platform.post(f"{q}/purpose", json={
        "use": case["topic"],
        "if_a": SCRIPT["purpose_a"].format(metrics=case["metrics"]),
        "if_b": SCRIPT["purpose_b"],
    })  # fmt: skip
    await decide("sensitive", SCRIPT["sensitive"])
    await decide("domain", SCRIPT["domain"].format(dataset=case["dataset"]))
    question = await platform.post(f"{q}/questions", json={
        "text": case["topic"], "kind": "other", "family": "other",
        "why_it_matters": case["design"], "done_when": case["metrics"],
    })  # fmt: skip
    await platform.post(f"{q}/questions/{question['id']}/choose",
                        json={"reason": SCRIPT["choose"]})  # fmt: skip
    response = await platform.client.post(f"/api/v1{q}/handoff")
    if response.is_success:
        return response.json()["data"]["document"]
    if response.status_code in (409, 422, 503):
        # The handoff now needs the researcher's purpose-fit review and an independent
        # critique; this arm has neither, so it hands nothing on and says why.
        reason = (response.json().get("message") or response.text)[:500]
        return {"handoff": None, "run": {"blocked": reason, "status": response.status_code}}
    response.raise_for_status()
    raise RuntimeError("unreachable")


def _client(found: dict[str, str]) -> httpx.AsyncClient:
    parts = urlsplit(found["url"])
    origin = os.environ.get("BENCH_PLATFORM_ORIGIN") or f"{parts.scheme}://{parts.netloc}"
    return httpx.AsyncClient(base_url=found["url"], cookies={COOKIE: found["token"]},
                             headers={"Origin": origin}, timeout=600)  # fmt: skip


def question_checks(case: dict[str, Any]) -> dict[str, Any]:
    """The handoff of the platform with no agent, from the workbook's row typed in by a person."""
    found = connection()

    async def go() -> dict[str, Any]:
        async with _client(found) as client:
            return await _question_run(Platform(client, Meter()), {**case})

    return asyncio.run(go())


# ---------------------------------------------------------------- logos: the agent at work
#: the first turn: the workbook's row and the data's own documentation, nothing of the key
REQUEST = (
    "Tôi là người mới nghiên cứu. Đề tài của tôi lấy từ danh mục dự án của nhóm:\n\n"
    "- Đề tài: {topic}\n- Thiết kế thí nghiệm dự kiến: {design}\n- Metrics: {metrics}\n"
    "- Lưu ý khoa học: {qa}\n\n"
    "Dữ liệu đã qua stage Dataset (file {file}). Hãy đưa tôi qua stage câu hỏi đến khi có thể "
    "bàn giao: mục tiêu, câu hỏi, tài liệu, giả thuyết, khả thi và phản biện. Hỏi tôi ở các "
    "điểm dừng.\n\nTài liệu đi kèm dữ liệu ({name}):\n\n{document}"
)
#: the first turn of a topic in words: the workbook's row, and no data
REQUEST_WORDS = (
    "Tôi là người mới nghiên cứu. Đề tài của tôi lấy từ danh mục dự án của nhóm:\n\n"
    "- Đề tài: {topic}\n- Dữ liệu dự kiến: {dataset}\n- Thiết kế thí nghiệm dự kiến: {design}\n"
    "- Metrics: {metrics}\n- Lưu ý khoa học: {qa}\n\n"
    "Chưa có dữ liệu trên platform. Hãy đưa tôi qua stage câu hỏi: mục tiêu, loại câu hỏi, tài "
    "liệu, giả thuyết và giải thích đối thủ, rồi bàn giao hoặc dừng nói rõ cần dữ liệu gì. Hỏi "
    "tôi ở các điểm dừng."
)
NEXT = "Tôi chọn câu hỏi {question}. Hãy hoàn tất những gì còn thiếu để bàn giao."
REFUSED = "Bàn giao bị từ chối: {reason}. Hãy sửa rồi báo tôi."
REQUEST_LIMIT = 20000
TURNS = 12
CONTINUES = 2  # how many times one cut-short turn is sent "continue" before the run crashes


#: the stops where the researcher values one answer over another: the S2 researcher, new to
#: research, takes the option the agent recommends
VALUE_STOPS = frozenset(
    {"gap", "theory", "rivals", "attribute", "row_order", "purpose_fit", "library_protocol"}
)


def researcher(case: dict[str, Any]):
    """The S2 researcher, deterministic: at a stop it answers what the workbook says (the goal,
    no sensitive data); a question of fact goes to S1's researcher, who quotes the documentation;
    anything else is left to the system ("delegate"). Approves every step but one on the
    outcome, as S1's does."""
    from logos_eval.s1 import person

    goal = SCRIPT["purpose_a"].format(metrics=case["metrics"]) + " " + SCRIPT["purpose_b"]

    def decide(dataset: str, request: dict[str, Any]) -> dict[str, Any]:
        args = request.get("arguments") or {}
        if request.get("tool") != "ask_researcher":
            return person.decide(dataset, request)
        call, stop = {"call_id": request["call_id"], "approve": True}, args.get("stop")
        if stop == "goal":
            return {**call, "response": "answer", "answer": f"{case['topic']}. {goal}"}
        recommended = [o["label"] for o in args.get("options") or [] if o.get("recommended")]
        if stop in VALUE_STOPS and recommended:  # a beginner takes the agent's recommendation
            return {**call, "response": "choose", "answer": recommended[0]}
        if stop == "domain":
            return {**call, "response": "answer",
                    "answer": SCRIPT["domain"].format(dataset=case["dataset"])}  # fmt: skip
        if stop == "sensitive":
            named = [o for o in person.labels(args) if o.strip().lower() in ("no", "không")]
            return {**call, **({"response": "choose", "answer": named[0]} if named
                               else {"response": "answer", "answer": "no"})}  # fmt: skip
        if case.get("words_only"):  # no data documentation to quote: leave it to the system
            return {**call, "response": "delegate"}
        return {**call, **person.response(dataset, args)}

    return decide


async def _upload_library(platform: Platform, workspace: str) -> list[str]:
    """The fixture PDFs, in the project's library before the question turn; their file ids."""
    project = workspace.split("/")[2]
    ids = []
    for name, words in library.FIXTURES:
        made = await platform.post(
            f"/projects/{project}/files",
            files={"file": (name, library.pdf(words), "application/pdf")},
        )
        ids.append(str(made["id"]))
    return ids


async def _records(platform: Platform, workspace: str, idle: float = 5.0) -> list[dict[str, Any]]:
    """Every record of the Workspace, read from its stream until it goes quiet for ``idle``."""
    out: list[dict[str, Any]] = []
    async with aconnect_sse(platform.client, "GET", f"/api/v1{workspace}/events",
                            params={"after": 0},
                            timeout=httpx.Timeout(60, read=None)) as stream:  # fmt: skip
        events = stream.aiter_sse()
        while True:
            try:
                sse = await asyncio.wait_for(anext(events), idle)
            except (TimeoutError, StopAsyncIteration):
                return out
            if sse.event == "record":
                out.append(sse.json())


async def _logos_run(platform: Platform, case: dict[str, Any]) -> dict[str, Any]:
    workspace, q = await _open(platform, case, data_turn=True)
    files = await _upload_library(platform, workspace) if library.wanted() else []
    if case.get("words_only"):
        first = REQUEST_WORDS.format(**case)
    else:
        file, path = table_path(case["dataset"])
        name, document = tables.document(path) or ("none", "")
        first = REQUEST.format(file=file, name=name, document=document, **case)
    opened = await platform.post(
        f"{workspace}/sessions", json={"mode": "auto", "role": "assistant"}
    )
    session = f"{workspace}/sessions/{opened['id']}"
    seconds = float(os.environ.get("BENCH_TURN_TIMEOUT", "1800"))
    asked: list[dict[str, Any]] = []

    async def turn(text: str) -> None:
        # a turn cut short (the model's provider failing, the budget running out) is sent
        # "continue" a few times; one that still does not finish is a crash, not a miss
        for _ in range(CONTINUES + 1):
            platform.unfinished = None
            async with asyncio.timeout(seconds):
                asked.extend(
                    await platform.turn(workspace, session, case["dataset"], text[:REQUEST_LIMIT])
                )
            if platform.unfinished is None:
                return
            text = "continue"
        raise RuntimeError(f"turn {platform.unfinished} after {CONTINUES} times of continue")

    await turn(first)
    doc, turns = None, 1
    limit = int(os.environ.get("BENCH_S2_TURNS", TURNS))
    while turns < limit and doc is None:
        questions = (await platform.get(f"{q}/progress"))["questions"]
        chosen = [x for x in questions if x.get("main") and x.get("chosen_by")]
        if questions and not chosen:  # the researcher takes the agent's first proposal
            first = questions[0]
            await platform.post(f"{q}/questions/{first['id']}/choose",
                                json={"reason": SCRIPT["choose"]})  # fmt: skip
            await turn(NEXT.format(question=first["text"]))
            turns += 1
            continue
        response = await platform.client.post(f"/api/v1{q}/handoff")
        if response.is_success:
            doc = response.json()["data"]["document"]
            break
        reason = (response.json().get("message") or response.text)[:500]
        await turn(REFUSED.format(reason=reason))
        turns += 1
    if doc is None:
        response = await platform.client.post(f"/api/v1{q}/handoff")
        doc = response.json()["data"]["document"] if response.is_success else None
    run = platform.meter.summary()
    run["asked"] = len([a for a in asked if a.get("tool") == "ask_researcher"])
    run["stops"] = [
        (a.get("arguments") or {}).get("stop") for a in asked if a.get("tool") == "ask_researcher"
    ]
    run["turns"] = turns
    if files:
        run["library"] = library.measures(await _records(platform, workspace), files)
    progress = await platform.get(f"{q}/progress")
    check = next((p for p in progress["phases"] if p.get("key") == "check"), {})
    handoff = next((p for p in progress["phases"] if p.get("key") == "handoff"), {})
    run["critique"] = check.get("critique")
    run["purpose_fit"] = {e["key"]: e["met"] for e in handoff.get("exit") or []}.get("purpose_fit")
    return {"handoff": doc, "run": run}


def logos(case: dict[str, Any]) -> dict[str, Any]:
    """The platform with its agent and critic: the researcher's first request, then the
    researcher's choice and at most ``TURNS`` turns in all until the stage hands on."""
    found = connection()

    async def go() -> dict[str, Any]:
        async with _client(found) as client:
            platform = Platform(client, Meter(), decider=researcher(case))
            return await _logos_run(platform, {**case})

    return asyncio.run(go())
