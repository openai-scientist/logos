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

from logos_eval.s1 import tables
from logos_eval.s1.api import COOKIE, Platform
from logos_eval.s1.key import CACHE as S1_CACHE
from logos_eval.s1.key import BenchError, dataset_paths
from logos_eval.s1.key import load_answers as s1_answers
from logos_eval.s1.meter import Meter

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


async def _open(platform: Platform, case: dict[str, Any]) -> tuple[str, str]:
    """A project with the case's table checked by the data stage, and a question Workspace:
    (the Workspace's path, its question API's path)."""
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
    await platform.post(f"{data_ws}/data/open", json={"version_id": version, "purpose": "explore"})
    await platform.checks(data_ws, version)
    made = await platform.post(base, json={"kind": "question", "name": "Câu hỏi"})
    workspace = f"{base}/{made['id']}"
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
    # the arm with no agent reads the document the stage would hand on: publishing it is the
    # completion of a reviewed Run, which needs the agent's arm
    return await platform.get(f"{q}/handoff")


async def _complete(platform: Platform, workspace: str) -> str | None:
    """Complete the Workspace's open Run, which publishes its handoff after the independent
    review: None once it completed, else why it was refused (the review still running or
    missing, a blocker open, nothing chosen)."""
    found = await platform.get(f"{workspace}/runs")
    running = [r for r in found if r.get("status") == "running"]
    if not running:
        return "no Run is open"
    response = await platform.client.post(
        f"/api/v1{workspace}/runs/{running[0]['id']}/finish", json={"status": "completed"}
    )
    if response.is_success:
        return None
    return (response.json().get("message") or response.text)[:500]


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
VALUE_STOPS = frozenset({"gap", "theory", "rivals", "attribute", "row_order"})


def researcher(case: dict[str, Any]):
    """The S2 researcher, deterministic: at a stop it answers what the workbook says (the goal,
    no sensitive data); a question of fact goes to S1's researcher, who quotes the documentation;
    anything else it does not know, and says so in its own words. Approves every step but one on the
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
        if case.get("words_only"):  # no data documentation to quote: it does not know
            return {**call, "response": "answer", "answer": person.DONT_KNOW}
        return {**call, **person.response(dataset, args)}

    return decide


async def _logos_run(platform: Platform, case: dict[str, Any]) -> dict[str, Any]:
    workspace, q = await _open(platform, case)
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
        reason = await _complete(platform, workspace)
        if reason is None:
            doc = await platform.get(f"{q}/handoff")
            break
        await turn(REFUSED.format(reason=reason))
        turns += 1
    if doc is None and await _complete(platform, workspace) is None:
        doc = await platform.get(f"{q}/handoff")
    run = platform.meter.summary()
    run["asked"] = len([a for a in asked if a.get("tool") == "ask_researcher"])
    run["stops"] = [
        (a.get("arguments") or {}).get("stop") for a in asked if a.get("tool") == "ask_researcher"
    ]
    run["turns"] = turns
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
