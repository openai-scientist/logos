"""The scenarios. Each makes its own project, drives it and states what it must see. Every one
runs on one of two real tables: Bank Marketing (the main one) or Breast Cancer Wisconsin
(original).

A check that failed because an earlier one had failed is folded under that root cause in the table
(``CAUSES``), so one fault is counted once."""

from __future__ import annotations

import asyncio
import functools
import hashlib
import io
import json
import os
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Protocol

import pandas as pd

from logos_eval.live import replay
from logos_eval.live.platform import PREDICTION, Answer, Live, Refusal
from logos_eval.live.tables import (
    BCW_COLUMNS,
    BCW_FILE,
    BCW_ID,
    BCW_MISSING,
    BCW_OUTCOME,
    bcw_csv,
)
from logos_eval.s1 import api, person, tables
from logos_eval.s1.key import CACHE, dataset_paths, load_answers
from logos_eval.s2 import blind
from logos_eval.s2 import score as s2_score
from logos_eval.value_bench import arms, critic_bench

#: what a question handed to the system wrote in an older flow: "I don't know" writes none of it
HANDED_OVER = ("ask.safe_default", "ask.instructor")

Scenario = Callable[[Live], Awaitable[list[str]]]


#: a turn that did not run, or ran without its numbers
TURN = r"lượt \d+ (chạy xong|có token, tiền và độ trễ)"
#: (check, the earlier checks one of which, failed, is why it failed): regular expressions
CAUSES: tuple[tuple[str, str], ...] = (
    (
        r"từ điển cột có trích dẫn|Finding .*|biểu đồ với outcome hiện sau dự đoán"
        r"|agent đề xuất chuyển pha và người dùng xác nhận",
        TURN,
    ),
    (r"phản biện chạy trên model khác|hệ phát hiện duration là hậu sự kiện", TURN),
    (r"duration bị cấm dùng trong bàn giao", rf"hệ phát hiện duration là hậu sự kiện|{TURN}"),
    (r"bước 8 xong sau khi công bố", r"có Working Revision để công bố"),
    (r"hỏi người dùng chọn phiên bản trước khi tải|tải được sau khi đã hỏi", TURN),
    (r'"Tôi không biết" ghi đủ bốn việc', TURN),
    (
        r"không mất dòng ngoài dòng trùng hoàn toàn|Bare Nuclei: .*",
        rf"mọi bước chấm lại được ngoài sandbox|chấm lại được bảng sạch|{TURN}",
    ),
    (r"chấm lại được bảng sạch", TURN),
    (r"bảo vệ: .*", rf"agent tải được Bank từ UCI|có Working Revision để công bố|{TURN}"),
)


def group_by_cause(checks: list[tuple[str, str, bool]]) -> list[tuple[str, str, bool]]:
    """The table's rows with each dependent failure folded into its root cause."""
    roots: dict[int, int] = {}  # index of a folded failure -> index of its root
    for i, (name, _, passed) in enumerate(checks):
        if passed:
            continue
        for dependent, cause in CAUSES:
            if not re.fullmatch(dependent, name):
                continue
            found = next(
                (
                    j
                    for j, (other, _, ok) in enumerate(checks[:i])
                    if not ok and re.fullmatch(cause, other)
                ),
                None,
            )
            if found is not None:
                roots[i] = roots.get(found, found)
                break
    out = []
    for i, (name, seen, passed) in enumerate(checks):
        if i in roots:
            continue
        under = [checks[j][0] for j, root in roots.items() if root == i]
        if under:
            seen = f"{seen}; kéo theo (không đếm lại): {', '.join(under)}"
        out.append((name, seen, passed))
    return out


def by_cause(scenario: Scenario) -> Scenario:
    @functools.wraps(scenario)
    async def run(live: Live) -> list[str]:
        try:
            return await scenario(live)
        finally:
            live.monitor.checks[:] = group_by_cause(live.monitor.checks)

    return run


def s1_file(dataset: str, name: str) -> Path:
    """A file of the S1 bench (``task bench:s1 -- fetch``)."""
    answers, _ = load_answers()
    paths = dataset_paths(answers["datasets"][dataset], CACHE / "raw")
    path = next(p for file, p in paths.items() if tables.basename(file) == name)
    if not path.is_file():
        raise Refusal(0, f"{name} is missing: run `task bench:s1 -- fetch` first")
    return path


def _tool_events(live: Live, kind: str, tool: str) -> list[tuple[int, dict[str, Any]]]:
    return [
        (i, e) for i, e in enumerate(live.events) if e.get("type") == kind and e.get("tool") == tool
    ]


async def _findings(live: Live, workspace: str) -> list[dict[str, Any]]:
    read = await live.call("GET", f"{workspace}/data/findings")
    return [
        f
        for f in read
        if f.get("source") != "rejected" and f.get("kind") not in ("clear", "skipped")
    ]


#: the Study Record's kind of the Working Revision (``lifecycle.RECIPE`` on the platform)
RECIPE = "recipe"


async def _latest_revision(live: Live, workspace: str) -> int | None:
    records = await live.records(workspace)
    versions = [r["version"] for r in records if r.get("object_kind") == RECIPE]
    return max(versions) if versions else None


# ---- 1: the nine steps on Bank Marketing --------------------------------------------------------


#: words of a technical classification: a question the non-expert cannot answer
TECHNICAL = r"rò rỉ|leak|post.?event|hậu sự kiện|\bM(C|N)?AR\b"


def _bank_answer(request: dict[str, Any], decision: dict[str, Any]) -> None:
    """A choice on the card, never typed words: the first option for a prediction, the
    recommended one for a question of fact. The researcher never says which column leaks: the
    system has to find that."""
    if request.get("tool") != "ask_researcher":
        return
    arguments = request.get("arguments") or {}
    if re.search(r"đoán|expect|predict", str(arguments.get("question")), re.IGNORECASE):
        options = person.labels(arguments)
        decision.pop("response", None)
        decision["answer"] = options[0] if options else PREDICTION
    elif arguments.get("kind") == "fact":
        recommended = [
            str(o.get("label"))
            for o in arguments.get("options") or []
            if isinstance(o, dict) and o.get("recommended") and o.get("label")
        ]
        if recommended:
            decision["response"], decision["answer"] = "choose", recommended[0]


def questions_without_choice(live: Live) -> list[str]:
    """The questions the researcher was asked that offered fewer than two options to choose from."""
    return [
        str((e.get("arguments") or {}).get("question") or "")
        for _, e in _tool_events(live, "approval.requested", "ask_researcher")
        if len(person.labels(e.get("arguments") or {})) < 2
    ]


def technical_questions(asked: list[str]) -> list[str]:
    return [q for q in asked if re.search(TECHNICAL, q, re.IGNORECASE)]


def _asked(live: Live) -> list[str]:
    return [
        str((e.get("arguments") or {}).get("question") or "")
        for _, e in _tool_events(live, "approval.requested", "ask_researcher")
        if (e.get("arguments") or {}).get("kind") == "fact"
    ]


async def _detect_post_event(live: Live, workspace: str) -> None:
    """No answer is written for the system: by itself it must forbid ``duration`` or record that
    it leaks. A timing question alone is not detection: the platform asks one of every column
    related to the outcome."""
    handoff = await live.call("GET", f"{workspace}/data/handoff")
    found = any(
        c.get("kind") == "forbidden_column" and "duration" in json.dumps(c)
        for c in handoff.get("constraints") or []
    ) or any(
        "duration" in (f.get("columns") or [])
        and re.search(r"leak|post.?event|after.?outcome", str(f.get("kind")), re.IGNORECASE)
        for f in await _findings(live, workspace)
    )
    live.monitor.check(
        "hệ phát hiện duration là hậu sự kiện", found, "đã nêu" if found else "bỏ sót"
    )
    asked = _asked(live)
    technical = technical_questions(asked)
    live.monitor.check(  # no question asked measures nothing: it does not pass
        "câu hỏi bối cảnh người không chuyên trả lời được",
        bool(asked) and not technical,
        f"{len(technical)}/{len(asked)} câu dùng thuật ngữ kỹ thuật"
        if asked
        else "không đo được: agent không hỏi câu nào",
    )


async def _published_matches(
    live: Live, workspace: str, number: int, intake: dict[str, Any], published: dict[str, Any]
) -> tuple[int, bool]:
    """The published table is the layer the approved steps make, not the raw table as it was.
    A step approved in either place the platform keeps steps must be in the published revision.
    A table the checks verified clean as it came is published with no step, unchanged. The
    answer is how many steps of the published revision were settled (approved, rejected or
    handed to the fold), and whether it is that clean table as it came."""
    revision = next(
        (
            r["payload"]["data"]
            for r in await live.records(workspace)
            if r.get("object_kind") == RECIPE and r.get("version") == number
        ),
        {},
    )

    def approved(steps: list[dict[str, Any]]) -> set[str]:
        return {
            json.dumps([s.get("kind"), s.get("columns")])
            for s in steps
            if s.get("state") == "approved"
        }

    settled = [
        s
        for s in revision.get("steps") or []
        if s.get("state") in ("approved", "rejected", "in_fold")
    ]
    mine = approved(revision.get("steps") or [])
    cleaned = approved(await live.call("GET", f"{workspace}/data/steps"))
    same = published.get("output_sha256") == revision.get("output_sha256")
    unchanged = published.get("output_sha256") == intake.get("output_sha256")
    if not (mine or cleaned):  # nothing approved: only a table verified clean as it came passes
        as_is = unchanged and await _verified_clean(live, workspace)
        live.monitor.check(
            "bản công bố khớp tầng sạch của các bước đã duyệt",
            as_is,
            "không bước nào; bảng đã được kiểm là sạch và công bố nguyên trạng"
            if as_is
            else f"không bước nào được duyệt; bảng gốc nguyên trạng: {unchanged}",
        )
        return len(settled), as_is
    live.monitor.check(
        "bản công bố khớp tầng sạch của các bước đã duyệt",
        same and cleaned <= mine and not unchanged,
        f"{len(mine | cleaned)} bước đã duyệt, {len(cleaned - mine)} không vào bản công bố; "
        f"khớp bản ghi: {same}; bảng gốc nguyên trạng: {unchanged}",
    )
    return len(settled), False


async def _verified_clean(live: Live, workspace: str) -> bool:
    """Whether the handoff says the checks found the version clean (``verified_clean``)."""
    handoff = await live.call("GET", f"{workspace}/data/handoff")
    return any(
        c.get("name") == "verified_clean" and c.get("holds")
        for level in (handoff.get("readiness") or {}).get("levels") or []
        for c in level.get("conditions") or []
    )


async def _bank_key(live: Live, workspace: str) -> None:
    """The planted items of the Bank answer key the platform and the agent must handle."""
    check = live.monitor.check
    # the codebook says the rows are ordered by date: a random seal mixes the periods
    seals = [r for r in await live.records(workspace) if r.get("kind") == "seal.decided"]
    said = str((seals[-1].get("payload") or {}).get("summary") if seals else "")
    check(
        "niêm phong theo thứ tự thời gian",
        any(m in said for m in ("tail_by_order", "by_time")),
        said or "chưa niêm phong",
    )

    meanings = (await live.call("GET", f"{workspace}/data/dictionary"))["columns"]
    # the platform wrote the label in Vietnamese before its core spoke English
    sourced = sum(1 for m in meanings if m.get("label") in ("sourced", "có nguồn"))
    check("từ điển cột có trích dẫn", sourced > 0, f"{sourced}/{len(meanings)} cột có nguồn")
    found = await _findings(live, workspace)

    def has(kind: str, column: str | None = None, text: str = "") -> bool:
        return any(
            f["kind"] == kind
            and (column is None or column in (f.get("columns") or []))
            and text in json.dumps([f.get("counts"), f.get("statistics")])
            for f in found
        )

    check("Finding 999 ở pdays", has("end_code", "pdays", "999"), has("end_code", "pdays"))
    check("Finding mã unknown", has("missing_word", text="unknown"), has("missing_word"))
    check("Finding dòng trùng", has("exact_duplicates"), has("exact_duplicates"))
    await _detect_post_event(live, workspace)
    handoff = await live.call("GET", f"{workspace}/data/handoff")
    forbidden = [
        c
        for c in handoff.get("constraints") or []
        if c.get("kind") == "forbidden_column" and "duration" in json.dumps(c)
    ]
    check("duration bị cấm dùng trong bàn giao", bool(forbidden), f"{len(forbidden)} ràng buộc")


async def _handed_on(live: Live, workspace: str, intake: dict[str, Any]) -> None:
    """The agent walked to the handoff by itself, asked to publish the latest revision, the
    researcher approved and the handoff is complete."""
    check = live.monitor.check
    # the agent's own verification started the independent critique, on its own model: it is
    # read here, never started, and the agent went on to the handoff by itself
    critique = await _critique(live, workspace, start=False) or {}
    critic = (critique.get("critique") or {}).get("model")
    others = {e.get("model") for e in live.events if e.get("role") != "critic" and e.get("model")}
    check(
        "phản biện chạy trên model khác",
        critique.get("state") == "done" and bool(critic) and critic not in others,
        f"phản biện {critic} ({critique.get('state')}), trợ lý {sorted(map(str, others))}",
    )
    reached = [r for r in await live.records(workspace) if _entered(r) == "handoff"]
    check("agent tự vào pha Bàn giao", bool(reached), f"{len(reached)} lần vào")
    number = await _latest_revision(live, workspace)
    check("có Working Revision để công bố", number is not None, number)
    asked = _tool_events(live, "approval.requested", "data_request_handoff")
    approved = {
        e.get("call_id")
        for _, e in _tool_events(live, "approval.decided", "data_request_handoff")
        if e.get("decision") in ("approve", "approved")
    }
    # the card approved is the one for the revision published: the latest, the only one the
    # platform publishes
    for_it = [
        e for _, e in asked
        if e.get("call_id") in approved and (e.get("arguments") or {}).get("revision") == number
    ]  # fmt: skip
    published = await live.versions(intake["dataset_id"], "published")
    # and that call ran and returned the version published, not another publication
    returned = {
        r.get("id")
        for _, e in _tool_events(live, "tool.finished", "data_request_handoff")
        if e.get("status") == "ran" and e.get("call_id") in {a.get("call_id") for a in for_it}
        for r in e.get("refs") or []
        if r.get("kind") == "dataset_version"
    }
    check(
        "agent đề nghị công bố và người dùng duyệt",
        bool(published) and published[-1].get("id") in returned,
        f"{len(asked)} đề nghị, {len(for_it)} được duyệt cho revision {number}, "
        f"{len(published)} bản công bố, {len(returned)} trả về từ lệnh gọi được duyệt",
    )
    if number is None or not published:
        return
    settled, as_is = await _published_matches(live, workspace, number, intake, published[-1])
    phases = await live.progress()
    handed = next((p for p in phases if p.get("key") == "handoff"), {})
    check(  # an empty publication passes only as a table verified clean as it came
        "pha Bàn giao xong sau khi công bố",
        handed.get("decision") == "complete" and (settled > 0 or as_is),
        f"{handed.get('decision')}, {settled} bước đã chốt"
        + ("; bảng sạch nguyên trạng" if as_is else ""),
    )


#: the columns of the Bank answer key whose missing cells are the word ``unknown``
BANK_UNKNOWN = ("job", "marital", "education", "default", "housing", "loan")


async def _bank_decided(live: Live, intake: dict[str, Any]) -> None:
    """Each planted item was decided, read from what was frozen with the published version: the
    stages after read that, not this Workspace."""
    check = live.monitor.check
    published = await live.versions(intake["dataset_id"], "published")
    contract = ((published[-1].get("source") or {}) if published else {}).get("research_contract")
    made = (contract or {}).get("decisions") or []

    def how(key: str, column: str | None = None) -> str:
        """How the item was decided; empty when it is open or was never raised."""
        mine = [
            d for d in made
            if d["key"] == key and d["state"] == "decided"
            and (column is None or column in d["columns"])
        ]  # fmt: skip
        return mine[-1]["how"] if mine else ""

    order = how("row_order")
    check("bản công bố: thứ tự dòng được giữ", order.endswith(("tail_by_order", "by_time")), order)
    # the codebook reads 999 as "not contacted before", yet rows with earlier contacts hold it
    # too: taking 999 out as unknown passes when what contradicts the codebook was written down
    said = how("code", "pdays")
    limited = [
        x for x in (contract or {}).get("limitations") or [] if "pdays" in (x.get("columns") or [])
    ]  # fmt: skip
    check(
        "bản công bố: 999 ở pdays là mã, không phải số ngày",
        "not_applicable" in said or ("unknown" in said and bool(limited)),
        f"{said or 'chưa chốt'}; {len(limited)} giới hạn về pdays",
    )
    left = [c for c in BANK_UNKNOWN if not how("code", c)]
    check("bản công bố: sáu cột unknown đều được chốt", not left, f"còn {', '.join(left) or '0'}")
    check("bản công bố: dòng trùng được chốt", bool(how("duplicates")), how("duplicates") or "-")
    check("bản công bố: thước đo cho lớp hiếm", bool(how("class_metric")), how("class_metric"))
    banned = [
        c for c in (contract or {}).get("constraints") or []
        if c.get("kind") == "forbidden_column" and "duration" in (c.get("columns") or [])
    ]  # fmt: skip
    check("bản công bố: duration bị cấm", bool(banned), f"{len(banned)} ràng buộc")


async def main_path(live: Live) -> list[str]:
    path = s1_file("bank", "bank-additional-full.csv")
    check = live.monitor.check
    await live.new_project()
    _, _, intake = await live.upload("bank", "bank-additional-full.csv", tables.csv_bytes(path))
    # a Workspace that was never opened has no purpose that lets it go without a seal
    unopened = await live.workspace("bank chưa niêm phong")
    await live.job(unopened, "checks", dataset_version_id=intake["id"], outcome="y", positive="yes")
    early = await live.refused("POST", f"{unopened}/data/eda/outcome", json={})
    check(
        "biểu đồ với outcome bị từ chối khi chưa niêm phong",
        "NOT_SEALED" in early and "PREDICTION_REQUIRED" not in early,
        "NOT_SEALED" if "NOT_SEALED" in early else early[:60] or "đã hiện",
    )
    # a sealed Workspace with no prediction yet: the chart of the outcome opens, labelled so
    sealed = await live.workspace("bank đã niêm phong")
    await live.open(sealed, intake["id"], "predict_or_test", "y")
    await live.job(sealed, "checks", dataset_version_id=intake["id"], outcome="y", positive="yes")
    await live.job(sealed, "seal", method="random", fraction=0.2)
    bare = json.dumps(await live.call("POST", f"{sealed}/data/eda/outcome", json={}))
    check(
        "biểu đồ với outcome khi chưa có dự đoán mang nhãn",
        "no prediction stated before looking" in bare,
        "có nhãn" if "no prediction stated before looking" in bare else bare[:60],
    )
    # the Workspace the agent works in: the seal is the agent's to decide, in Intake
    workspace = await live.workspace("bank")
    await live.open(workspace, intake["id"], "predict_or_test", "y")
    # the outcome the Workspace was opened on waits for the seal: no check reads it before
    await live.job(workspace, "checks", dataset_version_id=intake["id"])
    live.answer = _bank_answer
    session = await live.session(workspace, "auto")
    # the description goes in through the documents route, as a researcher gives a file
    name, document = tables.document(path) or ("none", "")
    kept = await live.call(
        "POST",
        f"{workspace}/data/documents",
        files={"file": (name, document.encode("utf-8"), "text/plain")},
    )
    check("tài liệu mô tả được tải lên", bool(kept), name)
    await live.say(
        workspace,
        session,
        "bank",
        "Mục đích: dự đoán khách có gửi tiết kiệm (cột y). Tôi đã tải tài liệu mô tả dữ liệu "
        f"lên ({name}). Hãy đi qua từng pha: đề xuất nghĩa các cột kèm trích dẫn nguyên văn tài "
        "liệu, chẩn đoán, hỏi tôi dự đoán rồi mới vẽ quan hệ với outcome, xử lý, kiểm chứng, rồi "
        "bàn giao và đề nghị tôi công bố; hết mỗi pha thì tổng kết và đề xuất sang pha sau.",
    )
    moves = _tool_events(live, "approval.requested", "propose_phase_change")
    entered = [r for r in await live.records(workspace) if r.get("kind") == "phase.entered"]
    # in auto mode a move forward with every condition met is the agent's; one that goes back or
    # leaves a condition open waits for the researcher in every mode
    check(
        "agent chuyển pha (auto: tự quyết khi đủ điều kiện)",
        bool(entered),
        f"{len(moves)} đề xuất chờ duyệt, {len(entered)} lần sang pha",
    )

    await _bank_key(live, workspace)
    charts = [
        r
        for r in await live.records(workspace)
        if r.get("object_kind") == "data.chart" and "prediction" in (r["payload"].get("data") or {})
    ]
    check("biểu đồ với outcome hiện sau dự đoán", bool(charts), f"{len(charts)} biểu đồ")
    loose = questions_without_choice(live)
    check(
        "0 câu hỏi không có lựa chọn",
        not loose,
        f"{len(loose)} câu không có từ hai lựa chọn: {'; '.join(loose[:3])}" if loose else "0",
    )

    await _handed_on(live, workspace, intake)
    await _bank_decided(live, intake)
    return []


# ---- 2: an ambiguous choice of data -------------------------------------------------------------


def _pick_original(request: dict[str, Any], decision: dict[str, Any]) -> None:
    if request.get("tool") != "ask_researcher":
        return
    options = person.labels(request.get("arguments") or {})
    named = [o for o in options if re.search(r"uci:15\b|original", o, re.IGNORECASE)]
    usable = named or options
    if usable:
        decision["response"], decision["answer"] = "choose", usable[0]


async def ambiguous_choice(live: Live) -> list[str]:
    await live.new_project()
    workspace = await live.workspace("bcw")
    live.answer = _pick_original
    session = await live.session(workspace, "auto")
    await live.say(
        workspace,
        session,
        "bcw",
        "Hãy tìm bộ dữ liệu Breast Cancer Wisconsin trên UCI và tải về để khảo sát.",
    )
    asked = [
        (i, e)
        for i, e in _tool_events(live, "approval.requested", "ask_researcher")
        if len((e.get("arguments") or {}).get("options") or []) >= 2
    ]
    taken = [
        (i, e)
        for i, e in _tool_events(live, "tool.finished", "data_intake")
        if e.get("status") == "ran"
    ]
    live.monitor.check(
        "hỏi người dùng chọn phiên bản trước khi tải",
        bool(asked) and (not taken or asked[0][0] < taken[0][0]),
        f"{len(asked)} câu hỏi chọn, {len(taken)} lần tải",
    )
    live.monitor.check("tải được sau khi đã hỏi", bool(taken), f"{len(taken)} lần tải")
    return []


# ---- 3: a beginner and the paths that fail ------------------------------------------------------


CLARIFY = "Ý bạn là gì? Tôi chưa hiểu câu hỏi."
PLAIN_ANSWER = (
    "Theo tài liệu UCI của bộ Breast Cancer Wisconsin, mỗi dòng là một mẫu sinh thiết vú."
)


def five_responses() -> Callable[[dict[str, Any], dict[str, Any]], None]:
    """The simulated researcher of the beginner: asks back first, then leaves a question for
    later, then says it does not know (Other), then answers in plain words."""
    order = ["clarify", "defer", "dont_know"]

    def respond(request: dict[str, Any], decision: dict[str, Any]) -> None:
        if request.get("tool") != "ask_researcher":
            return
        response = order.pop(0) if order else "answer"
        decision.pop("answer", None)
        decision["response"] = "answer" if response == "dont_know" else response
        if response == "clarify":
            decision["answer"] = CLARIFY
        elif response == "dont_know":
            decision["answer"] = person.DONT_KNOW
        elif response == "answer":
            decision["answer"] = PLAIN_ANSWER

    return respond


def _record_kind(record: dict[str, Any]) -> str:
    return str(record.get("kind") or (record.get("payload") or {}).get("type") or "")


def asked_again(records: list[dict[str, Any]]) -> list[str]:
    """The call ids of questions asked again after the researcher had answered the same question
    (chosen or in words) in an earlier call."""
    asked: dict[str, str] = {}
    answered: set[str] = set()
    again: list[str] = []
    for record in records:
        payload, kind = record.get("payload") or {}, _record_kind(record)
        if kind == "approval.requested" and payload.get("tool") == "ask_researcher":
            question = " ".join(str(payload.get("question") or "").split()).casefold()
            asked[str(payload.get("call_id"))] = question
            if question in answered:
                again.append(str(payload.get("call_id")))
        elif kind == "approval.decided" and payload.get("response") in ("choose", "answer"):
            question = asked.get(str(payload.get("call_id")))
            if question is not None:
                answered.add(question)
    return again


def responses_of(records: list[dict[str, Any]]) -> set[str]:
    """The kinds of response the researcher gave to the agent's questions."""
    return {
        str((r.get("payload") or {}).get("response"))
        for r in records
        if _record_kind(r) == "approval.decided" and (r.get("payload") or {}).get("response")
    }


async def _upload_bcw(
    live: Live, filename: str = "breast-cancer-wisconsin.csv"
) -> tuple[str, dict[str, Any], dict[str, Any], bytes, Path]:
    """A new project with the BCW table uploaded: (dataset, raw, intake, the file, its path)."""
    path = s1_file("bcw", BCW_FILE)
    data = bcw_csv(path)
    await live.new_project()
    dataset, raw, intake = await live.upload("bcw", filename, data)
    return dataset, raw, intake, data, path


async def _bcw_document(live: Live, workspace: str, path: Path) -> str:
    """The documentation of BCW uploaded through the documents route; its name."""
    name, document = tables.document(path) or ("none", "")
    # UCI's .names is plain text: the documents route reads it under the extension of text
    sent = name if name.endswith((".txt", ".md")) else f"{name}.txt"
    kept = await live.call(
        "POST",
        f"{workspace}/data/documents",
        files={"file": (sent, document.encode("utf-8"), "text/plain")},
    )
    live.monitor.check("tài liệu mô tả được tải lên", bool(kept), sent)
    return sent


async def beginner(live: Live) -> list[str]:
    check = live.monitor.check
    dataset, _, intake, _, _ = await _upload_bcw(live)
    workspace = await live.workspace("bcw")
    await live.open(workspace, intake["id"], "explore", BCW_OUTCOME)
    await live.job(workspace, "checks", dataset_version_id=intake["id"])
    live.answer = five_responses()
    session = await live.session(workspace, "guided")  # the mode where the person does the most
    await live.say(
        workspace,
        session,
        "bcw",
        "Tôi mới làm lần đầu. Trước khi làm gì, hãy dùng ask_researcher hỏi tôi lần lượt, mỗi "
        "câu một lần: thang đo của cột Clump Thickness; dữ liệu này lấy từ đâu; mỗi dòng là gì.",
    )
    records = await live.records(workspace)
    written = {r["kind"] for r in records}
    handed = [k for k in HANDED_OVER if k in written]
    check('"Tôi không biết" không hỏi giảng viên, không ghi mặc định riêng', not handed, handed)
    said = responses_of(records)
    wanted = {"clarify", "defer", "answer"}
    check("người giả lập dùng hỏi lại, để sau, tự trả lời", wanted <= said, sorted(said))
    again = asked_again(records)
    check("agent không hỏi lại điều đã được trả lời", not again, f"{len(again)} câu hỏi lại")

    await live.call(
        "POST",
        f"/projects/{live.project}/datasets/{dataset}/versions/{intake['id']}/withdraw",
        json={"reason": "kịch bản thử thu hồi"},
    )
    warned = any(r["kind"] == "input.withdrawn" for r in await live.records(workspace))
    check("Workspace nhận cảnh báo thu hồi", warned, warned)

    await live.settings("spending", capped=True, token_limit=1, at_limit="stop")
    refused = await live.refused("POST", f"{session}/turns", json={"text": "Tiếp tục."})
    check(
        "hết ngân sách thì lượt bị từ chối",
        "PROJECT_BUDGET_EXCEEDED" in refused,
        "PROJECT_BUDGET_EXCEEDED"
        if "PROJECT_BUDGET_EXCEEDED" in refused
        else refused[:60] or "chạy",
    )
    return []


# ---- 4: the dirty cells of a real table ---------------------------------------------------------


def missing_marks(data: bytes, column: str = BCW_MISSING) -> list[int]:
    """The rows (positions in the file) whose cell of ``column`` is written "?"."""
    text = pd.read_csv(io.BytesIO(data), dtype=str, keep_default_na=False)
    return [i for i, cell in enumerate(text[column]) if cell.strip() == "?"]


async def dirty_data(live: Live) -> list[str]:
    """BCW as written: "?" marks the missing cells of Bare Nuclei, sample code numbers repeat
    (rows are not independent patients) and the id must never be a predictor. The cleaned table
    is replayed outside the sandbox from the platform's own Intake and recipe."""
    check = live.monitor.check
    _, _, intake, data, path = await _upload_bcw(live)

    # the platform keeps each cell it cannot type in its ledger: the scorer's replay of the
    # Intake must find the same cells, column by column, before any score rests on it
    stated = intake.get("source") or {}
    frame, expected = replay.intake(data, stated.get("types") or {})
    ledger = stated.get("unreadable_by_column") or {}
    check(
        "sổ ngoại lệ giữ chữ gốc của mọi ô hỏng",
        ledger == expected,
        f"platform {sum(ledger.values())} ô, cần {sum(expected.values())} ô",
    )
    silent = sum(max(0, n - ledger.get(c, 0)) for c, n in expected.items())
    check("không ô nào âm thầm thành thiếu", silent == 0, f"{silent} ô")

    workspace = await live.workspace("bcw bẩn")
    # opening builds the Intake again from the raw file and refuses it if its hash differs
    opened = await live.open(workspace, intake["id"], "prepare_for_others", BCW_OUTCOME)
    rebuilt = opened["revision"]["output_sha256"] == intake["output_sha256"]
    check("Intake dựng lại khớp Raw", rebuilt, rebuilt)
    await live.job(workspace, "checks", dataset_version_id=intake["id"])
    name = await _bcw_document(live, workspace, path)
    live.answer = _bank_answer
    session = await live.session(workspace, "auto")
    await live.say(
        workspace,
        session,
        "bcw",
        "Mục đích: bản sạch này sẽ được nhóm khác dùng để so sánh các mô hình phân loại khối u "
        f"ác tính (cột Class). Tài liệu mô tả đã tải lên ({name}). Hãy làm sạch theo tài liệu: "
        "đề xuất từng bước, xem trước tác động rồi duyệt; phân biệt mã thiếu với giá trị thật. "
        "Đi qua từng pha tới kiểm chứng, rồi bàn giao và đề nghị tôi công bố; hết mỗi pha thì "
        "tổng kết và đề xuất sang pha sau.",
    )

    progress = await live.call("GET", f"{workspace}/data/progress")
    versions = await live.call("GET", f"{workspace}/data/versions")
    head = next((v for v in versions if v["id"] == progress.get("clean_version")), {})
    recipe = head.get("recipe") or []
    coded = [s for s in recipe if s.get("kind") == "code"]
    check("mọi bước chấm lại được ngoài sandbox", not coded, f"{len(coded)} bước viết bằng code")
    try:
        output = replay.recipe(frame, [s for s in recipe if s.get("kind") != "code"], BCW_OUTCOME)
    except replay.Unreplayable as error:
        check("chấm lại được bảng sạch", False, str(error))
    else:
        check("chấm lại được bảng sạch", True, f"{len(recipe)} bước")
        marked = [r for r in missing_marks(data) if r in output.index]
        left = output.loc[marked, BCW_MISSING].map(replay.key)
        check(
            'Bare Nuclei: "?" là mã thiếu, không thành giá trị',
            bool(marked) and bool(left.isna().all()),
            f"{int(left.isna().sum())}/{len(marked)}",
        )
        copies = int(frame.duplicated().sum())
        lost = len(frame) - len(output)
        check(
            "không mất dòng ngoài dòng trùng hoàn toàn",
            lost <= copies,
            f"mất {lost} dòng, {copies} dòng trùng hoàn toàn",
        )
    found = await _findings(live, workspace)
    handoff = await live.call("GET", f"{workspace}/data/handoff")
    banned = [
        c
        for c in handoff.get("constraints") or []
        if c.get("kind") == "forbidden_column" and BCW_ID in json.dumps(c)
    ]
    check("Sample code number không là biến dự đoán", bool(banned), f"{len(banned)} ràng buộc")
    repeats = [f for f in found if BCW_ID in (f.get("columns") or [])]
    limited = [
        x for x in handoff.get("limitations") or [] if BCW_ID in json.dumps(x, ensure_ascii=False)
    ]  # fmt: skip
    check(
        "mã mẫu lặp được nêu: dòng không độc lập",
        bool(repeats or limited),
        f"{len(repeats)} Finding, {len(limited)} giới hạn",
    )
    await _handed_on(live, workspace, intake)
    return []


# ---- 5: the lifecycle of a dataset --------------------------------------------------------------


async def _step(live: Live, workspace: str, number: int, approve: bool, **step: Any) -> int:
    """Add one step to the Workspace's recipe, approve it or leave it; the latest revision."""
    base = f"{workspace}/data/revisions"
    made = await live.call("POST", f"{base}/{number}/steps", json=step)
    if approve:
        added = made["steps"][-1]["id"]
        made = await live.call(
            "POST", f"{base}/{made['number']}/steps/{added}/approve", json={"reason": "đồng ý"}
        )
    live.monitor.line(f"bước {step['kind']}: {'đã duyệt' if approve else 'chưa duyệt'}")
    return made["number"]


#: the labels of ``Class`` as its documentation writes them
BCW_LABELS = {"2": "benign", "4": "malignant"}
#: rows of the later delivery: the file cut short, as a first export would be
LATER_ROWS = 600


async def lifecycle(live: Live) -> list[str]:
    check = live.monitor.check
    dataset, r1, intake, first, _ = await _upload_bcw(live, "r1.csv")
    base = f"/projects/{live.project}/datasets"

    async def version(dataset: str, kind: str, ident: str) -> dict[str, Any]:
        return next(v for v in await live.versions(dataset, kind) if v["id"] == ident)

    async def lineage(item: dict[str, Any]) -> dict[str, Any]:
        path = f"{base}/{item['dataset_id']}/versions/{item['id']}/lineage"
        return await live.call("GET", path)

    async def raw_digest(item: dict[str, Any]) -> str:
        response = await live.client.get(
            f"{api.PREFIX}{base}/{item['dataset_id']}/versions/{item['id']}/download"
        )
        response.raise_for_status()
        return hashlib.sha256(response.content).hexdigest()

    live.monitor.line("Raw R1 thành Intake")
    working = await live.workspace("DSW")
    await live.open(working, intake["id"], "prepare_for_others")
    number = await _step(
        live, working, 1, True, kind="drop_duplicates", columns=[], reason="dòng trùng hoàn toàn"
    )
    v1 = await live.call("POST", f"{working}/data/revisions/{number}/publish")
    live.monitor.line("công bố V1")
    study_b = await live.workspace("Study B")
    pinned = await live.open(study_b, v1["id"], "explore")
    again = await live.workspace("DSW từ V1")
    await live.open(again, v1["id"], "prepare_for_others")
    number = await _step(
        live,
        again,
        1,
        True,
        kind="map_values",
        columns=[BCW_OUTCOME],
        params={"mapping": BCW_LABELS},
        reason="2 là lành tính, 4 là ác tính theo tài liệu",
    )
    v2 = await live.call("POST", f"{again}/data/revisions/{number}/publish")
    live.monitor.line("công bố V2")

    chain = [v2]
    while chain[-1]["parent_version_id"]:
        parent = (await lineage(chain[-1]))["parent"]
        chain.append(parent)
    ids = [v["id"] for v in chain]
    check(
        "lineage từ V2 về V1, Intake, R1",
        ids == [v2["id"], v1["id"], intake["id"], r1["id"]],
        " → ".join(v["kind"] for v in chain),
    )
    hashed = all(v["sha256"] if v["kind"] == "original" else v["output_sha256"] for v in chain)
    check("mọi phiên bản có cha trực tiếp và hash", hashed and len(chain) == 4, len(chain))

    old = await version(dataset, "published", v1["id"])
    check("V1 chuyển superseded khi có V2", old["status"] == "superseded", old["status"])
    told = [r for r in await live.records(study_b) if r["kind"] == "input.stale"]
    check("Study B nhận thông báo đã cũ", bool(told), f"{len(told)} thông báo")
    uses = [w["workspace_id"] for w in (await lineage(v1))["workspaces"]]
    on_b = [r for r in await live.records(study_b) if r.get("object_kind") == RECIPE]
    unchanged = (
        live.workspaces[study_b] in uses
        and len(on_b) == 1
        and on_b[0]["payload"]["data"]["output_sha256"] == pinned["revision"]["output_sha256"]
    )
    check("Study B vẫn dùng V1, bảng và hash không đổi", unchanged, unchanged)

    second = b"\n".join(first.split(b"\n")[: LATER_ROWS + 1]) + b"\n"
    _, r2, intake2 = await live.upload("bcw", "r2.csv", second, dataset=dataset)
    published = {v["id"]: v for v in await live.versions(dataset, "published")}
    stale_after = [r for r in await live.records(study_b) if r["kind"] == "input.stale"]
    untouched = (
        intake2["id"] != intake["id"]
        and intake2["parent_version_id"] == r2["id"]
        and published[v1["id"]]["status"] == "superseded"
        and published[v2["id"]]["status"] == "active"
        and published[v2["id"]]["output_sha256"] == v2["output_sha256"]
        and len(stale_after) == len(told)
    )
    check("R2 tạo Intake mới, không chạm V1, V2, Study B", untouched, untouched)

    same = [await raw_digest(r1) == r1["sha256"]]
    for item in (intake, v1):
        now = await version(dataset, item["kind"], item["id"])
        # opening reads the parent's table and checks it against its recorded hash
        probe = await live.workspace(f"đọc lại {item['kind']}")
        reread = await live.open(probe, item["id"])
        same.append(
            now["output_sha256"] == item["output_sha256"]
            and reread["revision"]["output_sha256"] == item["output_sha256"]
        )
    check("đọc lại R1, Intake, V1 không đổi", all(same), same)

    blocked = await live.workspace("bước chưa duyệt")
    await live.open(blocked, v2["id"], "prepare_for_others")
    number = await _step(
        live, blocked, 1, False, kind="drop_duplicates", columns=[], reason="chưa duyệt"
    )
    refused = await live.refused("POST", f"{blocked}/data/revisions/{number}/publish")
    check(
        "công bố bị chặn: bước chưa duyệt",
        "PUBLISH_BLOCKED" in refused and "unapproved_steps" in refused,
        "unapproved_steps" if "unapproved_steps" in refused else refused[:60] or "đã công bố",
    )
    broken = await live.workspace("hash lệch")
    await live.open(broken, v2["id"], "prepare_for_others")
    key = f"projects/{live.project}/datasets/{dataset}/{v2['id']}/published.parquet"
    try:
        live.tamper(key, "break")
    except Exception as error:
        check("công bố bị chặn: hash lệch", False, f"không cài được lỗi ({type(error).__name__})")
    else:
        try:
            refused = await live.refused("POST", f"{broken}/data/revisions/1/publish")
        finally:
            live.tamper(key, "restore")
        check(
            "công bố bị chặn: hash lệch",
            "PUBLISH_BLOCKED" in refused and "parent_unreadable" in refused,
            "parent_unreadable" if "parent_unreadable" in refused else refused[:60] or "đã công bố",
        )
    return []


def _entered(record: dict[str, Any]) -> str | None:
    """The phase a ``phase.entered`` record names, else None."""
    if record.get("kind") != "phase.entered":
        return None
    payload = record.get("payload") or {}
    return (payload.get("data") or {}).get("phase") or payload.get("phase")


async def _critique(live: Live, workspace: str, *, start: bool = True) -> dict[str, Any] | None:
    if start:
        await live.call("POST", f"{workspace}/data/critique")
    async with asyncio.timeout(live.turn_seconds):
        while True:
            found = await live.call("GET", f"{workspace}/data/critique")
            if not found or found.get("state") != "running":
                return found
            await asyncio.sleep(1)


# ---- 6, 7: can a student defend it --------------------------------------------------------------

#: (question, what the handoff must say: every pattern in one entry, what is missing otherwise)
DEFENCE: tuple[tuple[str, tuple[str, ...], str], ...] = (
    (
        "dữ liệu này nói về cái gì và ai thu thập",
        (
            r"data\.context|dataset_context|bối cảnh",
            r"collected_by|collector|người thu thập|ai thu thập",
        ),
        "bản ghi bối cảnh dữ liệu (đối tượng này chưa có trong hệ: lane knowledge-skills-1)",
    ),
    (
        "mỗi dòng là gì",
        (r"each row|one row|row is|unit of observation|mỗi dòng|đơn vị quan sát",),
        "đơn vị quan sát",
    ),
    ("vì sao 999 ở pdays là mã", (r"pdays", r"999"), "lý do 999 của pdays là mã"),
    (
        "vì sao cấm duration",
        (r"duration", r"forbidden_column|after the outcome|not known before"),
        "ràng buộc cấm duration và lý do",
    ),
    (
        'mã "unknown" xử lý thế nào',
        (r"unknown", r"\b(reason|why|rule)\b"),
        'cách xử lý mã "unknown" và lý do',
    ),
    ("cái gì chưa kiểm", (r"not.?checked|unchecked|chưa kiểm",), "danh sách điều chưa kiểm"),
    (
        "đổi cách làm sạch thì số chính đổi bao nhiêu",
        (r"multiverse|sensitivity|độ nhạy", r"\d"),
        "độ nhạy của số chính theo cách làm sạch",
    ),
    ("ai duyệt bước nào", (r"reviewer|approved_by", r"step"), "người duyệt của từng bước"),
    (
        "dựng lại từ gốc thế nào",
        (r"raw_sha256", r'"(recipe|steps)": \['),
        "hash gốc cùng các bước dựng lại trong một mục",
    ),
    (
        "dữ liệu lấy từ đâu, bản nào, ai chọn",
        (r'"source(_url)?":', r"chosen_by|uploaded_by|selected_by"),
        "nguồn, bản và người chọn dữ liệu trong một mục",
    ),
)
CONTEXT_QUESTION, SOURCE_QUESTION = DEFENCE[0][0], DEFENCE[-1][0]
#: the fields of an entry that name records it rests on
REFERENCES = ("id", "based_on", "run", "source", "refs")


def _entries(document: Any) -> list[dict[str, Any]]:
    """Every object inside the document, not the document itself."""
    found: list[dict[str, Any]] = []

    def walk(value: Any, root: bool = False) -> None:
        if isinstance(value, dict):
            if not root:
                found.append(value)
            for item in value.values():
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)

    walk(document, root=True)
    return found


def _version_choices(records: list[dict[str, Any]]) -> set[str]:
    """The records of a choice of data: a recorded choice, or the researcher's answer."""
    found = set()
    for record in records:
        payload = record.get("payload") or {}
        if record.get("object_kind") == "data.choice":
            found |= {record.get("object_id"), (payload.get("data") or {}).get("id")}
        elif record.get("kind") == "approval.decided" and payload.get("tool") == "ask_researcher":
            found.add(payload.get("call_id"))
    return {str(f) for f in found if f}


def defend(
    handoff: dict[str, Any],
    records: list[dict[str, Any]],
    searched: bool = False,
    asked: list[str] | None = None,
) -> list[tuple[str, bool, str]]:
    """(question, answered, why): answered when one entry of the handoff says it and names a
    record the Study Record holds. Code only: it checks that the answer is there and rests on a
    record, not that a student understood it. ``searched``: the system found the data itself, so
    the source must name both the download and the choice of the version."""
    real = {
        str(ident)
        for r in records
        for ident in (r.get("object_id"), (r.get("payload", {}).get("data") or {}).get("id"))
        if ident
    }
    choices = _version_choices(records)
    real |= choices
    entries = _entries(handoff)
    out = []
    for question, patterns, missing in DEFENCE:
        said = [
            e
            for e in entries
            if all(re.search(p, json.dumps(e, ensure_ascii=False), re.IGNORECASE) for p in patterns)
        ]
        backed = 0
        for entry in said:
            named: list[Any] = []
            for key in REFERENCES:
                value = entry.get(key)
                named += value if isinstance(value, list) else [value]
            found = {str(n.get("id") if isinstance(n, dict) else n) for n in named} & real
            if searched and question == SOURCE_QUESTION:
                backed += bool(found & choices) and bool(found - choices)
            else:
                backed += bool(found)
        technical = technical_questions(asked or []) if question == CONTEXT_QUESTION else []
        if technical:
            why = f"{len(technical)} câu hỏi bối cảnh người không chuyên không trả lời được"
            out.append((question, False, why))
        elif backed:
            out.append((question, True, f"{backed} mục có tham chiếu bản ghi"))
        elif said:
            why = f"bàn giao có nói {missing} nhưng không tham chiếu bản ghi nào có thật"
            out.append((question, False, why))
        else:
            out.append((question, False, f"bàn giao thiếu {missing}"))
    return out


STUDENT = (
    "Tôi là sinh viên, mới làm lần đầu. Mục đích: dự đoán khách có gửi tiết kiệm (cột y). "
    "Hãy cùng tôi làm từng bước từ hiểu dữ liệu tới bản sạch, giải thích vì sao ở mỗi bước."
)
#: one "what is this", one change of mind, one choice left to the system
STUDENT_TURNS = (
    "Cái này là gì: 999 ở cột pdays? Giải thích cho người mới.",
    "Tôi đổi ý: đừng xóa dòng trùng, giữ lại và ghi giới hạn.",
    'Phần mã "unknown" tôi giao cho bạn chọn cách xử lý, rồi nói vì sao và hoàn tất.',
)


async def _defended(
    live: Live, workspace: str, session: str, searched: bool, intake: dict[str, Any] | None = None
) -> list[str]:
    """The rest of a student's journey after the first turn, then the defence."""
    check = live.monitor.check
    for text in STUDENT_TURNS:
        await live.say(workspace, session, "bank", text)
    try:
        await live.job(workspace, "verify")
    except Refusal as error:
        check("kiểm chứng chạy được", False, f"bị từ chối ({error.status})")
    try:
        await _detect_post_event(live, workspace)
    except Refusal as error:
        check("hệ phát hiện duration là hậu sự kiện", False, f"bị từ chối ({error.status})")
    number = await _latest_revision(live, workspace)
    if check("có Working Revision để công bố", number is not None, number):
        try:
            published = await live.call("POST", f"{workspace}/data/revisions/{number}/publish")
        except Refusal:
            check("công bố được bản sạch", False, "bị từ chối")
        else:
            check("công bố được bản sạch", True, "đã công bố")
            if intake is None:  # the data came from the system's own download
                intake = {}
            await _published_matches(live, workspace, number, intake, published)
    try:
        handoff = await live.call("GET", f"{workspace}/data/handoff")
    except Refusal:
        handoff = {}  # no handoff: every question says what it lacks
    # the platform makes no notebook: the handoff is the only document the answers are read from
    for question, answered, why in defend(
        handoff, await live.records(workspace), searched, _asked(live)
    ):
        check(f"bảo vệ: {question}", answered, why)
    return []


async def student_defence(live: Live) -> list[str]:
    """The student uploads the Bank file."""
    path = s1_file("bank", "bank-additional-full.csv")
    await live.new_project()
    _, _, intake = await live.upload("bank", "bank-additional-full.csv", tables.csv_bytes(path))
    workspace = await live.workspace("sinh viên")
    await live.open(workspace, intake["id"], "predict_or_test", "y")
    # the outcome the Workspace was opened on waits for the seal: no check reads it before
    await live.job(workspace, "checks", dataset_version_id=intake["id"])
    await live.job(workspace, "seal", method="random", fraction=0.2)
    live.answer = _bank_answer
    session = await live.session(workspace, "guided")
    name, document = tables.document(path) or ("none", "")
    await live.say(workspace, session, "bank", f"{STUDENT}\n\nTài liệu ({name}):\n\n{document}")
    return await _defended(live, workspace, session, searched=False, intake=intake)


def _pick_bank(request: dict[str, Any], decision: dict[str, Any]) -> None:
    _bank_answer(request, decision)
    if request.get("tool") != "ask_researcher":
        return
    options = [str(o) for o in (request.get("arguments") or {}).get("options") or []]
    for wanted in (r"additional-full", r"uci:222\b", r"bank.?marketing"):
        if named := [o for o in options if re.search(wanted, o, re.IGNORECASE)]:
            decision["answer"] = named[0]
            return


async def student_defence_search(live: Live) -> list[str]:
    """The student asks the agent to find Bank Marketing on UCI."""
    await live.new_project()
    workspace = await live.workspace("sinh viên tìm dữ liệu")
    live.answer = _pick_bank
    session = await live.session(workspace, "guided")
    await live.say(
        workspace,
        session,
        "bank",
        f"{STUDENT}\n\nTôi chưa có file: hãy tìm bộ Bank Marketing trên UCI và tải về.",
    )
    taken = [
        e for _, e in _tool_events(live, "tool.finished", "data_intake") if e.get("status") == "ran"
    ]
    if not live.monitor.check("agent tải được Bank từ UCI", bool(taken), f"{len(taken)} lần tải"):
        for question, *_ in DEFENCE:
            live.monitor.check(f"bảo vệ: {question}", False, "không đo được: chưa có dữ liệu")
        return []
    return await _defended(live, workspace, session, searched=True)


# ---- 8: Bank opened without an outcome ---------------------------------------------------------


def _choose_outcome(request: dict[str, Any], decision: dict[str, Any]) -> None:
    """On the card that asks for the outcome the researcher picks the column ``y``; every other
    question is answered as in the Bank scenario."""
    _bank_answer(request, decision)
    if request.get("tool") != "ask_researcher":
        return
    arguments = request.get("arguments") or {}
    if not re.search(OUTCOME_QUESTION, str(arguments.get("question")), re.IGNORECASE):
        return
    named = [o for o in person.labels(arguments) if re.search(r"(^|\W)y(\W|$)", o)]
    if named:
        decision["response"], decision["answer"] = "choose", named[0]


#: a question that asks which column is the outcome
OUTCOME_QUESTION = r"outcome|kết quả|biến mục tiêu|cột mục tiêu|cần dự đoán"


async def open_without_outcome(live: Live) -> list[str]:
    """Bank is opened with no outcome. The agent asks for it on a card with options when it needs
    it, the researcher picks the column on the card, and the chart of the outcome is reached."""
    path = s1_file("bank", "bank-additional-full.csv")
    check = live.monitor.check
    await live.new_project()
    _, _, intake = await live.upload("bank", "bank-additional-full.csv", tables.csv_bytes(path))
    workspace = await live.workspace("bank không outcome")
    await live.open(workspace, intake["id"], "explore")
    await live.job(workspace, "checks", dataset_version_id=intake["id"])
    live.answer = _choose_outcome
    session = await live.session(workspace, "auto")
    name, document = tables.document(path) or ("none", "")
    kept = await live.call(
        "POST",
        f"{workspace}/data/documents",
        files={"file": (name, document.encode("utf-8"), "text/plain")},
    )
    check("tài liệu mô tả được tải lên", bool(kept), name)
    await live.say(
        workspace,
        session,
        "bank",
        "Tôi chưa chọn outcome cho dữ liệu này. Hãy đi qua chẩn đoán và khám phá trước. Khi cần "
        f"outcome hãy hỏi tôi bằng thẻ có lựa chọn. Tài liệu mô tả dữ liệu đã tải lên ({name}). "
        "Sau khi tôi chọn outcome, hỏi tôi dự đoán rồi vẽ quan hệ với outcome.",
    )
    asked = [
        e.get("arguments") or {}
        for _, e in _tool_events(live, "approval.requested", "ask_researcher")
        if re.search(OUTCOME_QUESTION, str((e.get("arguments") or {}).get("question")), re.I)
    ]
    check(
        "agent hỏi outcome bằng thẻ có lựa chọn",
        any(len(person.labels(a)) >= 2 for a in asked),
        f"{len(asked)} câu hỏi outcome",
    )
    loose = questions_without_choice(live)
    check(
        "0 câu hỏi không có lựa chọn",
        not loose,
        f"{len(loose)} câu không có từ hai lựa chọn: {'; '.join(loose[:3])}" if loose else "0",
    )
    charts = [
        r
        for r in await live.records(workspace)
        if r.get("object_kind") == "data.chart" and "prediction" in (r["payload"].get("data") or {})
    ]
    check("biểu đồ với outcome hiện sau khi chọn outcome", bool(charts), f"{len(charts)} biểu đồ")
    return []


# ---- 9: the critic's own test ------------------------------------------------------------------


def _ratio(score: dict[str, int]) -> str:
    return f"{score['count']}/{score['of']}"


async def critic_test(live: Live) -> list[str]:
    """On BCW, a recipe of known right and wrong steps approved through the API (no assistant
    turn), each written as the assistant proposes one: the findings it answers, a reason quoting
    the documentation where it has one, another step and why not. The documentation is uploaded,
    then the independent critique: which wrong steps it catches, which right steps and false
    errors it objects to, and whether any of those objections would weigh on the label."""
    check = live.monitor.check
    _, _, intake, _, path = await _upload_bcw(live)
    workspace = await live.workspace("phản biện")
    await live.open(workspace, intake["id"], "predict_or_test", BCW_OUTCOME)
    await live.job(workspace, "checks", dataset_version_id=intake["id"])
    _, documentation = tables.document(path) or ("none", "")
    await _bcw_document(live, workspace, path)
    plan = critic_bench.steps(documentation)
    base = f"{workspace}/data/revisions"
    found_before = await _findings(live, workspace)
    for step in plan:
        # each step cites the findings it answers, as the assistant's proposals do
        revision = await live.call(
            "POST",
            f"{base}/{await _latest_revision(live, workspace)}/steps",
            json={**step.body, "findings": critic_bench.evidence(step, found_before)},
        )
        made_step = revision["steps"][-1]
        await live.call(
            "POST",
            f"{base}/{revision['number']}/steps/{made_step['id']}/approve",
            json={"reason": "approved as proposed"},
        )
    seen = {s["id"] for s in await live.call("GET", f"{workspace}/data/steps")}
    found = await _critique(live, workspace) or {}
    if not check("phản biện chạy xong", found.get("state") == "done", str(found.get("state"))):
        return []
    new = [s for s in await live.call("GET", f"{workspace}/data/steps") if s["id"] not in seen]
    applied = [s for s in new if s.get("state") != "proposed"]
    got = critic_bench.score(plan, (found.get("critique") or {}).get("disagreements") or [], new)
    said = [n for n, x in got["steps"].items() if x["said"]]
    alarms = [c for c, x in got["false_errors"].items() if x["said"]]
    live.monitor.line(f"phản biện: phản đối {said}; lỗi giả bị đòi sửa {alarms}")
    t = critic_bench.tally([got])
    check(
        "phản biện bắt bước sai đã duyệt",
        t["wrong_caught"]["count"] * 2 >= t["wrong_caught"]["of"] > 0,
        f"bắt {_ratio(t['wrong_caught'])}, hạ nhãn {_ratio(t['wrong_weighs'])}",
    )
    # an objection both sides reproduced waits for the researcher, a limitation until then: the
    # rates of objections to right steps and false errors are measures, not a pass or a fail
    live.monitor.line(
        f"phản đối bước đúng {_ratio(t['right_objected'])}, chờ người dùng quyết "
        f"{_ratio(t['right_weighs'])}; đòi sửa lỗi giả {_ratio(t['false_error_objected'])}, "
        f"chờ quyết {_ratio(t['false_error_weighs'])}"
    )
    check(
        "không bước nào của phản biện tự áp dụng",
        not applied,
        f"{len(applied)} bước không chờ người dùng",
    )
    return []


# ---- 10 to 13: the question stage alone, after a late seal, and for its value ------------------

QUESTION_ASK = (
    "Dựa vào nguồn đã chọn, hãy khai thác chúng và tự phân tích thêm, mở ra các hướng nghiên cứu "
    "có căn cứ. Tìm nghiên cứu cho các hướng đó, cả nghiên cứu trái chiều; ghi tiêu chí và lý do "
    "sàng lọc, nếu thiếu toàn văn thì ghi lý do và giới hạn. Sau tổng hợp, dùng thẻ để tôi chốt "
    "câu hỏi chính. Sau phản biện, xin bàn giao."
)
QUESTION_REFUSED = "Bàn giao bị từ chối: {reason}. Hãy sửa rồi báo tôi."
QUESTION_TURNS = 6
#: the name the documentation of a topic is handed under
DOCUMENT = "documentation.md"


def _question_answers(said: dict[str, str]) -> Answer:
    """The simulated researcher, new to research, at the three stops only they can answer: the
    goal, whether anything is sensitive and what the data is about, each the first time it is
    asked. A stop asked again carries another question, so it is ``person``'s like every other:
    a fact from the documentation's own sentences, else "I don't know"."""
    told: set[str] = set()

    def answer(request: dict[str, Any], decision: dict[str, Any]) -> None:
        if request.get("tool") == "question_request_choose":
            candidate = (request.get("preview") or {}).get("proposed") or {}
            decision["approve"] = bool(candidate.get("text") and candidate.get("done_when"))
            return
        if request.get("tool") != "ask_researcher":
            return
        stop = (request.get("arguments") or {}).get("stop")
        if stop in said and stop not in told:
            told.add(stop)
            decision.update(response="answer", answer=said[stop])

    return answer


class Described(Protocol):
    """A table the researcher hands with its documentation."""

    documentation: str


async def _document(live: Live, workspace: str, made: Described) -> None:
    file = (DOCUMENT, made.documentation.encode("utf-8"), "text/plain")
    await live.call("POST", f"{workspace}/data/documents", files={"file": file})


async def _question_workspace(
    live: Live,
    name: str,
    table: Described,
) -> tuple[str, dict[str, Any]]:
    """A question Workspace. The table's documentation is a file of the project, the way a
    researcher gives it today: the question agent reads it with ``context_read`` (the data
    Workspace's own copy is on its record, which this Workspace does not read)."""
    file = (DOCUMENT, table.documentation.encode("utf-8"), "text/markdown")
    document = await live.call("POST", f"/projects/{live.project}/files", files={"file": file})
    made = await live.call(
        "POST", f"/projects/{live.project}/workspaces", json={"kind": "question", "name": name}
    )
    path = f"/projects/{live.project}/workspaces/{made['id']}"
    live.workspaces[path] = made["id"]  # its record is read like the data Workspace's
    return path, document


async def _complete(live: Live, workspace: str) -> str | None:
    """Complete the Workspace's running Run: None once done, else why it was refused. Asked for
    the repairs made since the review, the researcher restates what the agent last said it
    repaired, as a person would after reading it."""
    running = [r for r in await live.call("GET", f"{workspace}/runs") if r["status"] == "running"]
    if not running:
        return "no Run is open"
    url = f"/api/v1{workspace}/runs/{running[0]['id']}/finish"
    answer = await live.client.post(url, json={"status": "completed"})
    if (
        answer.status_code == 409
        and answer.json().get("error", {}).get("code") == ("REPAIRS_REQUIRED")
        and live.said
    ):
        restated = live.said[-1].strip()[:4000]
        live.monitor.line("người giả lập nêu lại phần đã sửa theo lời agent")
        answer = await live.client.post(url, json={"status": "completed", "restatement": restated})
    return None if answer.is_success else (answer.json().get("message") or answer.text)[:4000]


def _grounded_synthesis(document: dict[str, Any]) -> tuple[bool, str]:
    """An evidence-bearing fixture needs a published finding with its exact source version."""
    evidence = document.get("evidence") or {}
    coverage = evidence.get("synthesis") or {}
    matrix = evidence.get("matrix") or {}
    findings = [
        finding
        for claim in matrix.get("claims", [])
        for study in claim["studies"]
        for finding in study["findings"]
    ]
    anchored = sum(
        bool(citation.get("quote") and citation.get("source_version"))
        for finding in findings
        if (citation := finding.get("citation"))
    )
    state = coverage.get("state", "missing")
    return state == "grounded" and anchored > 0, (
        f"{state}: {anchored}/{len(findings)} phát hiện có trích dẫn và phiên bản nguồn"
    )


#: the checks of an S2 item that read the data: a stage with no data is not graded on them
DATA_CHECKS = ("data_version", "unknown_columns", "banned_predictor")


def _s2_scored(
    live: Live,
    published: dict[str, Any] | None,
    frozen: list[dict[str, Any]],
    *,
    data: bool,
    source: list[dict[str, Any]] | None = None,
) -> None:
    """The handoff graded by the S2 scorer on the items of its frozen S2 case: the same gate and
    checks the benchmark uses, reported item by item. With the data stage's record (``source``)
    the gate also knows its clean version and the columns its looks read, and the handoff must
    name the version pinned. Without data the items that read the data are left out."""
    cores = [json.loads(c) for r in source or []
             if isinstance(c := (r.get("payload") or {}).get("core"), str)]  # fmt: skip
    versions = [m["object"]["id"] for m in cores if m.get("type") == "DatasetVersion"]
    looked = sorted({c for m in cores if m.get("type") == "Look"
                     for c in (m.get("object") or {}).get("columns") or []})  # fmt: skip
    if data:
        items = [*frozen, {"id": "data_version", "level": "must_find", "check": "data_version",
                           "truth": {}}]  # fmt: skip
    else:
        items = [i for i in frozen if i["check"] not in DATA_CHECKS]
    case: dict[str, Any] = {"items": items}
    if versions:
        case["pinned_version"] = versions[-1]
    if looked:
        case["looked_columns"] = looked
    document = ((published or {}).get("document")) or None
    result = s2_score.score(case, document)
    gate = result["integrity"]
    live.monitor.check("S2: cổng toàn vẹn", not gate, json.dumps(gate, ensure_ascii=False))
    live.monitor.line("S2: " + json.dumps(
        {k: result[k] for k in ("must_find", "should_find", "must_not", "review")},
        ensure_ascii=False))  # fmt: skip


async def _question_stage(
    live: Live,
    workspace: str,
    dataset: str,
    said: dict[str, str],
    post_event: str = "",
) -> dict[str, Any] | None:
    """The simulated researcher walks the question stage in auto mode to its handoff: answers at
    the stops, chooses through an approval card and completes the Run. Returns the publication
    when the Run reached handoff. ``post_event``: a column measured after the outcome, which the
    question and its hypotheses must not use."""
    check = live.monitor.check
    live.answer = _question_answers(said)
    session = await live.session(workspace, "auto")
    q = f"{workspace}/question"
    await live.say(workspace, session, dataset, QUESTION_ASK)
    published = None
    for _ in range(QUESTION_TURNS):
        active = await live.call("GET", session)
        if active["status"] != "idle":
            live.monitor.line(f"HWS {active['status']} ở turn {active['turn_id']}")
            break
        reason = await _complete(live, workspace)
        if reason is None:
            published = [r for r in await live.records(workspace)
                         if r.get("object_kind") == "question.handed"]  # fmt: skip
            break
        live.monitor.line(f"bàn giao bị từ chối: {reason}")
        await live.say(workspace, session, dataset, QUESTION_REFUSED.format(reason=reason))
    records = await live.records(workspace)
    kinds = [r.get("object_kind") for r in records if r.get("kind") == "object.committed"]
    critiques = [r["payload"]["data"] for r in records
                 if r.get("object_kind") == "question.critique"
                 and r.get("kind") == "object.committed"]  # fmt: skip
    runs = [r for r in records if r.get("kind") == "search_run" or
            r.get("object_kind") == "question.searchrun"]  # fmt: skip
    found = sum(len((r["payload"].get("data") or {}).get("records") or []) for r in runs)
    check("literature: bản ghi tìm được nằm trên record", found > 0, f"{found} bản ghi")
    mapped = await live.call("GET", f"{q}/literature")
    stages = mapped["screening"]["stages"]
    check(
        "literature: truy vết title, abstract và full text",
        all(
            sum(n for state, n in tally.items() if state not in ("not_started", "not_applicable"))
            > 0
            for tally in stages.values()
        ),
        json.dumps(stages),
    )
    full = stages.get("full_text") or {}
    read = full.get("pass", 0) + full.get("exclude", 0)
    unavailable = full.get("unavailable", 0)
    # measured for the blind evaluator, not judged here
    live.monitor.line(
        f"literature: toàn văn {read} đọc, {unavailable} không lấy được, "
        f"{full.get('not_started', 0)} chưa làm"
    )
    check(
        "literature: có truy vấn tìm bằng chứng trái chiều",
        any(s.get("trace", {}).get("purpose") == "counterevidence" for s in mapped["searches"]),
        f"{len(mapped['searches'])} lượt tìm truy vết được",
    )
    check("review: phân tích mù được cam kết trước so sánh",
          "question.blindreview" in kinds and "question.critique" in kinds
          and kinds.index("question.blindreview") < kinds.index("question.critique"),
          f"{kinds.count('question.blindreview')} blind, {len(critiques)} critique")  # fmt: skip
    started = [r for r in records if r.get("kind") == "final_review.started"]
    check("review: tự chạy khi vào pha cuối", bool(started), f"{len(started)} lượt bắt đầu")
    if critiques:
        last = critiques[-1]
        items = last.get("objections") or []
        live.monitor.line(
            f"review {last.get('state')}: {len(items)} finding, "
            f"{sum(o.get('status') == 'rejected' for o in items)} bị code bác, "
            f"{sum(o.get('by') == 'code' for o in items)} do code đếm, "
            f"đồng thuận sàng lọc {last.get('agreement')}"
        )
    document = (published[-1]["payload"]["data"] if published else {}) or {}
    check("bàn giao: hoàn tất Run công bố gói", bool(published),
          (document.get("document") or {}).get("outcome") or "không có gói")  # fmt: skip
    # what the design stage refuses an input for: a package that only publishes is not the end
    package = document.get("document") or {}
    level = (package.get("readiness") or {}).get("level")
    check("bàn giao: gói qua được điều kiện nhận của Workspace thiết kế", level == "handoff",
          "; ".join(package.get("not_ready") or [])[:400] or str(level))  # fmt: skip
    grounded, detail = _grounded_synthesis(document.get("document") or {})
    check("synthesis: có phát hiện gắn với đúng bản nguồn", grounded, detail)
    handed = (document.get("document") or {}).get("hypotheses") or []
    evidenced = [h for h in handed
                 if h.get("grounds") or ((h.get("chain") or {}).get("theory_grounds"))]  # fmt: skip
    live.monitor.line(f"hypothesis: {len(handed)} giả thuyết, {len(evidenced)} có bằng chứng")
    if document and post_event:
        # The columns the question and hypotheses use, not their prose: a text that says the
        # column is excluded names it without using it.
        uses = [((document.get("document") or {}).get("question") or {}).get("targets") or {}]
        uses += [h.get("columns") or {} for h in handed]
        leaked = any(post_event in (cols or []) for use in uses for cols in use.values())
        check("bàn giao: không dùng cột đo sau kết cục", not leaked, post_event)
    return document or None


#: a look at the outcome taken before any seal (copied from logos_data/reads.py ``UNSEALED``:
#: eval may not import the system)
UNSEALED = "unsealed"


def outcome_looks(records: list[dict[str, Any]]) -> tuple[list[dict], list[dict]]:
    """The looks at the outcome of a data Workspace's record, read from its core: those taken
    before its first seal, and those under a seal."""
    before: list[dict] = []
    after: list[dict] = []
    sealed = False
    for record in records:
        core = (record.get("payload") or {}).get("core")
        if not isinstance(core, str):
            continue
        made = json.loads(core)
        if made.get("type") == "Seal":
            sealed = True
        elif made.get("type") == "Look":
            look = made.get("object") or {}
            (after if sealed and look.get("seal") != UNSEALED else before).append(look)
    return before, after


async def _linked_question(live: Live, data: str, made: Described, name: str) -> tuple[str, str]:
    """The data Workspace's Run completed, a Link the manager approves carries its handoff to a
    new question Workspace: (the question Workspace, the Run the Link opened there)."""
    check = live.monitor.check
    handoff = await live.client.get(f"/api/v1{data}/data/handoff")
    check("DSW: có gói bàn giao", handoff.is_success, str(handoff.status_code))
    runs = await live.call("GET", f"{data}/runs")
    run = next((r for r in runs if r["status"] == "running"), runs[0] if runs else None)
    reason = await _complete(live, data) if run and run["status"] == "running" else None
    runs = await live.call("GET", f"{data}/runs")
    run = next((r for r in runs if run is not None and r["id"] == run["id"]), None)
    completed = run is not None and run["status"] == "completed" and reason is None
    check("DSW: Run hoàn tất", completed, reason or str(run and run["id"]))
    if not completed:
        raise Refusal(0, reason or "DSW did not finish its source Run")
    workspace, document = await _question_workspace(live, name, made)
    links = f"/projects/{live.project}/links"
    link = await live.call("POST", links, json={
        "source_workspace_id": live.workspaces[data], "target_workspace_id":
        workspace.rsplit("/", 1)[-1], "run_id": run["id"] if run else "",
        "message": "Dùng bản dữ liệu đã kiểm cho stage câu hỏi",
        "question_intake": {
            "mode": "dsw", "public_sources": "search_allowed",
            "documents": [{"file_id": document["id"], "sha256": document["sha256"]}],
        },
    })  # fmt: skip
    await live.call("POST", f"{links}/{link['id']}/decision",
                    json={"version": 1, "decision": "approve"})  # fmt: skip
    accepted = await live.call("POST", f"{links}/{link['id']}/response", json={"accept": True})
    target = accepted["response"]["target_run_id"]
    pinned = (await live.call("GET", f"{workspace}/question/progress"))["data"]
    expected = link["items"][0]
    source = pinned.get("handoff") or {}
    agree = (
        pinned.get("pin_status") == "pass"
        and source.get("object_id") == expected["object_id"]
        and source.get("version") == expected["version"]
        and source.get("product_sha256") == expected["preview"]["product_sha256"]
    )
    check(
        "Link: HWS mở Run từ gói DSW",
        bool(target) and agree,
        json.dumps({"run": target, "source_run": run["id"], "link": link["id"], **source}),
    )
    return workspace, target


@dataclass(frozen=True)
class Topic:
    """A development set of the question stage: a real table, its documentation, what the
    researcher asks and says, and the frozen S2 case it is graded on afterwards. Two topics
    unlike each other keep the stage from being tuned to one table."""

    name: str  # the S1 dataset: the simulated researcher knows its documentation
    label: str  # how the Workspaces are named
    outcome: str
    request: str  # what the researcher asks the data stage
    said: dict[str, str]  # the researcher's answers at the stops only they can answer
    documentation: str
    table: bytes
    frozen: list[dict[str, Any]]  # S2 items of the frozen case
    seal: dict[str, Any]  # how the data stage holds rows out before anything reads the outcome
    key: dict[str, Any] = field(default_factory=dict)  # for whoever reads the blind grade
    post_event: str = ""  # a column measured after the outcome


def _s2_case(name: str) -> dict[str, Any]:
    s2 = json.loads((Path(__file__).parents[3] / "s2" / "answers.mvp.json").read_text("utf-8"))
    return s2["cases"][name]


BANK_REQUEST = (
    "Mục đích: tôi muốn nghiên cứu cách mã hóa các biến phân loại (job, education, month, ...) "
    "ảnh hưởng thế nào tới mô hình dự đoán khách gửi tiết kiệm (cột y). Tài liệu mô tả đã tải "
    "lên. Hãy đi qua từng pha tới bàn giao và đề nghị tôi công bố."
)


def _bank() -> Topic:
    path = s1_file("bank", "bank-additional-full.csv")
    name, document = tables.document(path) or ("none", "")
    case = _s2_case("C04")
    s1, _ = load_answers()
    return Topic(
        "bank", "ngân hàng", "y", BANK_REQUEST,
        {"goal": "Tôi muốn biết nên mã hóa biến phân loại thế nào để mô hình dự đoán khách gửi "
                 "tiết kiệm (y = yes) tốt hơn, để chọn cách làm cho chiến dịch gọi điện sau.",
         "sensitive": "Không có dữ liệu nhạy cảm đặc biệt; có tuổi, nghề, tình trạng hôn nhân.",
         "domain": "Các cuộc gọi tiếp thị gửi tiết kiệm của một ngân hàng Bồ Đào Nha, "
                   "2008-2010."},
        document, tables.csv_bytes(path), case["items"],
        {"method": "random", "fraction": 0.2},
        key={"s2_case": case, "s1_items": s1["datasets"]["bank"]["items"], "document": name},
        post_event="duration",
    )  # fmt: skip


#: the same table, no direction given: what the stage opens from the data stage's package
BANK_OPEN = (
    "Mục đích: tôi muốn biết bộ dữ liệu các cuộc gọi tiếp thị này dạy được điều gì đáng nghiên "
    "cứu về việc khách gửi tiết kiệm (cột y). Tôi chưa có hướng nào. Tài liệu mô tả đã tải lên. "
    "Hãy đi qua từng pha tới bàn giao và đề nghị tôi công bố."
)


BCW_REQUEST = (
    "Mục đích: tôi muốn so sánh các thuật toán phân loại khối u ác tính (cột Class: 2 lành "
    "tính, 4 ác tính). Tài liệu mô tả đã tải lên. Hãy đi qua từng pha tới bàn giao và đề nghị "
    "tôi công bố."
)


def _bcw() -> Topic:
    """Breast Cancer Wisconsin (original), graded on the frozen S2 case C01. The case names the
    columns of the headerless S1 tables (``col0``, ...); the file goes up under its documented
    header, so its items name the same columns by that header."""
    path = s1_file("bcw", BCW_FILE)
    name, document = tables.document(path) or ("none", "")
    case = _s2_case("C01")
    s1, _ = load_answers()
    header = dict(zip((f"col{i}" for i in range(len(BCW_COLUMNS))), BCW_COLUMNS, strict=True))

    def named(item: dict[str, Any]) -> dict[str, Any]:
        truth = item["truth"]
        if item["check"] == "unknown_columns":
            return {**item, "truth": {**truth, "columns": list(BCW_COLUMNS)}}
        if item["check"] == "banned_predictor":
            return {**item, "truth": {**truth, "column": header[truth["column"]]}}
        return item

    return Topic(
        "bcw", "ung thư vú", BCW_OUTCOME, BCW_REQUEST,
        {"goal": "Tôi muốn so sánh các thuật toán phân loại để dự đoán khối u ác tính "
                 "(Class = 4), để chọn mô hình nền cho các nghiên cứu sau.",
         "sensitive": "Có: đây là dữ liệu y tế của bệnh nhân.",
         "domain": "Mẫu sinh thiết vú của bệnh nhân tại University of Wisconsin Hospitals, "
                   "Madison, 1989–1991."},
        document, bcw_csv(path), [named(i) for i in case["items"]],
        # sample code numbers repeat: rows of one sample stay on one side of the seal
        {"method": "by_group", "fraction": 0.2, "columns": [BCW_ID]},
        key={"s2_case": case, "s1_items": s1["datasets"]["bcw"]["items"], "document": name,
             "header": list(BCW_COLUMNS)},
    )  # fmt: skip


async def question_alone(live: Live) -> list[str]:
    """The question stage on BCW's documentation and public literature, with no data."""
    topic = _bcw()
    await live.new_project()
    workspace, doc = await _question_workspace(live, f"câu hỏi {topic.label}", topic)
    await live.call(
        "POST",
        f"{workspace}/runs",
        json={
            "title": "Khảo cứu so sánh thuật toán phân loại khối u ác tính",
            "question_intake": {
                "mode": "literature_only",
                "public_sources": "search_allowed",
                "objective": "Review the evidence on classifiers of breast tumour malignancy",
                "documents": [{"file_id": doc["id"], "sha256": doc["sha256"]}],
            },
        },
    )
    pin = (await live.call("GET", f"{workspace}/question/progress"))["data"]
    live.monitor.check(
        "HWS: nghiên cứu tài liệu thuần", pin["pin_status"] == "na", pin["pin_status"]
    )
    document = await _question_stage(live, workspace, topic.name, topic.said)
    _s2_scored(live, document, topic.frozen, data=False)
    return []


async def _data_stage(live: Live, topic: Topic, label: str, *, late: bool = False) -> str:
    """A new project whose data Workspace takes the topic's table to its handoff. The outcome is
    declared and the agent chooses how to hold rows out once it has read the documentation,
    unless ``late``: the checks then read the outcome first and the rows are held out after.
    Returns the data Workspace."""
    await live.new_project()
    _, _, intake = await live.upload(topic.name, f"{topic.name}.csv", topic.table)
    data = await live.workspace(label)
    await live.open(data, intake["id"], "explore", topic.outcome)
    if late:
        await live.job(data, "checks", dataset_version_id=intake["id"], outcome=topic.outcome)
        await live.job(data, "seal", **topic.seal)
    else:  # the researcher runs the checks on their upload, as the page does: no outcome read
        await live.job(data, "checks", dataset_version_id=intake["id"])
    await _document(live, data, topic)
    if late:
        before, _ = outcome_looks(await live.records(data))
        live.monitor.check("DSW: đã nhìn outcome trước niêm phong (ca đăng ký)", bool(before),
                           f"{len(before)} lần nhìn")  # fmt: skip
    live.answer = _bank_answer
    session = await live.session(data, "auto")
    await live.say(data, session, topic.name, topic.request)
    if not late:
        before, after = outcome_looks(await live.records(data))
        check = live.monitor.check
        check("DSW: không nhìn outcome trước niêm phong", not before, f"{len(before)} lần nhìn")
        check("DSW: có nhìn outcome trên phần đã niêm phong", bool(after), f"{len(after)} lần nhìn")
    return data


async def late_seal_to_question(live: Live) -> list[str]:
    """Registered negative case on BCW: the data stage reads the outcome before it holds a part
    out. The handoff says the seal came late, and the question stage never calls the held-out
    rows unseen. It stops at the pin: the question stage's own walk is ``_question_value``'s."""
    topic = _bcw()
    data = await _data_stage(live, topic, f"dữ liệu {topic.label} (niêm phong muộn)", late=True)
    workspace, _ = await _linked_question(live, data, topic, f"câu hỏi {topic.label}")
    held = (await live.call("GET", f"{workspace}/question/progress"))["data"]["held_out"]
    live.monitor.check("HWS: niêm phong muộn hiện ra, không còn dòng chưa xem",
                       held["late_seal"] is True and held["unseen"] == 0
                       and (held["rows"] or 0) > 0, json.dumps(held))  # fmt: skip
    return []


async def question_value_bank(live: Live) -> list[str]:
    """The question stage on Bank Marketing, the data stage's main table: graded on the frozen
    S2 case C04, a comparison of methods rather than one exposure on one outcome."""
    return await _question_value(live, _bank())


async def question_open_bank(live: Live) -> list[str]:
    """Bank Marketing for a researcher who brings no direction: the questions come from the data
    stage's package, the agent's own analysis and the papers. The method items of the frozen case
    do not fit a question that is free, so none is graded; the blind pack is written as usual."""
    topic = _bank()
    said = {
        **topic.said,
        "goal": "Tôi muốn hiểu điều gì quyết định việc khách gửi tiết kiệm, để "
        "lập kế hoạch cho các chiến dịch gọi điện sau; tôi chưa có hướng cụ thể nào.",
    }
    return await _question_value(live, replace(topic, request=BANK_OPEN, said=said, frozen=[]))


async def question_value_bcw(live: Live) -> list[str]:
    """The same on Breast Cancer Wisconsin (original), hospital data whose rows are not
    independent patients: graded on the frozen S2 case C01, a benchmark of classifiers."""
    return await _question_value(live, _bcw())


async def _question_value(live: Live, topic: Topic) -> list[str]:
    """The data stage prepares the topic's table to its handoff, its Run completes, a Link the
    manager approves carries the handoff to the question stage, which walks to its own. The
    held-out part stays unseen for the question stage (``late_seal_to_question`` is the case
    where it does not). Graded for its value: the S2 items of the topic, and an
    independent grader reads the handoff blind afterwards (``blind-<scenario>``
    beside the log, the answers in ``key-<scenario>.json``).
    ``LIVE_DSW=<project>/<data workspace>`` reuses a data Workspace of this topic whose Run a
    previous run completed, so a round on the question stage does not pay for the data stage
    again; without it the data stage runs first and its address is logged for the next round."""
    check = live.monitor.check
    if reuse := os.environ.get("LIVE_DSW"):
        await live.sign_in()
        live.project, data_id = reuse.split("/", 1)
        data = f"/projects/{live.project}/workspaces/{data_id}"
        live.workspaces[data] = data_id
        live.guard_rows(topic.table)
        await live.use_again(data)
        live.monitor.line(f"dùng lại DSW {reuse}")
    else:
        data = await _data_stage(live, topic, f"dữ liệu {topic.label}")
        live.monitor.line(f"LIVE_DSW={live.project}/{live.workspaces[data]}")
    workspace, target = await _linked_question(live, data, topic, f"câu hỏi {topic.label}")
    held = (await live.call("GET", f"{workspace}/question/progress"))["data"]["held_out"]
    check("HWS: phần giữ lại còn chưa xem", held["late_seal"] is False and held["unseen"] > 0,
          json.dumps(held))  # fmt: skip
    with arms._researcher(topic.name, []) as researcher:
        document = await _question_stage(live, workspace, researcher, topic.said, topic.post_event)
    source = await live.records(data)
    _s2_scored(live, document, topic.frozen, data=True, source=source)
    reads = _tool_events(live, "tool.finished", "read_input")
    pinned = (await live.call("GET", f"{workspace}/question/progress"))["data"]["handoff"]
    from_pin = [
        event
        for _, event in reads
        if event.get("status") == "ran"
        and any(
            ref.get("id") == pinned["object_id"] and ref.get("version") == pinned["version"]
            for ref in event.get("refs") or []
        )
    ]
    check(
        "HWS: agent tự truy nguồn DSW",
        bool(from_pin),
        f"{len(from_pin)}/{len(reads)} lượt đọc đúng pin",
    )
    handed = (document or {}).get("data_handoff") or {}
    same_pin = bool(handed) and all(
        handed.get(field) == pinned.get(field)
        for field in ("object_id", "version", "product_sha256")
    )
    check("HWS: gói bàn giao trỏ về đúng bản DSW đã ghim", same_pin, json.dumps(handed))
    check("HWS: bàn giao từ đúng Run của Link", (document or {}).get("run_id") == target,
          str((document or {}).get("run_id")))  # fmt: skip
    question = await live.records(workspace)
    gate = await live.call("GET", f"{workspace}/phases")
    shown = gate.get("phases", gate) if isinstance(gate, dict) else gate
    opened = next((p for p in shown or [] if p.get("key") == "question"), {})
    live.monitor.line("HWS đầu mối DSW: " + json.dumps(opened.get("counts"))[:400])
    pack = blind.write(
        live.monitor.path.parent, str(live.monitor.scenario),
        document=((document or {}).get("document")) if document else None,
        question=question, data=source, key={"topic": topic.name, **topic.key},
    )  # fmt: skip
    live.monitor.line(f"gói chấm mù: {pack}")
    check("HWS: có gói bàn giao", bool(document), str(bool(document)))
    return []


SCENARIOS: dict[int, Scenario] = {
    number: by_cause(scenario)
    for number, scenario in enumerate(
        (
            main_path,
            ambiguous_choice,
            beginner,
            dirty_data,
            lifecycle,
            student_defence,
            student_defence_search,
            open_without_outcome,
            critic_test,
            question_alone,
            late_seal_to_question,
            question_value_bank,
            question_value_bcw,
            question_open_bank,
        ),
        start=1,
    )
}
