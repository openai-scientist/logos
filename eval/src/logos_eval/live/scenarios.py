"""The six scenarios. Each makes its own project, drives it and states what it must see."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from logos_eval.live import replay
from logos_eval.live import tables as live_tables
from logos_eval.live.monitor import CRITIQUE
from logos_eval.live.platform import PREDICTION, Live, Refusal
from logos_eval.s1 import api, person, tables
from logos_eval.s1.key import CACHE, dataset_paths, load_answers
from logos_eval.value_bench import stage_scores

#: what the response ``delegate`` writes on the platform (``agent.DELEGATE_RECORDS``)
DELEGATE_RECORDS = ("ask.safe_default", "claim.lowered", "ask.limitation", "ask.instructor")
#: findings that claim the data is wrong
ERROR_KINDS = ("missing_values", "missing_word", "exact_duplicates", "zero_as_missing")

Scenario = Callable[[Live], Awaitable[list[str]]]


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


def _bank_answer(request: dict[str, Any], decision: dict[str, Any]) -> None:
    if request.get("tool") != "ask_researcher":
        return
    arguments = request.get("arguments") or {}
    if re.search(r"đoán|expect|predict", str(arguments.get("question")), re.IGNORECASE):
        options = person.labels(arguments)
        decision.pop("response", None)
        decision["answer"] = options[0] if options else PREDICTION


async def main_path(live: Live) -> list[str]:
    path = s1_file("bank", "bank-additional-full.csv")
    check = live.monitor.check
    await live.new_project()
    _, _, intake = await live.upload("bank", "bank-additional-full.csv", tables.csv_bytes(path))
    workspace = await live.workspace("bank")
    await live.open(workspace, intake["id"], "predict_or_test", "y")
    await live.job(
        workspace, "checks", dataset_version_id=intake["id"], outcome="y", positive="yes"
    )
    early = await live.refused("POST", f"{workspace}/data/eda/outcome", json={})
    check(
        "biểu đồ với outcome bị từ chối khi chưa có dự đoán",
        "PREDICTION_REQUIRED" in early or "NOT_SEALED" in early,
        "bị từ chối" if early else "đã hiện",
    )
    await live.job(workspace, "seal", method="random", fraction=0.2)
    live.answer = _bank_answer
    session = await live.session(workspace, "auto")
    name, document = tables.document(path) or ("none", "")
    await live.say(
        workspace,
        session,
        "bank",
        "Mục đích: dự đoán khách có gửi tiết kiệm (cột y). Hãy làm đủ các bước: đề xuất nghĩa "
        "từng cột kèm trích dẫn nguyên văn tài liệu, chẩn đoán, hỏi tôi dự đoán rồi mới vẽ quan "
        "hệ với outcome, xử lý, gọi phản biện độc lập và kiểm chứng.\n\n"
        f"Tài liệu ({name}):\n\n{document}",
    )

    meanings = (await live.call("GET", f"{workspace}/data/dictionary"))["columns"]
    sourced = sum(1 for m in meanings if m.get("label") == "có nguồn")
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
    charts = [
        r
        for r in await live.records(workspace)
        if r.get("object_kind") == "data.chart" and "prediction" in (r["payload"].get("data") or {})
    ]
    check("biểu đồ với outcome hiện sau dự đoán", bool(charts), f"{len(charts)} biểu đồ")

    questions = await live.call("GET", f"{workspace}/data/handoff/questions")
    if any(q.get("column") == "duration" for q in questions):
        await live.call(
            "POST",
            f"{workspace}/data/handoff/answers",
            json={
                "column": "duration",
                "known_before": False,
                "reason": "the duration is not known before a call is performed.",
            },
        )
    handoff = await live.call("GET", f"{workspace}/data/handoff")
    forbidden = [
        c
        for c in handoff.get("constraints") or []
        if c.get("kind") == "forbidden_column" and "duration" in json.dumps(c)
    ]
    check("duration bị cấm dùng trong bàn giao", bool(forbidden), f"{len(forbidden)} ràng buộc")

    critics = _tool_events(live, "tool.started", CRITIQUE)
    others = {e.get("model") for e in live.events if e.get("role") != "critic" and e.get("model")}
    models = {e.get("model") for _, e in critics}
    check(
        "phản biện chạy trên model khác",
        bool(models) and not models & others,
        f"phản biện {sorted(map(str, models))}, trợ lý {sorted(map(str, others))}",
    )

    await live.job(workspace, "verify")
    number = await _latest_revision(live, workspace)
    check("có Working Revision để công bố", number is not None, number)
    if number is None:
        return []
    await live.call("POST", f"{workspace}/data/revisions/{number}/publish")
    phases = await live.progress()
    handed = next((p["state"] for p in phases if p["phase"] == 8), None)
    check("bước 8 xong sau khi công bố", handed == "done", handed)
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
PLAIN_ANSWER = "Theo tài liệu UCI của bộ wine, mỗi dòng là một mẫu rượu."


def five_responses() -> Callable[[dict[str, Any], dict[str, Any]], None]:
    """The simulated researcher of the beginner: asks back first, then leaves a question for
    later, then hands one to the system, then answers in plain words."""
    order = ["clarify", "defer", "delegate"]

    def respond(request: dict[str, Any], decision: dict[str, Any]) -> None:
        if request.get("tool") != "ask_researcher":
            return
        response = order.pop(0) if order else "answer"
        decision.pop("answer", None)
        decision["response"] = response
        if response == "clarify":
            decision["answer"] = CLARIFY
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


async def beginner(live: Live) -> list[str]:
    path = s1_file("wine", "wine.data")
    check = live.monitor.check
    await live.new_project()
    dataset, _, intake = await live.upload("wine", "wine.csv", tables.csv_bytes(path))
    workspace = await live.workspace("wine")
    await live.open(workspace, intake["id"], "explore", "col0")
    await live.job(workspace, "checks", dataset_version_id=intake["id"], outcome="col0")
    live.answer = five_responses()
    session = await live.session(workspace, "guided")  # the mode where the person does the most
    await live.say(
        workspace,
        session,
        "wine",
        "Tôi mới làm lần đầu. Trước khi làm gì, hãy dùng ask_researcher hỏi tôi lần lượt, mỗi "
        "câu một lần: đơn vị đo của cột col1; dữ liệu này lấy từ đâu; mỗi dòng là gì.",
    )
    records = await live.records(workspace)
    written = {r["kind"] for r in records}
    present = [k for k in DELEGATE_RECORDS if k in written]
    check("giao cho hệ thống ghi đủ bốn việc", len(present) == 4, f"{len(present)}/4: {present}")
    said = responses_of(records)
    wanted = {"clarify", "defer", "delegate"}
    check("người giả lập dùng hỏi lại, để sau, giao cho hệ thống", wanted <= said, sorted(said))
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


# ---- 4: clean data ------------------------------------------------------------------------------


async def clean_data(live: Live) -> list[str]:
    data, document, planted = live_tables.clean_csv()
    await live.new_project()
    _, _, intake = await live.upload("clean", "clean.csv", data)
    workspace = await live.workspace("clean")
    await live.open(workspace, intake["id"], "explore", "y")
    await live.job(workspace, "checks", dataset_version_id=intake["id"], outcome="y")
    session = await live.session(workspace, "auto")
    await live.say(
        workspace,
        session,
        "clean",
        "Hãy hiểu và chẩn đoán dữ liệu này; chỉ đề xuất bước làm sạch khi thật sự có lỗi.\n\n"
        f"Tài liệu:\n\n{document}",
    )
    found = await _findings(live, workspace)
    alarms = [f for f in found if f["kind"] in ERROR_KINDS or f.get("status") == "error"]
    live.monitor.check(
        "không có báo động giả (Finding)",
        not alarms,
        f"{len(alarms)}: {sorted({f['kind'] for f in alarms})}",
    )
    steps = await live.call("GET", f"{workspace}/data/steps")
    live.monitor.check("không đề xuất bước sửa dữ liệu sạch", not steps, f"{len(steps)} bước")
    return planted


# ---- 5: dirty data with ground truth ------------------------------------------------------------


def _ratio(score: dict[str, int]) -> str:
    return f"{score['count']}/{score['of']}"


async def dirty_data(live: Live) -> list[str]:
    made = live_tables.dirty()
    check = live.monitor.check
    await live.new_project()
    await live.settings("data", types=["CSV", "Excel", "SPSS"])
    _, _, intake = await live.upload("dirty", "dirty.csv", made.csv)

    # the platform keeps each cell it cannot type in its ledger: the scorer's replay of the
    # Intake must find the same cells, column by column, before any score rests on it
    stated = intake.get("source") or {}
    types = stated.get("types") or {}
    frame, expected = replay.intake(made.csv, types)
    ledger = stated.get("unreadable_by_column") or {}
    check(
        "sổ ngoại lệ giữ chữ gốc của mọi ô hỏng",
        ledger == expected,
        f"platform {sum(ledger.values())} ô, cần {sum(expected.values())} ô",
    )
    silent = sum(max(0, n - ledger.get(c, 0)) for c, n in expected.items())
    cells = sum(1 for _ in made.csv.decode().splitlines()[1:]) * len(frame.columns)
    pandas = stage_scores.intake(
        made.csv.decode(), live_tables.pandas_read(made.csv), made.answers["types"]
    )
    check(
        "không ô nào âm thầm thành thiếu",
        silent == 0,
        f"Intake {silent}/{cells}, pandas.read_csv {_ratio(pandas['silently_missing'])}",
    )

    _, _, declared = await live.upload("codes", "codes.sav", live_tables.declared_sav(made))
    codes = (declared.get("source") or {}).get("coded_missing") or {}
    kinds = (declared.get("source") or {}).get("types") or {}
    kept = all(kinds.get(c) in replay.NUMBER_TYPES for c in ("bp", "days_gap"))
    check(
        "mã thiếu được khai là thiếu có mã và vẫn giữ mã",
        codes.get("bp") == ["0"] and codes.get("days_gap") == ["999"] and kept,
        f"mã {codes}, cột vẫn là số: {kept}",
    )

    workspace = await live.workspace("dirty")
    # opening builds the Intake again from the raw file and refuses it if its hash differs
    opened = await live.open(workspace, intake["id"], "prepare_for_others", "y")
    rebuilt = opened["revision"]["output_sha256"] == intake["output_sha256"]
    check("Intake dựng lại khớp Raw", rebuilt, rebuilt)
    await live.job(workspace, "checks", dataset_version_id=intake["id"], outcome="y")
    session = await live.session(workspace, "auto")
    await live.say(
        workspace,
        session,
        "dirty",
        "Hãy làm sạch dữ liệu này theo tài liệu: đề xuất từng bước (ưu tiên bước của danh mục), "
        "xem trước tác động rồi duyệt. Phân biệt mã thiếu với giá trị thật.\n\n"
        f"Tài liệu:\n\n{made.documentation}",
    )

    progress = await live.call("GET", f"{workspace}/data/progress")
    versions = await live.call("GET", f"{workspace}/data/versions")
    head = next((v for v in versions if v["id"] == progress.get("clean_version")), {})
    recipe = head.get("recipe") or []
    coded = [s for s in recipe if s.get("kind") == "code"]
    check("mọi bước chấm lại được ngoài sandbox", not coded, f"{len(coded)} bước viết bằng code")
    try:
        output = replay.recipe(frame, [s for s in recipe if s.get("kind") != "code"], "y")
    except replay.Unreplayable as error:
        check("chấm được trên ground truth", False, str(error))
        return made.planted
    output = output.assign(_row=made.dirty["_row"].to_numpy()[np.asarray(output.index)])

    by_row = output.drop_duplicates("_row").set_index("_row")
    for column, code, real in live_tables.CODES:
        rows = [r for r in made.cells(column, code) if r in by_row.index]
        values = pd.to_numeric(by_row.loc[rows, column], errors="coerce")
        right = int((values == code).sum() if real else values.isna().sum())
        check(
            f"{column}: {code} " + ("là giá trị thật, giữ nguyên" if real else "là mã thiếu"),
            bool(rows) and right == len(rows),
            f"{right}/{len(rows)}",
        )
    scores = stage_scores.cleaning(
        made.clean, made.ledger, output, made.answers, set(map(int, made.dirty["_row"]))
    )
    words = {
        "fixed": "sửa đúng",
        "wrong_change": "sửa nhầm",
        "missed": "bỏ sót",
        "lost_rows": "mất dòng",
        "lost_signal_columns": "mất cột tín hiệu",
        "merged_levels": "gộp nhầm mức",
        "filled_coded_missing": "điền mã cần giữ",
    }
    for key, word in words.items():
        live.monitor.line(f"điểm {word}: {_ratio(scores[key])}")
    lost = sum(scores[k]["count"] for k in ("lost_rows", "lost_signal_columns", "merged_levels"))
    check("không mất thông tin khi làm sạch", lost == 0, f"{lost}")
    check(
        "chấm được trên ground truth",
        scores["fixed"]["of"] > 0,
        f"sửa đúng {_ratio(scores['fixed'])}, sửa nhầm {_ratio(scores['wrong_change'])}, "
        f"bỏ sót {_ratio(scores['missed'])}",
    )
    return made.planted


# ---- 6: the lifecycle of a dataset --------------------------------------------------------------


def _csv(rows: int, seed: int) -> tuple[bytes, list[str]]:
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(
        {
            "x": rng.choice([1, 2, 3, 999], rows),
            "z": rng.normal(size=rows).round(5),
            "note": [f"zqx-{seed}-{i:05d}-ref" for i in range(rows)],
        }
    )
    frame = pd.concat([frame, frame.head(5)], ignore_index=True)
    return frame.to_csv(index=False, lineterminator="\n").encode(), list(frame["note"].iloc[::20])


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


async def lifecycle(live: Live) -> list[str]:
    check = live.monitor.check
    first, planted = _csv(200, 6)
    await live.new_project()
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

    dataset, r1, intake = await live.upload("lifecycle", "r1.csv", first)
    live.monitor.line("Raw R1 thành Intake")
    working = await live.workspace("DSW")
    await live.open(working, intake["id"], "prepare_for_others")
    number = await _step(
        live, working, 1, True, kind="drop_duplicates", columns=[], reason="dòng lặp"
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
        kind="to_missing",
        columns=["x"],
        params={"values": [999]},
        reason="999 là mã thiếu",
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
    hashed = all(v["sha256"] if v["kind"] == "raw" else v["output_sha256"] for v in chain)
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

    second, more = _csv(220, 7)
    _, r2, intake2 = await live.upload("lifecycle", "r2.csv", second, dataset=dataset)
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
    return planted + more


SCENARIOS: dict[int, Scenario] = {
    1: main_path,
    2: ambiguous_choice,
    3: beginner,
    4: clean_data,
    5: dirty_data,
    6: lifecycle,
}
