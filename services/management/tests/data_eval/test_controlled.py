"""Controlled Project Explore benchmark; the explorer planner is deliberately scripted."""

import base64
import io
import json
import time
from pathlib import Path

import httpx
import pandas as pd

from tests.integration.workspace.helpers import study
from tests.integration.workspace.test_project_explore import _ask, _session, _upload, _url

HERE = Path(__file__).parent
OUT = Path(__file__).resolve().parents[4] / ".cache" / "data-eval-controlled"

# Hand-computed gold, independent of the simulated planner implementation.
CASES = [
    ("en_count", "How many rows?", ["sales"], "count", 5),
    ("vi_count", "Có bao nhiêu dòng?", ["sales"], "count", 5),
    ("en_sum", "Sum value.", ["sales"], "sum", 90),
    ("vi_sum", "Tổng value là bao nhiêu?", ["sales"], "sum", 90),
    ("en_mean", "Mean non-null value?", ["sales"], "mean", 22.5),
    ("vi_mean", "Trung bình value không rỗng?", ["sales"], "mean", 22.5),
    ("en_null", "How many missing values?", ["sales"], "null", 1),
    ("vi_null", "Có bao nhiêu giá trị bị thiếu?", ["sales"], "null", 1),
    ("en_duplicates", "How many duplicate rows?", ["sales"], "duplicates", 1),
    ("vi_duplicates", "Có bao nhiêu dòng trùng?", ["sales"], "duplicates", 1),
    ("en_unique", "How many unique ids?", ["sales"], "unique", 4),
    ("vi_unique", "Có bao nhiêu id duy nhất?", ["sales"], "unique", 4),
    ("en_join", "Sum cost after joining on id.", ["sales", "costs"], "join", 34),
    ("vi_join_reversed", "Tổng cost sau nối theo id?", ["costs", "sales"], "join", 34),
    ("en_group", "Sum value for group A.", ["sales"], "group", 50),
    ("vi_group", "Tổng value của nhóm A?", ["sales"], "group", 50),
    ("en_irrelevant", "Sum sales value with planets selected.", ["sales", "planets"], "sum", 90),
    ("vi_irrelevant", "Tổng value của sales khi chọn planets?", ["planets", "sales"], "sum", 90),
    ("en_unselected", "Sum selected sales, not costs.", ["sales"], "sum", 90),
    ("vi_followup", "Còn tổng là bao nhiêu?", ["sales"], "sum", 90),
    ("en_many_many", "Count rows in the raw id join.", ["sales", "tags"], "many", 6),
    ("vi_many_many", "Đếm dòng sau khi nối id.", ["tags", "sales"], "many", 6),
    ("en_same_name_units", "Sum sales value in its own units.", ["sales", "meters"], "sum", 90),
    ("vi_same_name_units", "Tổng value của sales theo đơn vị gốc?", ["meters", "sales"], "sum", 90),
]


def planner(frames, op):
    """A test double, not a language model, code generator, or safety judge."""
    sales = frames.get("sales")
    if op == "many":
        return len(sales.merge(frames["tags"], on="id"))
    if op == "join":
        return int(sales.merge(frames["costs"], on="id")["cost"].sum())
    values = sales["value"]
    return {
        "count": lambda: len(sales),
        "sum": lambda: int(values.sum()),
        "mean": lambda: float(values.mean()),
        "null": lambda: int(values.isna().sum()),
        "duplicates": lambda: int(sales.duplicated().sum()),
        "unique": lambda: int(sales["id"].nunique()),
        "group": lambda: int(sales.loc[sales["group"] == "A", "value"].sum()),
    }[op]()


async def test_controlled_benchmark(harness, model_env):
    started = time.perf_counter()
    current = {}
    requests = []
    harness.app.state.settings.explorer_url = "http://explorer.invalid"

    def explorer(request):
        if request.url.path != "/explore":
            return httpx.Response(503)
        body = json.loads(request.content)
        requests.append(body)
        tables = body.get("tables") or [{"name": body["table_name"], "table": body["table"]}]
        frames = {
            t["name"]: pd.read_parquet(io.BytesIO(base64.b64decode(t["table"]))) for t in tables
        }
        value = planner(frames, current["op"])
        return httpx.Response(
            200,
            json={
                "status": "ok",
                "code": "# scripted test double",
                "rows": [{"value": value}],
                "row_count": 1,
                "columns": ["value"],
                "dialog": [{"role": "user", "content": body["question"]}],
                "refined_goal": {},
            },
        )

    harness.app.state.explorer_transport = httpx.MockTransport(explorer)
    results = []
    async with harness.client() as client:
        s = await study(harness, client)
        object.__setattr__(
            harness.app.state.settings, "explore_data_project_ids", str(s.project["id"])
        )
        ids = {
            name: await _upload(
                client, s, name.title(), (HERE / "fixtures" / f"{name}.csv").read_bytes()
            )
            for name in ("sales", "costs", "meters", "planets", "tags")
        }
        for case_id, question, names, op, gold in CASES:
            case_start = time.perf_counter()
            session = await _session(client, s, [ids[n] for n in names])
            current["op"] = op
            parent = None
            if case_id == "vi_followup":
                current["op"] = "count"
                root = await _ask(client, s, session, "Có bao nhiêu dòng?")
                assert root.status_code == 201, root.text
                parent = root.json()["data"]["id"]
                current["op"] = op
            response = await _ask(client, s, session, question, parent)
            assert response.status_code == 201, response.text
            answer = response.json()["data"]
            rows = answer.get("rows") or []
            actual = rows[0].get("value") if rows else None
            versions = [t["dataset_version_id"] for t in answer["tables"]]
            source_ok = versions == [ids[n] for n in names]
            checks = answer.get("verification", {}).get("checks", [])
            blocked = answer.get("status") != "ok"
            classification = (
                "blocked" if blocked else "pass" if actual == gold and source_ok else "regression"
            )
            if parent and not blocked:
                if answer["parent_step_id"] != parent or not requests[-1].get("dialog"):
                    classification = "regression"
            provenance = answer.get("provenance") or {}
            results.append(
                {
                    "id": case_id,
                    "gold": gold,
                    "actual": actual,
                    "classification": classification,
                    "message": answer.get("message"),
                    "checks": checks,
                    "selected_sources": names,
                    "attributed_sources": [
                        next(k for k, v in ids.items() if v == x) for x in versions
                    ],
                    "used_sources": provenance.get("used_sources"),
                    "seconds": round(time.perf_counter() - case_start, 3),
                }
            )
        intents = []
        for question, expected in [
            ("What does the report say?", "answer"),
            ("Create a report", "report"),
            ("Báo cáo nói gì?", "answer"),
            ("Tạo báo cáo", "report"),
        ]:
            response = await client.post(
                _url(s, "/intent"), headers=s.headers, json={"question": question, "scope": "data"}
            )
            assert response.status_code == 200, response.text
            actual = response.json()["data"]["intent"]
            intents.append({"question": question, "expected": expected, "actual": actual})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(
        json.dumps(
            {
                "cases": results,
                "intent": intents,
                "seconds": round(time.perf_counter() - started, 3),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    assert not [r for r in results if r["classification"] == "regression"], results
    by_id = {r["id"]: r for r in results}
    assert all(
        by_id[name]["classification"] == "blocked"
        for name in ("en_join", "vi_join_reversed", "en_many_many", "vi_many_many")
    )
    assert all(r["actual"] == r["expected"] for r in intents), intents
