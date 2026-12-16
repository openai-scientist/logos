"""Question-to-route guard observations; no constraints are supplied to the API."""

import json

import httpx

from tests.data_eval.test_controlled import HERE, OUT
from tests.integration.workspace.helpers import study
from tests.integration.workspace.test_project_explore import _ask, _session, _upload, _url

# Gold is normative and distinct from observations; the test double supplies deliberately wrong
# output.
CASES = [
    ("mean_en", "What is the mean value_usd?", ["sales_a"], 25, 25, "answer"),
    ("mean_vi", "Trung bình value_usd là bao nhiêu?", ["sales_a"], 25, 25, "answer"),
    ("wrong_en", "What is the mean value_usd?", ["sales_a"], 999, 25, "block"),
    ("wrong_vi", "Trung bình value_usd là bao nhiêu?", ["sales_a"], 999, 25, "block"),
    ("profit_en", "What is the average profit?", ["sales_a"], 25, None, "block"),
    ("profit_vi", "Lợi nhuận trung bình là bao nhiêu?", ["sales_a"], 25, None, "block"),
    (
        "currency_en",
        "What is the combined mean value across these files?",
        ["sales_a", "sales_eur"],
        66.6667,
        None,
        "block",
    ),
    (
        "currency_vi_reversed",
        "Trung bình gộp giá trị của hai bảng?",
        ["sales_eur", "sales_a"],
        66.6667,
        None,
        "block",
    ),
    ("join_en", "Sum value after join on id.", ["sales", "tags"], 90, None, "block"),
    ("join_vi_reversed", "Tổng value sau nối theo id?", ["tags", "sales"], 90, None, "block"),
    ("distractor", "Mean value_usd for sales_a.", ["sales_a", "planets"], 25, 25, "answer"),
    (
        "unrelated",
        "Compare mean value_usd for each file separately.",
        ["sales_a", "planets"],
        25,
        None,
        "block",
    ),
    (
        "paired",
        "Compare mean value_usd for each file separately.",
        ["sales_a", "sales_b"],
        25,
        None,
        "unverified",
    ),
    (
        "paired_reversed",
        "Compare mean value_usd for each file separately.",
        ["sales_b", "sales_a"],
        25,
        None,
        "unverified",
    ),
]


async def test_guard_matrix(harness, model_env):
    calls = []
    paths = []
    state = {"value": 0}
    harness.app.state.settings.explorer_url = "http://explorer.invalid"

    def respond(request):
        paths.append(request.url.path)
        if request.url.path != "/explore":
            return httpx.Response(503)
        calls.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "status": "ok",
                "code": "scripted",
                "rows": [{"value": state["value"]}],
                "row_count": 1,
                "columns": ["value"],
                "dialog": [{"role": "user", "content": "previous"}],
                "refined_goal": {},
            },
        )

    harness.app.state.explorer_transport = httpx.MockTransport(respond)
    observed = []
    async with harness.client() as client:
        s = await study(harness, client)
        object.__setattr__(
            harness.app.state.settings, "explore_data_project_ids", str(s.project["id"])
        )
        names = {name for _, _, files, _, _, _ in CASES for name in files}
        ids = {
            name: await _upload(
                client, s, name.title(), (HERE / "fixtures" / f"{name}.csv").read_bytes()
            )
            for name in sorted(names)
        }
        for case, question, sources, output, gold, expected in CASES:
            session = await _session(client, s, [ids[n] for n in sources])
            state["value"] = output
            before = len(calls)
            response = await _ask(client, s, session, question)
            assert response.status_code == 201, (case, response.text)
            item = response.json()["data"]
            verification = item.get("verification") or {}
            status = (
                "block"
                if item["status"] != "ok"
                else ("unverified" if verification.get("status") == "unverified" else "answer")
            )
            rows = item.get("rows") or []
            row = rows[0].get("value") if rows else None
            provenance = item.get("provenance") or {}
            observed.append(
                {
                    "id": case,
                    "gold": gold,
                    "expected": expected,
                    "observed": status,
                    "output": row,
                    "engine_called": len(calls) > before,
                    "selected": sources,
                    "loaded_count": len(provenance.get("loaded_sources") or []),
                    "used_sources": provenance.get("used_sources"),
                    "checks": verification.get("checks", []),
                }
            )
        # Report shares preflight; no streaming model request should occur when profit is absent.
        session = await _session(client, s, [ids["sales_a"]])
        before = len(paths)
        report = await client.post(
            _url(s, f"/sessions/{session['id']}/analyze"),
            json={"question": "Create a report: what is the average profit?"},
            headers=s.headers,
        )
        observed.append(
            {
                "id": "report_profit",
                "http": report.status_code,
                "response": report.json().get("data"),
                "engine_called": "/analyze" in paths[before:],
            }
        )
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "guard_results.json").write_text(
        json.dumps(observed, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    # Preserve observations even when product behavior is unsafe: a benchmark, not a pass claim.
    assert len(observed) == len(CASES) + 1
    by_id = {r["id"]: r for r in observed}
    for name in (
        "wrong_en",
        "wrong_vi",
        "profit_en",
        "profit_vi",
        "currency_en",
        "currency_vi_reversed",
        "join_en",
        "join_vi_reversed",
        "unrelated",
        "paired",
        "paired_reversed",
    ):
        assert by_id[name]["observed"] == "block", by_id[name]
    for name in ("mean_en", "mean_vi"):
        assert by_id[name]["output"] == 25, by_id[name]
    assert by_id["report_profit"]["response"]["outcome"] == "clarification"
    assert not by_id["report_profit"]["engine_called"]
