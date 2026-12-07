"""Data preparation in a data Workspace, through the agent's tools and the read routes: features
are labelled by how they learn and show their runs and looks, one learnt from the outcome waits
for the seal and looks once, a pattern needs its run, a cleaning step's evidence never read the
outcome, the multiverse reports every combination, and the critic runs on its own model or the
record says it did not. The model is scripted; no route, record or event holds a raw value."""

from uuid import UUID

import pytest
from agents.testing import ScriptedModel, assistant_message, function_call
from logos_agent import Role
from logos_agent.events import NOT_INDEPENDENT
from logos_data.objects import Run

from management.workspace.data import service
from management.workspace.data.jobs import jobs_of
from management.workspace.data.store import Actor
from tests.helpers.datasets import upload_dataset
from tests.helpers.harness import Harness
from tests.integration.workspace.helpers import (
    RAW_VALUE,
    agent_session,
    records,
    study,
    turn,
    workspace,
)
from tests.integration.workspace.test_workspace_data import _job, table

MODES = ["guided", "together", "auto"]


async def _prepared(harness, client, *, sealed=True, critic=False):
    s = await study(harness, client)
    harness.app.state.workspace_toolkits = None  # the platform's own tools
    if not critic:
        harness.app.state.workspace_models = lambda role: None if role == Role.CRITIC else s.model
    ws = await workspace(client, s)
    base = f"{s.base}/{ws['id']}/data"
    uploaded = await upload_dataset(
        client, s.session, s.project["id"], content=table(), filename="bank.csv"
    )
    version_id = uploaded.json()["data"]["latest_version"]["id"]
    await _job(
        harness,
        client,
        base,
        await client.post(
            f"{base}/checks",
            json={"dataset_version_id": version_id, "outcome": "y", "positive": "yes"},
            headers=s.headers,
        ),
    )
    if sealed:
        await _job(
            harness,
            client,
            base,
            await client.post(
                f"{base}/seal", json={"method": "tail_by_order", "fraction": 0.2}, headers=s.headers
            ),
        )
    return s, ws, base


async def _say(harness, client, s, ws, sess, *steps) -> None:
    """One turn in which the model makes ``steps`` (calls), then answers."""
    s.model.extend([*([step] for step in steps), [assistant_message("xong")]])
    await turn(harness, client, s, ws["id"], sess["id"])


def _finished(rows) -> dict[str, dict]:
    return {r.payload["call_id"]: r.payload for r in rows if r.kind == "tool.finished"}


def _received(s, call_id: str) -> str:
    for call in s.model.calls:
        for item in call.input:
            if isinstance(item, dict) and item.get("call_id") == call_id and "output" in item:
                return item["output"]
    raise AssertionError(f"the model never received an output for {call_id}")


def _count(rows, kind: str) -> int:
    return sum(1 for r in rows if r.object_kind == kind and r.kind == "object.committed")


async def _approve(harness, client, s, ws, sess, call_id: str, mode: str) -> None:
    decision = {"call_id": call_id, "approve": True}
    if mode == "guided":
        decision["prediction"] = "một cột mới"
    response = await client.post(
        f"{s.base}/{ws['id']}/sessions/{sess['id']}/approvals",
        json={"decisions": [decision]},
        headers=s.headers,
    )
    assert response.status_code == 202, response.text
    from tests.integration.workspace.helpers import settle

    await settle(harness)


async def test_features_and_patterns_show_their_runs_and_looks_as_the_study_record_counts(
    harness: Harness,
):
    bodies: list[str] = []
    async with harness.client() as client:
        s, ws, base = await _prepared(harness, client)
        run = await jobs_of(harness.app.state).run(
            harness.app.state,
            UUID(ws["id"]),
            lambda r: r.append(
                Run(
                    command="python -c 'print(df.groupby(\"city\").size())'",
                    image="logos-sandbox:test",
                    status="ok",
                    output={"n": 3},
                    sequence=r.count(Run),
                    based_on=[service.latest(r).id],
                )
            ),
            Actor("agent", None, "assistant:test"),
        )
        sess = await agent_session(client, s, ws["id"])
        await _say(
            harness,
            client,
            s,
            ws,
            sess,
            function_call(
                "data_propose_feature",
                {"kind": "ratio", "name": "income_per_year", "columns": ["income", "age"],
                 "reason": "thu nhập theo tuổi"},
                call_id="f1",
            ),
            function_call(
                "data_add_pattern",
                {"description": "ba thành phố có cỡ khác nhau", "run_id": run.id,
                 "columns": ["city"], "size": 388, "question": "Thành phố có liên quan gì?"},
                call_id="p1",
            ),
            function_call(
                "data_add_pattern",
                {"description": "không có lần chạy", "run_id": "", "columns": ["city"],
                 "size": 1},
                call_id="p2",
            ),
        )  # fmt: skip
        features = await client.get(f"{base}/features")
        patterns = await client.get(f"{base}/patterns")
        bodies += [features.text, patterns.text]

    rows = await records(harness, ws["id"])
    done = _finished(rows)
    assert done["f1"]["status"] == "ran" and done["p1"]["status"] == "ran"
    assert done["p2"]["status"] == "refused"
    runs, looks = _count(rows, "data.run"), _count(rows, "data.look")
    assert runs == 1 and looks > 0
    (feature,) = features.json()["data"]
    assert feature["label"] == "cục bộ" and feature["formula"] == "income / age"
    assert feature["claim_label"] == "khám phá, chưa hiệu chỉnh" and feature["after_outcome"]
    assert feature["attempts"] == {"runs": runs, "looks": looks}
    (pattern,) = patterns.json()["data"]
    assert pattern["run"] == run.id and pattern["attempts"] == {"runs": runs, "looks": looks}
    assert pattern["question"] == "Thành phố có liên quan gì?"
    assert pattern["question_label"] == "sinh ra sau khi nhìn"
    kinds = {(r.object_kind, r.status) for r in rows if r.object_kind}
    assert {("data.feature", "proposed"), ("data.pattern", "committed")} <= kinds
    assert all(RAW_VALUE not in body for body in bodies)
    assert all(RAW_VALUE not in str(r.payload) for r in rows)


@pytest.mark.parametrize("mode", MODES)
async def test_a_label_encoding_waits_for_the_seal_then_looks_once_and_always_asks(
    harness: Harness, mode
):
    async with harness.client() as client:
        s, ws, base = await _prepared(harness, client, sealed=False)
        sess = await agent_session(client, s, ws["id"], mode=mode)
        early = function_call(
            "data_propose_outcome_feature",
            {"name": "city_rate", "column": "city", "reason": "mức của thành phố"},
            call_id="e1",
        )
        await _say(harness, client, s, ws, sess, early)
        before_seal = await records(harness, ws["id"])
        assert _finished(before_seal)["e1"]["status"] == "refused"
        assert any(r.kind == "rule.seal_blocked" for r in before_seal)
        assert "seal" in _received(s, "e1")
        assert not any(r.object_kind == "data.feature" for r in before_seal)

        await _job(
            harness,
            client,
            base,
            await client.post(
                f"{base}/seal", json={"method": "tail_by_order", "fraction": 0.2}, headers=s.headers
            ),
        )
        looks = _count(await records(harness, ws["id"]), "data.look")
        late = function_call(
            "data_propose_outcome_feature",
            {"name": "city_rate", "column": "city", "reason": "mức của thành phố"},
            call_id="l1",
        )
        await _say(harness, client, s, ws, sess, late)
        rows = await records(harness, ws["id"])
        assert _finished(rows)["l1"]["status"] == "ran"
        assert _count(rows, "data.look") == looks + 1
        (feature,) = (await client.get(f"{base}/features")).json()["data"]
        assert feature["label"] == "học từ outcome" and feature["learned_from"] == "exploration"
        sealed = next(r for r in rows if r.object_kind == "data.seal").payload["data"]
        assert feature["rows_digest"] == sealed["exploration_digest"]

        asked = function_call("data_approve_feature", {"feature_id": feature["id"]}, call_id="a1")
        await _say(harness, client, s, ws, sess, asked)
        waiting = await records(harness, ws["id"])
        assert any(r.kind == "approval.requested" and r.payload["call_id"] == "a1" for r in waiting)
        await _approve(harness, client, s, ws, sess, "a1", mode)
        (approved,) = (await client.get(f"{base}/features")).json()["data"]

    rows = await records(harness, ws["id"])
    assert approved["state"] == "approved"
    folds = [
        r.payload["data"]
        for r in rows
        if r.object_kind == "data.constraint" and r.payload["data"]["kind"] == "learn_in_fold"
    ]
    assert folds and folds[-1]["value"]["feature"] == "city_rate"
    life = [r for r in rows if r.object_kind == "data.feature"]
    assert [r.status for r in life] == ["proposed", "approved"]
    assert len({r.object_id for r in life}) == 1
    assert all(RAW_VALUE not in str(r.payload) for r in rows)


async def test_changing_a_column_that_exists_from_the_outcome_is_refused_as_a_cleaning_step(
    harness: Harness,
):
    async with harness.client() as client:
        s, ws, _base = await _prepared(harness, client)
        looks = _count(await records(harness, ws["id"]), "data.look")
        sess = await agent_session(client, s, ws["id"], mode="auto")
        await _say(
            harness,
            client,
            s,
            ws,
            sess,
            function_call(
                "data_propose_outcome_feature",
                {"name": "income", "column": "city", "reason": "thay thu nhập"},
                call_id="x1",
            ),
        )
    rows = await records(harness, ws["id"])
    assert _finished(rows)["x1"]["status"] == "refused"
    assert "đây là bước làm sạch" in _received(s, "x1")
    assert _count(rows, "data.look") == looks


@pytest.mark.parametrize("mode", MODES)
async def test_a_mean_fill_the_agent_proposes_learns_from_the_data_and_always_asks(
    harness: Harness, mode
):
    async with harness.client() as client:
        s, ws, base = await _prepared(harness, client)
        found = (await client.get(f"{base}/findings")).json()["data"]
        nines = next(f for f in found if f["kind"] == "end_code" and f["columns"] == ["pdays"])
        first = await client.post(
            f"{base}/steps",
            json={"kind": "to_missing", "columns": ["pdays"], "params": {"values": [999]},
                  "findings": [nines["id"]], "reason": "999 không là số ngày"},
            headers=s.headers,
        )  # fmt: skip
        assert first.status_code == 201, first.text
        await client.post(
            f"{base}/steps/{first.json()['data']['id']}/approve", json={}, headers=s.headers
        )
        sess = await agent_session(client, s, ws["id"], mode=mode)
        await _say(
            harness,
            client,
            s,
            ws,
            sess,
            function_call(
                "data_propose_step",
                {"kind": "fill_mean", "columns": ["pdays"], "reason": "điền chỗ thiếu",
                 "alternative": "giữ ô thiếu và thêm cờ", "why_not": "mô hình sau cần số"},
                call_id="s1",
            ),
        )  # fmt: skip
        assert _finished(await records(harness, ws["id"]))["s1"]["status"] == "ran"
        steps = (await client.get(f"{base}/steps")).json()["data"]
        fill = next(x for x in steps if x["kind"] == "fill_mean")
        assert "Phương án khác: giữ ô thiếu và thêm cờ" in fill["reason"]
        assert "Không chọn vì: mô hình sau cần số" in fill["reason"]
        asked = function_call("data_approve_step", {"step_id": fill["id"]}, call_id="a1")
        await _say(harness, client, s, ws, sess, asked)
        waiting = await records(harness, ws["id"])
        assert any(r.kind == "approval.requested" and r.payload["call_id"] == "a1" for r in waiting)
        await _approve(harness, client, s, ws, sess, "a1", mode)
        steps = (await client.get(f"{base}/steps")).json()["data"]

    fill = next(x for x in steps if x["kind"] == "fill_mean")
    assert fill["state"] == "approved" and fill["locality"]["label"] == "học từ dữ liệu"
    rows = await records(harness, ws["id"])
    assert any(
        r.object_kind == "data.constraint" and r.payload["data"]["kind"] == "learn_in_fold"
        for r in rows
    )


async def test_in_auto_mode_evidence_that_read_the_outcome_is_refused_and_rows_steps_ask(
    harness: Harness,
):
    async with harness.client() as client:
        s, ws, base = await _prepared(harness, client)
        rows = await records(harness, ws["id"])
        look = next(r for r in rows if r.object_kind == "data.look").payload["data"]["id"]
        sess = await agent_session(client, s, ws["id"], mode="auto")
        await _say(
            harness,
            client,
            s,
            ws,
            sess,
            function_call(
                "data_propose_step",
                {"kind": "to_missing", "columns": ["pdays"], "params_json": '{"values": [999]}',
                 "reason": "r", "alternative": "a", "why_not": "w", "findings": [look]},
                call_id="o1",
            ),
            function_call(
                "data_propose_step",
                {"kind": "drop_duplicates", "columns": [], "reason": "bản sao",
                 "alternative": "giữ bản sao", "why_not": "đếm hai lần"},
                call_id="r1",
            ),
        )  # fmt: skip
        assert _received(s, "o1").startswith("refused")
        assert "outcome" in _received(s, "o1")
        steps = (await client.get(f"{base}/steps")).json()["data"]
        rows_step = next(x for x in steps if x["kind"] == "drop_duplicates")
        assert rows_step["step_class"] == "rows"
        assert not any(x["kind"] == "to_missing" for x in steps)
        asked = function_call("data_approve_step", {"step_id": rows_step["id"]}, call_id="a1")
        await _say(harness, client, s, ws, sess, asked)
    rows = await records(harness, ws["id"])
    done = _finished(rows)
    assert done["o1"]["status"] == "refused" and done["r1"]["status"] == "ran"
    assert any(r.kind == "approval.requested" and r.payload["call_id"] == "a1" for r in rows)
    assert "a1" not in done  # waits for the researcher even in auto mode


async def test_the_multiverse_of_two_branches_for_999_reports_every_combination(
    harness: Harness,
):
    async with harness.client() as client:
        s, ws, base = await _prepared(harness, client, sealed=False)
        found = (await client.get(f"{base}/findings")).json()["data"]
        nines = next(f for f in found if f["kind"] == "end_code" and f["columns"] == ["pdays"])
        for name, kind, params in (
            ("missing", "to_missing", {"values": [999]}),
            ("never", "flag_value", {"value": 999, "flag": "never_contacted"}),
        ):
            made = await client.post(
                f"{base}/branches",
                json={"name": name, "reason": "999 có hai cách đọc", "finding": nines["id"]},
                headers=s.headers,
            )
            assert made.status_code == 201, made.text
            step = await client.post(
                f"{base}/steps",
                json={"kind": kind, "columns": ["pdays"], "params": params, "branch": name,
                      "findings": [nines["id"]], "reason": name},
                headers=s.headers,
            )  # fmt: skip
            assert step.status_code == 201, step.text
            approved = await client.post(
                f"{base}/steps/{step.json()['data']['id']}/approve", json={}, headers=s.headers
            )
            assert approved.status_code == 200, approved.text
        sess = await agent_session(client, s, ws["id"])
        await _say(harness, client, s, ws, sess, function_call("data_multiverse", {}, call_id="m1"))
    rows = await records(harness, ws["id"])
    assert _finished(rows)["m1"]["status"] == "ran"
    (made,) = [r.payload["data"] for r in rows if r.object_kind == "data.multiverse"]
    assert made["combinations"] == 3 and len(made["universes"]) == 3
    moved = {(x["number"], x.get("column")) for x in made["limitations"]}
    assert ("median", "pdays") in moved
    assert not any(r.object_kind == "data.look" for r in rows)  # never sealed, never read


async def test_the_critic_runs_on_another_model_and_its_events_say_so(harness: Harness):
    async with harness.client() as client:
        s, ws, _base = await _prepared(harness, client, critic=True)
        critic = ScriptedModel(
            [
                [function_call("data_findings", {}, call_id="c1")],
                [assistant_message("Cách đọc 999 có thể đổi kết luận.")],
            ]
        )
        critic.model = "critic-model"
        harness.app.state.workspace_models = lambda role: critic if role == Role.CRITIC else s.model
        sess = await agent_session(client, s, ws["id"])
        await _say(
            harness,
            client,
            s,
            ws,
            sess,
            function_call("critique", {"input": "xem lại 999"}, call_id="k1"),
        )
    rows = await records(harness, ws["id"])
    mine = [r for r in rows if (r.payload or {}).get("role") == "critic"]
    assert mine and {r.payload["model"] for r in mine} == {"critic-model"}
    assert {r.payload["model"] for r in rows if r.kind == "turn.started"} != {"critic-model"}
    assert any(r.kind == "critic.answered" for r in mine)
    assert _finished(rows)["c1"]["status"] == "ran"
    assert not any(r.kind == "rule.critic_unavailable" for r in rows)


async def test_with_no_critic_model_the_critic_does_not_run_and_the_limitation_is_recorded(
    harness: Harness,
):
    async with harness.client() as client:
        s, ws, _base = await _prepared(harness, client)
        sess = await agent_session(client, s, ws["id"])
        await _say(
            harness,
            client,
            s,
            ws,
            sess,
            function_call("critique", {"input": "xem lại 999"}, call_id="k1"),
        )
    rows = await records(harness, ws["id"])
    (unavailable,) = [r for r in rows if r.kind == "rule.critic_unavailable"]
    assert unavailable.payload["limitation"] == NOT_INDEPENDENT
    assert unavailable.payload["reason"] == "missing"
    assert not any((r.payload or {}).get("role") == "critic" for r in rows)
