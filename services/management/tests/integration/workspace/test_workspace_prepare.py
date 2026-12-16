"""Data preparation in a data Workspace, through the agent's tools and the read routes: features
are labelled by how they learn and show their runs and looks, one learnt from the outcome waits
for the seal and looks once, a pattern needs its run, a cleaning step's evidence never read the
outcome. The model is scripted; no route, record or event holds a raw value."""

from uuid import UUID

import pytest
from agents.testing import assistant_message, function_call
from logos_agent import Role
from logos_data.objects import Run

from management.workspace.data import service
from management.workspace.data.jobs import jobs_of
from management.workspace.record import Actor
from tests.helpers.datasets import upload_dataset
from tests.helpers.harness import Harness
from tests.integration.workspace.helpers import (
    RAW_VALUE,
    add_step,
    agent_session,
    approve_step,
    at_phase,
    intake_of,
    open_data,
    records,
    study,
    turn,
    workspace,
)
from tests.integration.workspace.test_workspace_data import _job, table

MODES = ["guided", "together", "auto"]


async def _prepared(harness, client, *, sealed=True, critic=False, content=None):
    s = await study(harness, client)
    harness.app.state.workspace_toolkits = None  # the platform's own tools
    if not critic:
        harness.app.state.workspace_models = lambda role: None if role == Role.CRITIC else s.model
    ws = await workspace(client, s)
    base = f"{s.base}/{ws['id']}/data"
    uploaded = await upload_dataset(
        client, s.session, s.project["id"], content=content or table(), filename="bank.csv"
    )
    version_id = await intake_of(client, s, uploaded.json()["data"])
    await open_data(client, s, ws, version_id, outcome="y")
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
        await at_phase(harness, ws["id"], "treat")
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
        )  # fmt: skip
        # the feature is the treatment's work, the patterns the exploration's
        await at_phase(harness, ws["id"], "explore")
        await _say(
            harness,
            client,
            s,
            ws,
            sess,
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
    assert feature["label"] == "row by row" and feature["formula"] == "income / age"
    assert feature["claim_label"] == "exploratory, not corrected" and feature["after_outcome"]
    assert feature["attempts"] == {"runs": runs, "looks": looks}
    (pattern,) = patterns.json()["data"]
    assert pattern["run"] == run.id and pattern["attempts"] == {"runs": runs, "looks": looks}
    assert pattern["question"] == "Thành phố có liên quan gì?"
    assert pattern["question_label"] == "raised after looking"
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
        await at_phase(harness, ws["id"], "treat")
        sess = await agent_session(client, s, ws["id"], mode=mode)
        early = function_call(
            "data_propose_outcome_feature",
            {"name": "city_rate", "column": "city", "reason": "mức của thành phố"},
            call_id="e1",
        )
        await _say(harness, client, s, ws, sess, early)
        before_seal = await records(harness, ws["id"])
        # a feature learnt from the outcome is built on the exploration rows: it needs the seal,
        # and the refusal says what to do next (a mere look at the outcome would have run)
        assert _finished(before_seal)["e1"]["status"] == "refused"
        assert "data_seal" in _received(s, "e1") and "data_load_outcome" in _received(s, "e1")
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
        assert feature["label"] == "learns from the outcome"
        assert feature["learned_from"] == "exploration"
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
        await at_phase(harness, ws["id"], "treat")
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
    assert "that is a cleaning step" in _received(s, "x1")
    assert _count(rows, "data.look") == looks


@pytest.mark.parametrize("mode", MODES)
async def test_a_mean_fill_the_agent_proposes_learns_from_the_data_and_always_asks(
    harness: Harness, mode
):
    async with harness.client() as client:
        s, ws, base = await _prepared(harness, client)
        await at_phase(harness, ws["id"], "treat")
        found = (await client.get(f"{base}/findings")).json()["data"]
        nines = next(f for f in found if f["kind"] == "end_code" and f["columns"] == ["pdays"])
        first = await add_step(
            harness, client, s, ws, kind="to_missing", columns=["pdays"],
            params={"values": [999], "reason": "not_applicable"},
            findings=[nines["id"]], reason="999 không là số ngày",
        )  # fmt: skip
        assert first.status_code == 201, first.text
        step_id = first.json()["data"]["steps"][-1]["id"]
        approved = await approve_step(harness, client, s, ws, step_id)
        assert approved.status_code == 200, approved.text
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
        assert "Alternative: giữ ô thiếu và thêm cờ" in fill["reason"]
        assert "Not chosen because: mô hình sau cần số" in fill["reason"]
        # it learns from the data: never in layer 2, handed on to the fold, binding
        assert fill["state"] == "in_fold" and fill["locality"]["label"] == "learns from the data"

    rows = await records(harness, ws["id"])
    folds = [
        r.payload["data"]
        for r in rows
        if r.object_kind == "data.constraint" and r.payload["data"]["kind"] == "learn_in_fold"
    ]
    assert folds and folds[-1]["value"]["binding"] is True


async def test_in_auto_mode_evidence_that_read_the_outcome_is_refused_and_rows_steps_ask(
    harness: Harness,
):
    lines = table().splitlines(keepends=True)
    doubled = b"".join([*lines, lines[1]])  # one row twice: dropping it changes the table
    async with harness.client() as client:
        s, ws, base = await _prepared(harness, client, content=doubled)
        await at_phase(harness, ws["id"], "treat")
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
                {"kind": "to_missing", "columns": ["pdays"],
                 "params_json": '{"values": [999], "reason": "not_applicable"}',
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


@pytest.mark.parametrize("mode", ["together", "auto"])
async def test_outside_guided_mode_the_agent_approves_a_change_of_values_on_evidence_only(
    harness: Harness, mode
):
    """The agent approves a change of values that cites a run itself and the step says so; one
    that cites nothing rests on an assumption and waits for the researcher, its basis kept."""
    async with harness.client() as client:
        s, ws, base = await _prepared(harness, client)
        await at_phase(harness, ws["id"], "treat")

        def add(r):
            return r.append(
                Run(command="python3 -c 'codes'", image="logos-sandbox:test", status="ok",
                    output={"pdays_999": {"n": 340}}, reads_outcome=False,
                    sequence=r.count(Run), based_on=[service.latest(r).id])
            )  # fmt: skip

        run = await jobs_of(harness.app.state).run(
            harness.app.state, UUID(ws["id"]), add, Actor("agent", None, "assistant:test")
        )
        sess = await agent_session(client, s, ws["id"], mode=mode)
        await _say(harness, client, s, ws, sess, function_call("data_propose_step", {
            "kind": "to_missing", "columns": ["pdays"],
            "params_json": '{"values": [999], "reason": "not_applicable"}', "evidence": [run.id],
            "reason": "999 là mã chưa liên lạc", "alternative": "flag_value",
            "why_not": "không cần cờ"}, call_id="p1"))  # fmt: skip
        await _say(harness, client, s, ws, sess, function_call("data_propose_step", {
            "kind": "to_missing", "columns": ["city"],
            "params_json": '{"values": ["unknown"], "reason": "unknown"}',
            "reason": "unknown có lẽ là thiếu", "alternative": "giữ như một nhóm",
            "why_not": "không phải thành phố"}, call_id="p2"))  # fmt: skip
        steps = (await client.get(f"{base}/steps")).json()["data"]
        nines = next(x for x in steps if x["columns"] == ["pdays"])
        unknown = next(x for x in steps if x["columns"] == ["city"])
        assert nines["basis"] == "evidence" and nines["evidence"] == [run.id]
        assert unknown["basis"] == "assumption" and unknown["evidence"] == []
        await _say(
            harness, client, s, ws, sess,
            function_call("data_approve_step", {"step_id": nines["id"]}, call_id="a1"),
            function_call("data_approve_step", {"step_id": unknown["id"]}, call_id="a2"),
        )  # fmt: skip
        steps = {x["id"]: x for x in (await client.get(f"{base}/steps")).json()["data"]}
        rows = await records(harness, ws["id"])
    done = _finished(rows)
    assert done["a1"]["status"] == "ran" and "a2" not in done
    asked = [r.payload["call_id"] for r in rows if r.kind == "approval.requested"]
    assert asked == ["a2"]
    assert steps[nines["id"]]["state"] == "approved"
    assert steps[nines["id"]]["approved_by"] == "agent"
    # the agent reviewed it, not the researcher who never saw it
    assert steps[nines["id"]]["reviewer"].startswith("agent:")
    assert steps[unknown["id"]]["state"] == "proposed"
    assert steps[unknown["id"]]["basis"] == "assumption"


async def test_a_changed_step_makes_stale_only_what_rests_on_its_columns(harness: Harness):
    """Approving a step on pdays makes the pattern on pdays stale; the one on city stands."""
    async with harness.client() as client:
        s, ws, base = await _prepared(harness, client)
        await at_phase(harness, ws["id"], "treat")
        actor = Actor("agent", None, "assistant:test")

        def explore(r):
            run = r.append(
                Run(command="python3 -c 'groups'", image="logos-sandbox:test", status="ok",
                    output={"n": 3}, reads_outcome=False, sequence=r.count(Run),
                    based_on=[service.latest(r).id])
            )  # fmt: skip
            on = {
                column: service.add_pattern(
                    r, "agent:assistant", description=f"groups of {column}", run=run.id,
                    columns=[column], size=3,
                )["id"]
                for column in ("pdays", "city")
            }  # fmt: skip
            return on

        made = await jobs_of(harness.app.state).run(
            harness.app.state, UUID(ws["id"]), explore, actor
        )
        step = await add_step(
            harness, client, s, ws, kind="to_missing", columns=["pdays"],
            params={"values": [999], "reason": "not_applicable"}, reason="999 là mã",
        )  # fmt: skip
        assert step.status_code == 201, step.text
        step_id = step.json()["data"]["steps"][-1]["id"]
        assert (await approve_step(harness, client, s, ws, step_id)).status_code == 200
        rows = await records(harness, ws["id"])
    stale = {r.object_id for r in rows if r.kind == "object.stale"}
    from management.workspace.record import object_id

    assert object_id(made["pdays"], UUID(ws["id"])) in stale
    assert object_id(made["city"], UUID(ws["id"])) not in stale
