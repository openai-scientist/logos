"""Decision rights of the researcher on the data agent: a question is answered by choosing, never
by typing, and nobody hands it to the system; the outcome chart follows a concrete prediction the
researcher chose; a Workspace opened with no outcome goes on. Questions still wait for the
researcher and steps are still approved by the researcher."""


from agents.testing import function_call

from management.workspace.data.agent import question_problem
from tests.helpers.datasets import upload_dataset
from tests.helpers.harness import Harness
from tests.integration.workspace.helpers import (
    agent_session,
    at_phase,
    intake_of,
    open_data,
    records,
    settle,
    study,
    turn,
    workspace,
)
from tests.integration.workspace.test_workspace_data import _job, table
from tests.integration.workspace.test_workspace_prepare import (
    _approve,
    _finished,
    _prepared,
    _received,
    _say,
)


def question(kind="fact", labels=("a bank's calls", "a survey"), **more) -> dict:
    return {
        "question": "Where does this data come from?",
        "kind": kind,
        "context": {"seen": "the file name", "refs": []},
        "options": [
            {"label": label, "consequence": f"{label} is assumed", "recommended": i == 0}
            for i, label in enumerate(labels)
        ],
        "explanation": "only you know the source",
        "scope": [],
        "blocks": [],
        **more,
    }


# ---- no question asks to type -----------------------------------------------------------------


def test_a_fact_needs_concrete_options_and_the_recommended_one_never_asks_to_type():
    assert question_problem(question()) is None
    assert "needs_options" in question_problem(question(labels=("only one",)))
    assert "needs_options" in question_problem({**question(), "options": []})
    two = question()
    two["options"][1]["recommended"] = True
    assert "needs_options" in question_problem(two)
    typing = question(labels=("Tôi sẽ nêu dự đoán", "a survey"))
    assert "recommended_is_typing" in question_problem(typing)
    other = question(labels=("a survey", "Other"))
    assert question_problem(other) is None  # Other may be listed, never recommended
    again = question(labels=("Other", "a survey"))
    assert "recommended_is_typing" in question_problem(again)


# ---- nobody hands a question to the system ----------------------------------------------------


async def test_a_question_is_never_handed_to_the_system(harness: Harness):
    ask = question("value", ("apply every step", "apply none"), question="Apply the steps?")
    async with harness.client() as client:
        s, ws, _ = await _prepared(harness, client)
        sess = await agent_session(client, s, ws["id"])
        s.model.extend([[function_call("ask_researcher", ask, call_id="q")]])
        await turn(harness, client, s, ws["id"], sess["id"])
        url = f"{s.base}/{ws['id']}/sessions/{sess['id']}/approvals"
        refused = await client.post(
            url,
            json={"decisions": [{"call_id": "q", "approve": True, "response": "delegate"}]},
            headers=s.headers,
        )
        assert refused.status_code == 422, refused.text


# ---- the outcome chart follows a chosen prediction ---------------------------------------------


async def test_choosing_a_concrete_prediction_draws_the_outcome_chart_with_it(harness: Harness):
    async with harness.client() as client:
        s, ws, base = await _prepared(harness, client)
        sess = await agent_session(client, s, ws["id"])
        guess = {
            **question("value", ("pdays, age", "no column")),
            "question": "Which columns do you expect to relate to y?",
        }
        s.model.extend([
            [function_call("ask_researcher", guess, call_id="q1")],
            [function_call("data_outcome_chart",
                           {"prediction": "pdays, age", "expected": ["pdays", "age"]},
                           call_id="o1")],
        ])  # fmt: skip
        await _say(harness, client, s, ws, sess)
        url = f"{s.base}/{ws['id']}/sessions/{sess['id']}/approvals"
        done = await client.post(
            url,
            json={"decisions": [{"call_id": "q1", "approve": True, "response": "choose",
                                 "answer": "pdays, age"}]},
            headers=s.headers,
        )  # fmt: skip
        assert done.status_code == 202, done.text
        await settle(harness)
        rows = await records(harness, ws["id"])
    assert _finished(rows)["o1"]["status"] == "ran", _received(s, "o1")
    charts = [r.payload["data"] for r in rows if r.object_kind == "data.chart"
              and "look" in r.payload["data"]]  # fmt: skip
    assert len(charts) == 1
    assert charts[0]["spec"]["usermeta"]["logos"]["prediction"]


# ---- no outcome from the start -----------------------------------------------------------------


async def test_a_workspace_opened_with_no_outcome_checks_explores_and_asks_for_the_outcome(
    harness: Harness,
):
    async with harness.client() as client:
        s = await study(harness, client)
        harness.app.state.workspace_toolkits = None
        ws = await workspace(client, s)
        base = f"{s.base}/{ws['id']}/data"
        up = await upload_dataset(
            client, s.session, s.project["id"], content=table(), filename="bank.csv"
        )
        version = await intake_of(client, s, up.json()["data"])
        revision = await open_data(client, s, ws, version, outcome=None, purpose="explore")
        assert revision["outcome"] is None
        checked = await _job(harness, client, base, await client.post(
            f"{base}/checks", json={"dataset_version_id": version}, headers=s.headers))  # fmt: skip
        assert checked["findings"] > 0
        story = await _job(harness, client, base,
                           await client.post(f"{base}/eda", headers=s.headers))  # fmt: skip
        assert story
        sess = await agent_session(client, s, ws["id"], mode="auto")
        await _say(
            harness,
            client,
            s,
            ws,
            sess,
            function_call(
                "data_seal", {"method": "tail_by_order", "fraction": 0.2}, call_id="seal"
            ),
        )
        await _approve(harness, client, s, ws, sess, "seal", "auto")
        await at_phase(harness, ws["id"], "treat")
        await _say(
            harness, client, s, ws, sess,
            function_call("data_findings", {}, call_id="f1"),
            function_call("data_propose_feature", {"kind": "ratio", "name": "income_per_age",
                          "columns": ["income", "age"], "reason": "thu nhập theo tuổi"},
                          call_id="ft"),
            function_call("data_outcome_chart", {"prediction": "pdays"}, call_id="o1"),
        )  # fmt: skip
        rows = await records(harness, ws["id"])
        finished = _finished(rows)
        for call in ("seal", "f1", "ft"):
            assert finished[call]["status"] == "ran", (call, _received(s, call))
        assert "ask the researcher which column" in _received(s, "o1")
