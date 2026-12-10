"""A question Workspace through the API: it reads the project's data Workspace, a person
proposes and chooses a question, the handoff waits for that choice, going back needs a reason,
and nothing is written to the data Workspace."""

import json

from agents.testing import ScriptedModel, assistant_message, function_call
from logos_agent import Role

from tests.helpers.datasets import upload_dataset
from tests.helpers.harness import Harness
from tests.integration.workspace.helpers import intake_of, open_data, records, study, workspace
from tests.integration.workspace.test_workspace_data import _job, table


async def test_a_question_is_proposed_chosen_and_handed_on(harness: Harness):
    async with harness.client() as client:
        s = await study(harness, client)
        data = await workspace(client, s)
        ws = await workspace(client, s, kind="question", name="Câu hỏi")
        base = f"{s.base}/{ws['id']}/question"

        progress = (await client.get(f"{base}/progress")).json()["data"]
        assert [p["key"] for p in progress["phases"]][0] == "frame"
        assert progress["data"]["workspace_id"] == data["id"]

        refused = await client.get(f"{base}/handoff")
        assert refused.status_code == 422, refused.text

        proposed = await client.post(
            f"{base}/questions",
            json={"text": "What share of clients subscribe?", "kind": "describe",
                  "family": "describe", "sources": ["purpose"]},
            headers=s.headers,
        )  # fmt: skip
        assert proposed.status_code == 201, proposed.text
        question = proposed.json()["data"]
        assert question["ceiling"] == "describe"

        chosen = await client.post(
            f"{base}/questions/{question['id']}/choose",
            json={"reason": "the goal of the study"},
            headers=s.headers,
        )
        assert chosen.status_code == 201, chosen.text
        assert chosen.json()["data"]["main"] is True

        blocked = await client.get(f"{base}/handoff")
        assert blocked.status_code == 422
        latest = (await client.get(f"{base}/progress")).json()["data"]
        binding = next(p for p in latest["phases"] if p["key"] == "handoff")[
            "output"
        ]["purpose_fit_binding"]
        aligned = await client.post(
            f"{base}/decisions",
            json={"stop": "purpose_fit", "subject": chosen.json()["data"]["id"],
                  "choice": "aligned", "response": "answer", "sources": ["purpose"],
                  "expected_review": binding},
            headers=s.headers,
        )  # fmt: skip
        assert aligned.status_code == 201, aligned.text

        handed = await client.get(f"{base}/handoff")
        assert handed.status_code == 200, handed.text
        assert handed.json()["data"]["question"]["text"] == "What share of clients subscribe?"

        preview = await client.get(f"{base}/phase/preview", params={"to": "literature"})
        assert preview.status_code == 200, preview.text
        carried = preview.json()["data"]["carried"]
        forward = await client.post(
            f"{base}/phase", json={"to": "literature", "summary": "framed"}, headers=s.headers
        )
        assert forward.status_code == 201, forward.text
        assert forward.json()["data"]["carried"] == carried
        progress = (await client.get(f"{base}/progress")).json()["data"]
        assert progress["current"] == "literature"
        assert progress["summaries"][-1]["text"] == "framed"
        frame_snapshot = progress["summaries"][-1]["output"]
        assert set(frame_snapshot["trail"]) == {"proposed", "user_did", "output"}
        json.dumps(frame_snapshot, allow_nan=False)
        assert progress["questions"][0]["sources_shown"][0]["kind"] == "purpose"
        shown = next(p for p in progress["phases"] if p["key"] == "question")["output"]
        assert shown["questions"][0]["sources"][0]["label"]
        assert progress["summaries"][-1]["output"]["purpose"]["use"]
        assert progress["limitations"] == carried
        handed = await client.get(f"{base}/handoff")
        assert handed.json()["data"]["limitations"] == carried
        back = await client.post(
            f"{base}/phase", json={"to": "frame", "summary": "back"}, headers=s.headers
        )
        assert back.status_code == 422, back.text
        back = await client.post(
            f"{base}/phase",
            json={"to": "frame", "summary": "Revisit framing", "reason": "Review the purpose"},
            headers=s.headers,
        )
        assert back.status_code == 201, back.text
        after_back = (await client.get(f"{base}/progress")).json()["data"]
        assert after_back["current"] == "frame"
        prior_frame = next(
            summary for summary in after_back["summaries"] if summary["phase"] == "frame"
        )
        assert prior_frame["output"] == frame_snapshot

    kinds = [r.object_kind for r in await records(harness, ws["id"]) if r.object_kind]
    assert "question.question" in kinds and "question.decision" in kinds
    assert not any(
        (r.object_kind or "").startswith("question.") for r in await records(harness, data["id"])
    )


async def test_a_question_route_refuses_a_data_workspace(harness: Harness):
    async with harness.client() as client:
        s = await study(harness, client)
        data = await workspace(client, s)
        answer = await client.get(f"{s.base}/{data['id']}/question/progress")
        assert answer.status_code == 409, answer.text


async def test_selection_records_only_supplied_rejection_reasons_and_fit_stales(harness: Harness):
    async with harness.client() as client:
        s = await study(harness, client)
        ws = await workspace(client, s, kind="question", name="Câu hỏi")
        base = f"{s.base}/{ws['id']}/question"

        async def propose(text):
            made = await client.post(
                f"{base}/questions",
                json={"text": text, "kind": "describe", "family": "describe",
                      "sources": ["purpose"]}, headers=s.headers,
            )  # fmt: skip
            assert made.status_code == 201, made.text
            return made.json()["data"]

        a = await propose("How many joined?")
        b = await propose("How many returned?")
        invalid = await client.post(
            f"{base}/questions/{a['id']}/choose",
            json={"reason": "Useful", "rejection_reasons": {"no-such-question": "Too broad"}},
            headers=s.headers,
        )
        assert invalid.status_code == 422
        chosen = await client.post(
            f"{base}/questions/{a['id']}/choose",
            json={"reason": "Useful", "own_reason": "Answers the budget decision",
                  "rejection_reasons": {b["id"]: "Wrong population"}},
            headers=s.headers,
        )
        assert chosen.status_code == 201, chosen.text
        a = chosen.json()["data"]
        progress = (await client.get(f"{base}/progress")).json()["data"]
        question_phase = next(p for p in progress["phases"] if p["key"] == "question")
        shown = {q["text"]: q for q in question_phase["output"]["questions"]}
        assert shown["How many joined?"]["selection_reason"] == "Answers the budget decision"
        assert shown["How many returned?"]["rejection_reason"] == "Wrong population"
        binding = next(p for p in progress["phases"] if p["key"] == "handoff")[
            "output"
        ]["purpose_fit_binding"]
        fit = await client.post(
            f"{base}/decisions",
            json={"stop": "purpose_fit", "subject": a["id"], "choice": "aligned",
                  "response": "answer", "sources": ["purpose"],
                  "expected_review": binding}, headers=s.headers,
        )
        assert fit.status_code == 201, fit.text
        handoff = await client.get(f"{base}/handoff")
        assert handoff.status_code == 200, handoff.text
        changed = await client.post(
            f"{base}/purpose", json={"use": "Decide a different service"}, headers=s.headers
        )
        assert changed.status_code == 201, changed.text
        progress = (await client.get(f"{base}/progress")).json()["data"]
        handoff_phase = next(p for p in progress["phases"] if p["key"] == "handoff")
        assert {e["key"]: e["met"] for e in handoff_phase["exit"]}["purpose_fit"] is False
        stale = await client.post(
            f"{base}/decisions",
            json={"stop": "purpose_fit", "subject": a["id"], "choice": "aligned",
                  "response": "answer", "sources": ["purpose"],
                  "expected_review": binding}, headers=s.headers,
        )
        assert stale.status_code == 422
        assert (await client.get(f"{base}/handoff")).status_code == 422


async def test_question_selection_reason_follows_lineage_and_not_the_current_main(harness: Harness):
    async with harness.client() as client:
        s = await study(harness, client)
        ws = await workspace(client, s, kind="question", name="Câu hỏi")
        base = f"{s.base}/{ws['id']}/question"

        async def propose(text):
            response = await client.post(
                f"{base}/questions",
                json={
                    "text": text,
                    "kind": "describe",
                    "family": "describe",
                    "sources": ["purpose"],
                },
                headers=s.headers,
            )
            assert response.status_code == 201, response.text
            return response.json()["data"]

        async def choose(question_id, reason):
            response = await client.post(
                f"{base}/questions/{question_id}/choose",
                json={"reason": reason, "own_reason": reason},
                headers=s.headers,
            )
            assert response.status_code == 201, response.text
            return response.json()["data"]

        async def questions():
            progress = (await client.get(f"{base}/progress")).json()["data"]
            question_phase = next(p for p in progress["phases"] if p["key"] == "question")
            return question_phase["output"]["questions"]

        a = await propose("How many people joined this service?")
        a = await choose(a["id"], "This matches the goal.")
        selected_a = next(q for q in await questions() if q["id"] == a["id"])
        assert selected_a["main"] and selected_a["chosen_by"]
        assert selected_a["selection_reason"] == "This matches the goal."
        assert selected_a["sources"][0]["ref"] == "purpose"

        edited = await client.patch(
            f"{base}/questions/{a['id']}",
            json={"why_it_matters": "This detail explains who is counted."},
            headers=s.headers,
        )
        assert edited.status_code == 201, edited.text
        a = edited.json()["data"]
        selected_a = next(q for q in await questions() if q["id"] == a["id"])
        assert selected_a["main"] is True
        assert selected_a["selection_reason"] == "This matches the goal."

        b = await propose("How often do people join this service?")
        b = await choose(b["id"], "Frequency is the useful comparison.")
        current = await questions()
        unselected_a = next(q for q in current if q["id"] != b["id"])
        selected_b = next(q for q in current if q["id"] == b["id"])
        assert unselected_a["main"] is False and unselected_a["selection_reason"] is None
        assert selected_b["main"] is True
        assert selected_b["selection_reason"] == "Frequency is the useful comparison."

        a = await choose(unselected_a["id"], "Return to the original goal.")
        current = await questions()
        selected_a = next(q for q in current if q["id"] == a["id"])
        unselected_b = next(q for q in current if q["id"] != a["id"])
        assert (
            selected_a["main"] and selected_a["selection_reason"] == "Return to the original goal."
        )
        assert unselected_b["main"] is False and unselected_b["selection_reason"] is None

        changed = await client.patch(
            f"{base}/questions/{a['id']}",
            json={"text": "How many new people joined this service?"},
            headers=s.headers,
        )
        assert changed.status_code == 201, changed.text
        changed_q = next(
            q for q in await questions() if q["text"] == changed.json()["data"]["text"]
        )
        assert changed_q["main"] is False
        assert changed_q["chosen_by"] is None and changed_q["selection_reason"] is None


async def test_a_question_names_only_columns_of_the_data_version(harness: Harness):
    async with harness.client() as client:
        s = await study(harness, client)
        data = await workspace(client, s)
        uploaded = await upload_dataset(
            client, s.session, s.project["id"], content=table(), filename="bank.csv"
        )
        assert uploaded.status_code == 201, uploaded.text
        version_id = await intake_of(client, s, uploaded.json()["data"])
        await open_data(client, s, data, version_id, outcome="y")
        await _job(
            harness,
            client,
            f"{s.base}/{data['id']}/data",
            await client.post(
                f"{s.base}/{data['id']}/data/checks",
                json={"dataset_version_id": version_id, "outcome": "y", "positive": "yes"},
                headers=s.headers,
            ),
        )
        ws = await workspace(client, s, kind="question", name="Câu hỏi")
        base = f"{s.base}/{ws['id']}/question"

        progress = (await client.get(f"{base}/progress")).json()["data"]
        assert progress["data"]["version"] is not None

        answer = await client.post(
            f"{base}/questions",
            json={"text": "How old are clients?", "kind": "describe", "family": "describe",
                  "targets": {"target": ["no_such_column"]}},
            headers=s.headers,
        )  # fmt: skip
        assert answer.status_code == 422, answer.text
        assert "no_such_column" in answer.text


async def test_the_question_stage_reads_the_data_as_the_manager_approved_it(harness: Harness):
    async with harness.client() as client:
        s = await study(harness, client)
        data = await workspace(client, s)
        ws = await workspace(client, s, kind="question")  # sent while the data stage was empty
        uploaded = await upload_dataset(
            client, s.session, s.project["id"], content=table(), filename="bank.csv"
        )
        version_id = await intake_of(client, s, uploaded.json()["data"])
        await open_data(client, s, data, version_id, outcome="y")
        await _job(
            harness,
            client,
            f"{s.base}/{data['id']}/data",
            await client.post(
                f"{s.base}/{data['id']}/data/checks",
                json={"dataset_version_id": version_id, "outcome": "y", "positive": "yes"},
                headers=s.headers,
            ),
        )
        kinds = {r.object_kind for r in await records(harness, data["id"]) if r.object_kind}
        assert "data.datasetversion" in kinds  # the data stage moved on

        progress = (await client.get(f"{s.base}/{ws['id']}/question/progress")).json()["data"]
        assert progress["data"]["version"] is None  # what came after the handoff is not read


async def _checked_data(harness, client, s) -> dict:
    """A data Workspace whose checks ran on the bank table: a data version with its columns."""
    data = await workspace(client, s)
    uploaded = await upload_dataset(
        client, s.session, s.project["id"], content=table(), filename="bank.csv"
    )
    version_id = await intake_of(client, s, uploaded.json()["data"])
    await open_data(client, s, data, version_id, outcome="y")
    await _job(
        harness,
        client,
        f"{s.base}/{data['id']}/data",
        await client.post(
            f"{s.base}/{data['id']}/data/checks",
            json={"dataset_version_id": version_id, "outcome": "y", "positive": "yes"},
            headers=s.headers,
        ),
    )
    return data


async def test_an_effect_question_goes_through_every_phase_to_its_handoff(harness: Harness):
    async with harness.client() as client:
        s = await study(harness, client)
        await _checked_data(harness, client, s)
        ws = await workspace(client, s, kind="question", name="Câu hỏi")
        base = f"{s.base}/{ws['id']}/question"

        async def post(path, body=None, status=201):
            answer = await client.post(f"{base}{path}", json=body or {}, headers=s.headers)
            assert answer.status_code == status, answer.text
            return answer.json().get("data")

        async def phase(key):
            got = (await client.get(f"{base}/progress")).json()["data"]["phases"]
            return next(p for p in got if p["key"] == key)

        def decide(stop, choice, known=True):
            return post(
                "/decisions",
                {"stop": stop, "subject": "study", "choice": choice, "known": known},
            )

        effect = {
            "text": "Does an earlier contact raise subscription?",
            "kind": "effect",
            "family": "effect",
            "targets": {"exposure": ["pdays"], "outcome": ["y"]},
        }
        # the domain is not confirmed: only describe, explore or structure questions
        refused = await post("/questions", effect, status=422)
        assert refused is None
        await post("/purpose", {"use": "decide where to call", "if_a": "call", "if_b": "Call"})
        frame = await phase("frame")
        assert frame["warnings"] and frame["purpose"]["same_action"] is True
        await post(
            "/purpose",
            {"use": "decide where to call", "if_a": "call recent clients", "if_b": "call all"},
        )
        assert (await phase("frame"))["warnings"] == []
        await decide("sensitive", "", known=False)  # Tôi không biết: the checklist is asked
        assert {e["key"]: e["met"] for e in (await phase("frame"))["exit"]}["ethics"] is False
        for key in ("purpose", "identify"):
            await post(
                "/decisions",
                {"stop": "ethics", "subject": key, "choice": "no personal identifiers"},
            )
        await decide("domain", "a bank's phone campaign for term deposits")
        assert (await phase("frame"))["state"] == "done"

        question = await post("/questions", effect)
        # the data stage's clean version is not verified: ready for exploration only
        assert question["ceiling"] == "explore"
        assert any("exploration" in r for r in question["ceiling_reasons"])
        progress = (await client.get(f"{base}/progress")).json()["data"]["data"]
        assert progress["readiness"] == "exploration" and progress["domain_known"]

        threats = (await phase("threats"))["exit"]
        assert {e["key"]: e["met"] for e in threats} == {
            "named": False, "sketched": False, "reviewed": False
        }  # fmt: skip
        question = await post(
            f"/questions/{question['id']}/threats",
            {"threats": ["age confounds both"], "rivals": ["seasonality"]},
        )
        await post("/decisions", {"stop": "rivals", "subject": question["id"],
                                   "choice": "approve", "response": "answer"})
        assert {e["key"]: e["met"] for e in (await phase("threats"))["exit"]}[
            "reviewed"
        ] is False  # legacy response has no version binding
        assert (await phase("threats"))["state"] != "done"  # an effect question draws its graph
        arrows = [{"cause": "pdays", "effect": "y"}, {"cause": "age", "effect": "pdays"},
                  {"cause": "age", "effect": "y"}]  # fmt: skip
        await post(f"/questions/{question['id']}/sketch", {"edges": arrows[:2] + [
            {"cause": "y", "effect": "age"}]}, status=422)  # fmt: skip
        await post(f"/questions/{question['id']}/sketch", {"edges": arrows})
        threat_binding = next(
            q["review_binding"] for q in (await phase("threats"))["output"]["questions"]
            if q["id"] == question["id"]
        )
        await post("/decisions", {"stop": "rivals", "subject": question["id"],
                                   "choice": "approve", "response": "answer",
                                   "expected_review": threat_binding})
        threats = await phase("threats")
        assert threats["state"] == "done" and len(threats["unsourced"][question["id"]]) == 3
        await post(f"/questions/{question['id']}/sketch", {"edges": arrows[:2]})
        await post("/decisions", {"stop": "rivals", "subject": question["id"],
                                   "choice": "approve", "response": "answer",
                                   "expected_review": threat_binding}, status=422)
        assert (await phase("threats"))["state"] != "done"
        # with no expected_review the answer binds to the versions current now, and counts
        await post("/decisions", {"stop": "rivals", "subject": question["id"],
                                   "choice": "approve", "response": "answer"})
        assert (await phase("threats"))["state"] == "done"
        current_binding = next(
            q["review_binding"] for q in (await phase("threats"))["output"]["questions"]
            if q["id"] == question["id"]
        )
        await post("/decisions", {"stop": "rivals", "subject": question["id"],
                                   "choice": "approve", "response": "answer",
                                   "expected_review": current_binding})

        body = {
            "question_id": question["id"],
            "form": "effect",
            "statement": "A recent contact raises subscription.",
            "reasoning": [
                "Recent contact is the exposure.",
                "The campaign context implies a temporary response.",
            ],
            "prediction": "> 0",
            "columns": {"exposure": ["pdays"], "outcome": ["y"]},
        }
        await post("/protocol", {"include": ["phone campaigns"], "exclude": ["no outcome"]})
        read = await post(
            "/sources",
            {
                "criterion": "phone campaigns",
                "title": "Recency in phone campaigns",
                "text": "Clients contacted recently subscribe more often than others.",
                "quote": "contacted recently subscribe more often",
                "reason": "same kind of campaign",
            },
        )
        assert read["quote_checked"] is True
        literature = await phase("literature")
        assert literature["prisma"]["included"] == 1 and literature["unappraised"] == [read["id"]]
        await post(
            "/appraisals",
            {"card": read["id"], "design": "observational", "risk_of_bias": "some concerns",
             "applies": "partly", "why": "another bank"},
        )  # fmt: skip
        assert {e["key"]: e["met"] for e in (await phase("literature"))["exit"]} == {
            "protocol": True, "screened": True, "quotes": True, "appraised": True
        }  # fmt: skip
        chain = {"theory": "Recency", "theory_grounds": [read["id"]], "mechanism": "memory"}
        await post("/hypotheses", {**body, "refuted_if": "mine", "chain": chain}, status=422)
        hypothesis = await post("/hypotheses", {**body, "chain": chain})
        assert hypothesis["refuted_if"].startswith("The claim is wrong if the association of pdays")
        assert hypothesis["zone"] == [None, 0.0]
        assert hypothesis["look"] in ("before", "after")
        hypothesis_phase = await phase("hypotheses")
        assert hypothesis_phase["state"] == "done"
        assert hypothesis_phase["output"]["hypotheses"][0]["reasoning"] == body["reasoning"]

        critique = await post("/critique")
        assert critique["state"] == "not_independent"  # the critic is the assistant's model
        check = await phase("check")
        assert {e["key"]: e["met"] for e in check["exit"]}["critique"] is True
        # nobody said at the data stage whether pdays is known before the outcome
        items = {i["key"]: i["met"] for i in check["feasibility"][question["id"]]}
        assert items["time:pdays"] is None and items["columns"] is True
        # the checks ran with y as the outcome: none of its checks waits to run
        assert "outcome_checks" not in items and question["id"] in check["data_issues"]
        assert {e["key"]: e["met"] for e in check["exit"]}["feasible"] is False

        await post("/handoff", status=422)  # nobody chose yet
        chosen = await post(f"/questions/{question['id']}/choose", {"reason": "the goal"})
        fit_binding = (await phase("handoff"))["output"]["purpose_fit_binding"]
        await post("/decisions", {"stop": "purpose_fit", "subject": chosen["id"],
                                   "choice": "aligned", "response": "answer",
                                   "sources": ["purpose"], "expected_review": fit_binding})
        threat_binding = next(
            q["review_binding"] for q in (await phase("threats"))["output"]["questions"]
            if q["id"] == chosen["id"]
        )
        await post("/decisions", {"stop": "rivals", "subject": chosen["id"],
                                   "choice": "approve", "response": "answer",
                                   "expected_review": threat_binding})
        # choosing makes a new version: the critique is stale until it runs again
        assert (await phase("check"))["critique"] == "stale"
        await post("/critique")
        for key in ("harm", "overreach"):  # asked now that there is a question
            await post("/decisions", {"stop": "ethics", "subject": key, "choice": "no"})
        await post("/handoff", status=409)  # same-model critique cannot certify a handoff
        independent = ScriptedModel([
            [function_call("question_critic_read", {}, call_id="read")],
            [assistant_message("independent review")],
        ])
        independent.model = "separate-critic"
        harness.app.state.workspace_models = lambda role: (
            independent if role == Role.CRITIC else s.model
        )
        handed = await post("/handoff")
        critic_input = json.dumps(independent.calls[1].input, ensure_ascii=False)
        assert "sketches" in critic_input and "pdays" in critic_input
        assert "withheld:" not in critic_input
        assert (await phase("check"))["critique_ready"] is True
        assert handed["document"]["question"]["id"] == chosen["id"]
        assert len(handed["document"]["hypotheses"]) == 1
        assert handed["document"]["question"]["feasibility"]
        assert len(handed["document"]["question"]["dag"]) == 2
        assert handed["document"]["purpose"]["if_b"] == "call all"
        assert handed["document"]["hypotheses"][0]["confirm_on"] in (
            "the same rows",
            "unseen rows",
            "new data or a replication",
        )
        assert (await phase("handoff"))["state"] == "done"

        edited = await client.patch(
            f"{base}/questions/{chosen['id']}",
            json={"text": "Does a recent contact raise subscription?"},
            headers=s.headers,
        )
        assert edited.status_code == 201, edited.text
        assert edited.json()["data"]["chosen_by"] is None  # a change of meaning loses the choice
        assert (await phase("handoff"))["state"] != "done"


async def test_a_stop_is_handed_on_as_a_valid_result(harness: Harness):
    async with harness.client() as client:
        s = await study(harness, client)
        await _checked_data(harness, client, s)
        ws = await workspace(client, s, kind="question", name="Câu hỏi")
        base = f"{s.base}/{ws['id']}/question"
        assert (await client.post(f"{base}/handoff", json={}, headers=s.headers)).status_code == 422
        stop = await client.post(
            f"{base}/stop",
            json={"why": "no column says whether a client was called", "needs": ["call log"]},
            headers=s.headers,
        )
        assert stop.status_code == 201, stop.text
        handed = await client.post(f"{base}/handoff", json={}, headers=s.headers)
        assert handed.status_code == 201, handed.text
        document = handed.json()["data"]["document"]
        assert document["outcome"] == "stopped" and document["stopped"]["needs"] == ["call log"]
        phases = (await client.get(f"{base}/progress")).json()["data"]["phases"]
        assert next(p for p in phases if p["key"] == "handoff")["state"] == "done"
