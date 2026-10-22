"""The research case with the AI PI: the PI reads the chosen question (spec §19.1 rule 4), one
clarification round (rule 8), amendments of a settled case (rule 5), and the state the run shows
(case gaps, quality, the case version of each stage run)."""

from datetime import timedelta

import pytest
from logos_contract import PLATFORM_DATASET
from sqlalchemy import select

from management.audit.models import AuditEvent
from management.research.models import (
    PiConsultation,
    PiNote,
    ResearchRun,
    RunArtifact,
    StageRun,
)
from management.research.orchestrator import settle_migrated_cases
from management.research.pi import service as pi_service
from management.research.pi.context import pipeline_view
from tests.helpers.case_env import (
    CHARTER,
    PROFILE,
    PROPOSED,
    TEST_INTENT,
    accept,
    answer_charter,
    case_env,
    case_of,
    complete_stage,
    finish_stage,
    stage_row,
)
from tests.helpers.pi_env import blocking

PROBLEM = "Does the school explain exam scores?"
QUESTIONS = ["Which year group?", "Public data only?"]
ASKING = CHARTER | {"open_questions": QUESTIONS}


async def run_row(env) -> ResearchRun:
    async with env.harness.factory() as db:
        return await db.get(ResearchRun, env.run_id)


async def charter_rows(env) -> list[PiConsultation]:
    rows = [c for c in await env.consultations() if c.kind == "charter"]
    return sorted(rows, key=lambda c: c.created_at)


async def settled_run(env, **body):
    """A light run without a dataset, its charter endorsed: the case is settled and the first
    stage runs."""
    await env.start(
        problem=PROBLEM, intent=TEST_INTENT, dataset_version_id=None, domains=["ml"], **body
    )
    await answer_charter(env)
    assert (await env.endorse(env.pi.of_kind("charter")[-1])).status_code == 200


# --- Part A: the PI reads the chosen question -----------------------------------------------


async def test_exploring_a_dataset_starts_the_dataset_stage_before_any_charter(tmp_path):
    async with case_env(tmp_path) as env:
        run = await env.start()
        assert env.pi.of_kind("charter") == []  # there is no question to read yet
        assert run["current_stage"]["stage_key"] == "dataset"
        assert len(env.fakes["dataset"].requests) == 1
        assert run["case"]["status"] == "draft" and run["case"]["problem"] is None
        overview = (await env.client.get(env.url("/pi"))).json()["data"]
        assert overview["charter_status"] == "pending"
        # The researcher cannot write a charter for a question that is not chosen yet.
        early = await env.client.put(
            env.url("/pi/charter"), json={"charter": CHARTER}, headers=env.csrf()
        )
        assert early.status_code == 409
        assert early.json()["error"]["code"] == "CHARTER_WAITS_FOR_PROBLEM"


async def test_a_run_with_a_problem_still_asks_for_the_charter_first(tmp_path):
    async with case_env(tmp_path) as env:
        run = await env.start(problem=PROBLEM, intent=TEST_INTENT)
        (request,) = env.pi.of_kind("charter")
        assert request.case.problem.text == PROBLEM
        assert run["current_stage"] is None and env.fakes["dataset"].requests == []


async def test_accepting_the_dataset_stage_asks_for_the_charter_and_holds_the_next_stage(tmp_path):
    async with case_env(tmp_path) as env:
        await env.start()
        accepted = await finish_stage(env, "dataset")
        assert accepted.status_code == 200, accepted.text
        assert accepted.json()["data"]["next_stage_run_id"] is not None

        # The PI is asked about the chosen question, on a case that is still a draft.
        (request,) = env.pi.of_kind("charter")
        assert request.case.problem.model_dump() == {"text": PROPOSED, "source": "dataset_proposed"}
        assert request.case.status == "draft"
        assert env.fakes["hypothesis"].requests == []
        held = await stage_row(env, "hypothesis")
        assert held.status == "PENDING" and held.engine_run_id is None
        assert held.config_snapshot["awaits_charter"] is True
        case = await case_of(env)
        assert case["status"] == "draft" and case["problem"]["text"] == PROPOSED
        stage = await env.current()
        assert (stage["stage_key"], stage["status"], stage["case_version"]) == (
            "hypothesis",
            "PENDING",
            None,
        )

        # The charter settles: the case settles with it and the held stage starts, with the
        # accept decision's inputs.
        await answer_charter(env)
        assert (await env.endorse(request)).status_code == 200
        (sent,) = env.fakes["hypothesis"].requests
        settled = await case_of(env)
        assert (
            settled["status"] == "settled"
            and settled["charter"]["objectives"] == (CHARTER["objectives"])
        )
        assert sent.inputs.params["case"] == settled
        assert [(a.schema_id, a.primary) for a in sent.inputs.artifacts] == [
            (PROFILE, True),
            (PLATFORM_DATASET, False),
        ]
        assert sent.inputs.decisions.actor == "user"
        started = await stage_row(env, "hypothesis")
        assert started.id == held.id and started.status == "RUNNING"
        assert "awaits_charter" not in started.config_snapshot
        assert (await env.current())["case_version"] == settled["version"]
        assert (await run_row(env)).charter_status == "settled"


async def test_the_researcher_writes_the_charter_while_the_stage_waits(tmp_path):
    async with case_env(tmp_path) as env:
        await env.start()
        await finish_stage(env, "dataset")
        written = await env.client.put(
            env.url("/pi/charter"),
            json={"charter": CHARTER, "reason": "My reading"},
            headers=env.csrf(),
        )
        assert written.status_code == 200, written.text
        (sent,) = env.fakes["hypothesis"].requests
        assert sent.inputs.params["case"]["status"] == "settled"
        assert sent.inputs.params["case"]["charter"]["objectives"] == CHARTER["objectives"]
        assert (await charter_rows(env))[0].status == "overridden"


async def test_a_charter_posture_must_fit_the_intent(tmp_path):
    async with case_env(tmp_path) as env:
        await env.start()  # explore_dataset: a confirmatory posture does not fit
        await finish_stage(env, "dataset")
        refused = await env.client.put(
            env.url("/pi/charter"),
            json={"charter": CHARTER | {"risk_posture": "confirmatory"}},
            headers=env.csrf(),
        )
        assert refused.status_code == 422, refused.text
        assert refused.json()["error"]["code"] == "CHARTER_POSTURE_INVALID"
        assert env.fakes["hypothesis"].requests == []


async def _completed_explore_run(env):
    """An explore run accepted to the end: the case settled on the proposed question."""
    await env.start()
    await finish_stage(env, "dataset")
    await answer_charter(env)
    assert (await env.endorse(env.pi.of_kind("charter")[-1])).status_code == 200
    await finish_stage(env, "hypothesis")
    await finish_stage(env, "experiment_design")


async def test_a_dataset_stage_redone_with_another_question_amends_the_case(tmp_path):
    async with case_env(tmp_path) as env:
        await _completed_explore_run(env)
        before = await case_of(env)
        assert before["status"] == "settled" and before["problem"]["text"] == PROPOSED
        dataset = await stage_row(env, "dataset")
        sent = await env.client.post(
            env.url(f"/stages/{dataset.id}/send-back"),
            json={"target_stage_key": "dataset", "note": "Pick another question"},
            headers=env.csrf(),
        )
        assert sent.status_code == 200, sent.text
        # The redo is not told the proposed question as if the researcher had typed it.
        redo = env.fakes["dataset"].requests[-1]
        assert redo.inputs.params["case"]["problem"]["source"] == "dataset_proposed"

        other = "Does sleep raise exam scores?"
        env.fakes["dataset"].brief_objective = {"text": other, "source": "proposed"}
        assert (await finish_stage(env, "dataset")).status_code == 200
        case = await case_of(env)
        assert case["problem"] == {"text": other, "source": "dataset_proposed"}
        assert case["status"] == "settled" and case["version"] == before["version"] + 1
        (amendment,) = case["amendments"]
        assert amendment["fields"] == ["problem"] and "redone" in amendment["reason"]
        (event,) = await env.events("case.amended")
        assert event.actor == "system" and event.payload["version"] == amendment["version"]
        assert env.fakes["hypothesis"].requests[-1].inputs.params["case"] == case


async def test_a_dataset_stage_redone_with_the_same_question_changes_nothing(tmp_path):
    async with case_env(tmp_path) as env:
        await _completed_explore_run(env)
        before = await case_of(env)
        dataset = await stage_row(env, "dataset")
        sent = await env.client.post(
            env.url(f"/stages/{dataset.id}/send-back"),
            json={"target_stage_key": "dataset", "note": "Check the data again"},
            headers=env.csrf(),
        )
        assert sent.status_code == 200, sent.text
        assert (await finish_stage(env, "dataset")).status_code == 200
        assert await case_of(env) == before


async def test_the_sweep_settles_a_finished_run_migrated_after_its_dataset_stage(tmp_path):
    async with case_env(tmp_path) as env:
        await _completed_explore_run(env)
        async with env.harness.factory() as db:
            run = await db.get(ResearchRun, env.run_id)
            run.research_case = run.research_case | {
                "status": "draft",
                "problem": None,
                "version": 1,
                "charter": None,
            }
            run.charter_status = "none"
            await db.commit()
        await settle_migrated_cases(env.harness.app.state)
        case = await case_of(env)
        assert case["status"] == "settled" and case["version"] == 2
        assert case["problem"] == {"text": PROPOSED, "source": "dataset_proposed"}
        assert (await env.client.get(env.url())).json()["data"]["title"] == PROPOSED


async def test_a_run_migrated_after_its_dataset_stage_settles_when_the_next_stage_starts(
    tmp_path,
):
    async with case_env(tmp_path) as env:
        await env.start()
        await finish_stage(env, "dataset")
        await answer_charter(env)
        assert (await env.endorse(env.pi.of_kind("charter")[-1])).status_code == 200
        await complete_stage(env, "hypothesis")
        # What migration 20261022_0048 leaves for such a run: a draft case with no problem.
        async with env.harness.factory() as db:
            run = await db.get(ResearchRun, env.run_id)
            run.research_case = run.research_case | {
                "status": "draft",
                "problem": None,
                "version": 1,
                "charter": None,
            }
            run.charter_status = "none"
            await db.commit()
        hypothesis = await stage_row(env, "hypothesis")
        sent = await env.client.post(
            env.url(f"/stages/{hypothesis.id}/send-back"),
            json={"target_stage_key": "hypothesis", "note": "Once more"},
            headers=env.csrf(),
        )
        assert sent.status_code == 200, sent.text
        case = await case_of(env)
        assert case["status"] == "settled"
        assert case["problem"] == {"text": PROPOSED, "source": "dataset_proposed"}
        assert env.fakes["hypothesis"].requests[-1].inputs.params["case"] == case


async def test_the_pi_decision_in_auto_settles_the_case_and_starts_the_held_stage(tmp_path):
    async with case_env(tmp_path) as env:
        await env.start("auto")
        await finish_stage(env, "dataset")
        assert env.fakes["hypothesis"].requests == []
        await answer_charter(env)  # auto: the PI decides, nobody endorses
        (sent,) = env.fakes["hypothesis"].requests
        assert sent.inputs.params["case"]["status"] == "settled"
        assert sent.inputs.params["case"]["problem"]["text"] == PROPOSED


async def test_an_auto_charter_that_fails_twice_after_the_dataset_stage_is_skipped(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(pi_service, "CHARTER_RETRY_DELAY", timedelta(0))
    async with case_env(tmp_path) as env:
        await env.start("auto")
        stage_run_id = await complete_stage(env, "dataset")
        env.pi.unreachable = True
        assert (await accept(env, "dataset", stage_run_id)).status_code == 200
        assert [c.status for c in await charter_rows(env)] == ["failed"]
        assert env.fakes["hypothesis"].requests == []
        await pi_service.sweep(env.harness.app.state)  # the retry fails as well
        assert [c.status for c in await charter_rows(env)] == ["failed", "failed"]
        await pi_service.sweep(env.harness.app.state)  # no third try: the charter is skipped
        run = await run_row(env)
        assert run.charter_status == "skipped"
        assert run.research_case["status"] == "settled" and run.research_case["charter"] is None
        assert run.research_case["problem"]["text"] == PROPOSED
        (sent,) = env.fakes["hypothesis"].requests
        assert sent.inputs.params["case"] == run.research_case
        assert len(await env.events("pi.charter_skipped")) == 1


async def test_a_failed_charter_in_light_is_retried_by_the_researcher(tmp_path):
    async with case_env(tmp_path) as env:
        await env.start()
        stage_run_id = await complete_stage(env, "dataset")
        env.pi.unreachable = True
        assert (await accept(env, "dataset", stage_run_id)).status_code == 200
        (failed,) = await charter_rows(env)
        assert failed.status == "failed"
        assert "pi_failed" in [
            e.payload.get("reason") for e in await env.events("attention.required")
        ]
        held = await stage_row(env, "hypothesis")
        assert held.status == "PENDING"
        env.pi.unreachable = False
        retry = await env.client.post(
            env.url(f"/pi/consultations/{failed.id}/retry"), headers=env.csrf()
        )
        assert retry.status_code == 200, retry.text
        request = env.pi.of_kind("charter")[-1]
        await answer_charter(env, request=request)
        assert (await env.endorse(request)).status_code == 200
        assert len(env.fakes["hypothesis"].requests) == 1
        assert (await stage_row(env, "hypothesis")).id == held.id


async def test_stopping_the_run_while_the_stage_waits_can_be_recovered_with_a_rerun(tmp_path):
    async with case_env(tmp_path) as env:
        await env.start()
        await finish_stage(env, "dataset")
        (first,) = env.pi.of_kind("charter")
        held = await stage_row(env, "hypothesis")
        stopped = await env.client.post(env.url("/stop"), headers=env.csrf())
        assert stopped.status_code == 200, stopped.text
        assert (await stage_row(env, "hypothesis")).status == "STOPPED"
        assert (await charter_rows(env))[0].status == "overridden"  # the stop closed the question
        await answer_charter(env, request=first)  # too late: nothing changes
        assert (await charter_rows(env))[0].status == "overridden"
        assert env.fakes["hypothesis"].requests == []

        rerun = await env.client.post(
            env.url(f"/stages/{held.id}/rerun"), json={}, headers=env.csrf()
        )
        assert rerun.status_code == 200, rerun.text
        again = await stage_row(env, "hypothesis")
        assert again.id != held.id and again.status == "PENDING"
        assert again.config_snapshot["awaits_charter"] is True
        assert len(env.pi.of_kind("charter")) == 2  # the PI is asked again
        second = env.pi.of_kind("charter")[-1]
        await answer_charter(env, request=second)
        assert (await env.endorse(second)).status_code == 200
        (sent,) = env.fakes["hypothesis"].requests
        assert sent.inputs.params["case"]["status"] == "settled"
        assert (await stage_row(env, "hypothesis")).id == again.id


# --- Part B: one clarification round -------------------------------------------------------


async def test_answers_are_stored_and_the_pi_writes_the_charter_once_more(tmp_path):
    async with case_env(tmp_path) as env:
        await env.start(problem=PROBLEM, intent=TEST_INTENT)
        first = await answer_charter(env, ASKING)
        version = (await case_of(env))["version"]
        answered = await env.endorse(
            first, answers=[{"question": QUESTIONS[0], "answer": "Year 9 only"}]
        )
        assert answered.status_code == 200, answered.text
        data = answered.json()["data"]
        assert data["status"] == "endorsed"
        assert data["next_consultation_id"] == env.pi.of_kind("charter")[-1].consultation_id

        case = await case_of(env)
        assert case["clarifications"] == [{"question": QUESTIONS[0], "answer": "Year 9 only"}]
        assert case["version"] == version + 1 and case["status"] == "draft"
        assert (await run_row(env)).charter_status == "pending"
        assert env.fakes["dataset"].requests == []  # the first stage waits for the final charter
        (event,) = await env.events("pi.charter_questions_answered")
        assert event.payload["unanswered"] == [QUESTIONS[1]] and event.payload["answered"] == 1

        # The PI sees the answers and writes the charter again; it asks again, and is not heard.
        assert len(env.pi.of_kind("charter")) == 2
        second = env.pi.of_kind("charter")[-1]
        assert second.case.clarifications[0].answer == "Year 9 only"
        await answer_charter(env, ASKING | {"open_questions": ["One more thing?"]}, request=second)
        (_, row) = await charter_rows(env)
        assert row.status == "awaiting_researcher"
        assert row.result["decision"]["charter"]["open_questions"] == []
        (dropped,) = await env.events("pi.charter_questions_dropped")
        assert dropped.payload["reason"] == "clarification_round_used"
        assert dropped.payload["questions"] == ["One more thing?"]

        # No second round: answers to a charter without questions are refused; endorsing settles.
        refused = await env.endorse(
            second, answers=[{"question": "One more thing?", "answer": "x"}]
        )
        assert refused.status_code == 422
        assert refused.json()["error"]["code"] == "CLARIFICATION_NOT_ASKED"
        assert (await env.endorse(second)).status_code == 200
        assert len(env.pi.of_kind("charter")) == 2
        final = await case_of(env)
        assert final["charter"]["open_questions"] == []
        assert final["clarifications"] == case["clarifications"]
        assert len(env.fakes["dataset"].requests) == 1
        assert env.fakes["dataset"].requests[0].inputs.params["case"]["clarifications"]


async def test_endorsing_without_answers_settles_the_charter_as_it_is(tmp_path):
    async with case_env(tmp_path) as env:
        await env.start(problem=PROBLEM, intent=TEST_INTENT)
        request = await answer_charter(env, ASKING)
        assert (await env.endorse(request)).status_code == 200
        case = await case_of(env)
        assert case["status"] == "draft"  # a dataset run: the dataset stage settles it
        assert case["charter"]["open_questions"] == QUESTIONS and case["clarifications"] == []
        (event,) = await env.events("pi.charter_questions_unanswered")
        assert event.payload["questions"] == QUESTIONS
        assert len(env.pi.of_kind("charter")) == 1
        assert len(env.fakes["dataset"].requests) == 1


async def test_an_answer_to_a_question_the_pi_did_not_ask_is_refused(tmp_path):
    async with case_env(tmp_path) as env:
        await env.start(problem=PROBLEM, intent=TEST_INTENT)
        request = await answer_charter(env, ASKING)
        refused = await env.endorse(
            request, answers=[{"question": "Anything else?", "answer": "x"}]
        )
        assert refused.status_code == 422
        assert refused.json()["error"]["code"] == "CLARIFICATION_UNKNOWN_QUESTION"
        (row,) = await charter_rows(env)
        assert row.status == "awaiting_researcher"
        assert (await case_of(env))["clarifications"] == []


async def test_auto_turns_a_charters_questions_into_unasked_assumptions(tmp_path):
    async with case_env(tmp_path) as env:
        await env.start("auto", problem=PROBLEM, intent=TEST_INTENT)
        await answer_charter(env, ASKING | {"assumptions": ["Scores are comparable"]})
        case = await case_of(env)
        assert case["charter"]["open_questions"] == []
        assert case["charter"]["assumptions"] == [
            "Scores are comparable",
            "Unasked: Which year group?",
            "Unasked: Public data only?",
        ]
        (event,) = await env.events("pi.charter_questions_dropped")
        assert event.payload["reason"] == "auto_never_asks"
        assert len(env.fakes["dataset"].requests) == 1


# --- Part C: amendments --------------------------------------------------------------------


async def amend(env, changes, reason="The lab changed the scope"):
    return await env.post("/case/amendments", changes=changes, reason=reason)


async def test_an_amendment_changes_the_case_and_the_next_stage_gets_it(tmp_path):
    async with case_env(tmp_path) as env:
        await settled_run(env)
        before = await case_of(env)
        assert before["status"] == "settled" and before["version"] == 2
        (first,) = env.fakes["hypothesis"].requests
        stage = await stage_row(env, "hypothesis")

        response = await amend(
            env,
            {
                "context": "Only year 9 pupils matter now.",
                "constraints": ["Public data only"],
                "success_criteria": ["An effect of 5 points"],
                "domains": ["Health"],
            },
        )
        assert response.status_code == 200, response.text
        case = await case_of(env)
        assert case["version"] == 3
        assert case["context"] == "Only year 9 pupils matter now."
        assert case["constraints"] == ["Public data only"] and case["domains"] == ["Health"]
        assert case["charter"]["success_criteria"] == ["An effect of 5 points"]
        assert case["charter"]["objectives"] == before["charter"]["objectives"]
        assert case["charter"]["profile"]["domain"] == "health"  # the case's domain, not the PI's
        (amendment,) = case["amendments"]
        assert amendment["version"] == 3 and amendment["reason"] == "The lab changed the scope"
        assert amendment["fields"] == ["context", "constraints", "success_criteria", "domains"]
        assert response.json()["data"]["case"] == case

        # A running stage is not restarted and keeps the case it started on.
        assert len(env.fakes["hypothesis"].requests) == 1
        assert first.inputs.params["case"]["version"] == 2
        assert (await stage_row(env, "hypothesis")).id == stage.id
        (event,) = await env.events("case.amended")
        assert event.payload["version"] == 3 and event.actor == "user"
        async with env.harness.factory() as db:
            audit = await db.scalar(
                select(AuditEvent).where(AuditEvent.action == "run.case_amended")
            )
            notes = list(
                await db.scalars(select(PiNote).where(PiNote.research_run_id == env.run_id))
            )
        assert audit.details["fields"] == amendment["fields"]
        assert any("amended the research case (v3)" in n.text for n in notes)

        # The next stage to start gets the new case; the stage list says which version each ran on.
        await finish_stage(env, "hypothesis")
        (sent,) = env.fakes["experiment_design"].requests
        assert sent.inputs.params["case"] == case
        stages = (await env.client.get(env.url("/stages"))).json()["data"]
        assert [(s["stage_key"], s["case_version"]) for s in stages] == [
            ("hypothesis", 2),
            ("experiment_design", 3),
        ]
        # The PI sees the same, so its Critic can tell a stage ran on an earlier case.
        async with env.harness.factory() as db:
            run = await db.get(ResearchRun, env.run_id)
            views = await pipeline_view(db, env.harness.app.state, run)
        assert [(v.stage_key, v.case_version) for v in views] == [
            ("hypothesis", 2),
            ("experiment_design", 3),
        ]


async def test_an_amendment_can_change_the_problem_and_the_intent(tmp_path):
    async with case_env(tmp_path) as env:
        await settled_run(env)
        new = "Does class size explain exam scores?"
        intent = {"kind": "explain", "text": "Decide where to put the extra teachers"}
        response = await amend(env, {"problem": new, "intent": intent})
        assert response.status_code == 200, response.text
        case = await case_of(env)
        assert case["problem"] == {"text": new, "source": "researcher"}
        assert case["intent"] == intent


@pytest.mark.parametrize(
    "changes",
    [
        {"dataset_version_id": "00000000-0000-0000-0000-000000000001"},
        {"status": "draft"},
        {"version": 9},
        {"amendments": []},
        {"clarifications": []},
        {"topic": "the old field"},
        {"problem": "short"},
        {"intent": {"kind": "guess", "text": "x" * 20}},
        {"constraints": ["  "]},
        {"objectives": []},
        {"risk_posture": "confirmatory", "intent": {"kind": "explain", "text": "x" * 20}},
        {},
    ],
)
async def test_an_invalid_amendment_is_refused_and_changes_nothing(tmp_path, changes):
    async with case_env(tmp_path) as env:
        await settled_run(env)
        before = await case_of(env)
        response = await amend(env, changes)
        assert response.status_code == 422, response.text
        assert response.json()["error"]["code"] == "CASE_AMENDMENT_INVALID"
        assert await case_of(env) == before
        assert await env.events("case.amended") == []


async def test_an_amendment_needs_a_real_reason_and_a_real_change(tmp_path):
    async with case_env(tmp_path) as env:
        await settled_run(env)
        short = await amend(env, {"context": "More background here"}, reason="because")
        assert short.status_code == 422
        assert short.json()["error"]["code"] == "CASE_AMENDMENT_INVALID"
        assert "12 characters" in short.json()["message"]
        same = await amend(env, {"domains": ["ml"]})
        assert same.status_code == 422
        assert same.json()["error"]["code"] == "CASE_AMENDMENT_INVALID"
        assert "Nothing changed" in same.json()["message"]
        assert (await case_of(env))["version"] == 2


async def test_only_a_settled_case_of_an_active_run_can_be_amended(tmp_path):
    async with case_env(tmp_path) as env:
        await env.start()  # explore_dataset: the case is a draft
        draft = await amend(env, {"context": "More background here"})
        assert draft.status_code == 409
        assert draft.json()["error"]["code"] == "CASE_NOT_SETTLED"
        await env.client.post(env.url("/stop"), headers=env.csrf())

    async with case_env(tmp_path / "second") as env:
        await settled_run(env)
        await env.client.post(env.url("/stop"), headers=env.csrf())
        finished = await amend(env, {"context": "More background here"})
        assert finished.status_code == 409
        assert finished.json()["error"]["code"] == "RUN_FINISHED"


async def test_the_charter_route_points_to_the_amendments_of_a_settled_case(tmp_path):
    async with case_env(tmp_path) as env:
        await settled_run(env)
        response = await env.client.put(
            env.url("/pi/charter"), json={"charter": CHARTER}, headers=env.csrf()
        )
        assert response.status_code == 409
        assert response.json()["error"]["code"] == "CASE_SETTLED"
        assert "POST .../case/amendments" in response.json()["message"]


# --- Part D: visible state -----------------------------------------------------------------


async def test_the_run_lists_the_optional_parts_of_the_case_that_are_empty(tmp_path):
    async with case_env(tmp_path) as env:
        run = await env.start(problem=PROBLEM, intent=TEST_INTENT, domains=[])
        assert run["case_gaps"] == ["context", "constraints", "references", "domains"]
    async with case_env(tmp_path / "full") as env:
        run = await env.start(
            problem=PROBLEM,
            intent=TEST_INTENT,
            context="Background",
            constraints=["Public data only"],
            references=[{"citation": "A paper"}],
            domains=["ml"],
        )
        assert run["case_gaps"] == []
        fetched = (await env.client.get(env.url())).json()["data"]
        assert fetched["case_gaps"] == []
        listed = (await env.client.get(f"/api/v1/projects/{env.project['id']}/runs")).json()
        assert listed["data"][0]["case_gaps"] == [] and listed["data"][0]["quality"] is None


async def test_quality_counts_the_open_findings_and_obligations_of_accepted_stages(tmp_path):
    async with case_env(tmp_path) as env:
        await env.start(problem=PROBLEM, intent=TEST_INTENT)
        await answer_charter(env)
        assert (await env.endorse(env.pi.of_kind("charter")[-1])).status_code == 200
        fresh = (await env.client.get(env.url())).json()["data"]["quality"]
        assert fresh == {"blocking": 0, "major": 0, "minor": 0, "obligations_open": 0}

        accepted = await finish_stage(env, "dataset", findings=blocking("item:H1"))
        assert accepted.status_code == 200, accepted.text
        async with env.harness.factory() as db:
            run = await db.get(ResearchRun, env.run_id)
            run.obligations = [
                {
                    "obligation_id": "R1",
                    "source_stage_key": "dataset",
                    "text": "Check the sampling",
                    "target_stage_key": "hypothesis",
                    "status": "open",
                },
                {
                    "obligation_id": "R2",
                    "source_stage_key": "dataset",
                    "text": "Check the weights",
                    "target_stage_key": "hypothesis",
                    "status": "controlled",
                },
            ]
            await db.commit()
        data = (await env.client.get(env.url())).json()["data"]
        assert data["quality"] == {"blocking": 1, "major": 0, "minor": 0, "obligations_open": 1}
        stages = (await env.client.get(env.url("/stages"))).json()["data"]
        by_key = {s["stage_key"]: s for s in stages}
        assert by_key["dataset"]["quality"] == {
            "blocking": 1,
            "major": 0,
            "minor": 0,
            "obligations_open": 0,
        }
        assert by_key["hypothesis"]["quality"] is None  # running: no review to look at yet

        # A review that cannot be read is unknown, never zero.
        async with env.harness.factory() as db:
            review = await db.scalar(select(StageRun).where(StageRun.stage_key == "dataset"))
            artifact = await db.scalar(
                select(RunArtifact).where(
                    RunArtifact.stage_run_id == review.id,
                    RunArtifact.schema_id == "review.findings/v1",
                )
            )
        await env.harness.app.state.file_store.delete(artifact.storage_key)
        data = (await env.client.get(env.url())).json()["data"]
        assert data["quality"] == {
            "blocking": None,
            "major": None,
            "minor": None,
            "obligations_open": 1,
        }
        stages = (await env.client.get(env.url("/stages"))).json()["data"]
        dataset = next(s for s in stages if s["stage_key"] == "dataset")
        assert dataset["quality"]["blocking"] is None


async def test_the_current_stage_says_which_case_version_it_ran_on(tmp_path):
    async with case_env(tmp_path) as env:
        await settled_run(env)
        case = await case_of(env)
        run = (await env.client.get(env.url())).json()["data"]
        assert run["current_stage"]["case_version"] == case["version"] == 2
        stages = (await env.client.get(env.url("/stages"))).json()["data"]
        assert stages[0]["case_version"] == 2
