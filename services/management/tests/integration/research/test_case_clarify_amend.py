"""The research case with the AI PI: the PI reads the chosen question, one
clarification round, amendments of a settled case, and the state the run shows
(case gaps, quality, the case version of each stage run)."""


import pytest
from sqlalchemy import select

from management.audit.models import AuditEvent
from management.research.models import (
    PiConsultation,
    PiNote,
    ResearchRun,
)
from management.research.pi.context import pipeline_view
from tests.helpers.case_env import (
    CHARTER,
    TEST_INTENT,
    answer_charter,
    case_env,
    case_of,
    finish_stage,
    stage_row,
)

PROBLEM = "Does the school explain exam scores?"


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


# --- Part B: one clarification round -------------------------------------------------------


# --- Part C: amendments --------------------------------------------------------------------


async def amend(env, changes, reason="The lab changed the scope"):
    return await env.post("/case/amendments", changes=changes, reason=reason)


async def test_an_amendment_changes_the_case_and_the_next_stage_gets_it(tmp_path):
    async with case_env(tmp_path) as env:
        await settled_run(env)
        before = await case_of(env)
        assert before["status"] == "settled" and before["version"] == 2
        (first,) = env.fakes["dataset"].requests
        stage = await stage_row(env, "dataset")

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
        assert len(env.fakes["dataset"].requests) == 1
        assert first.inputs.params["case"]["version"] == 2
        assert (await stage_row(env, "dataset")).id == stage.id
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
        await finish_stage(env, "dataset")
        (sent,) = env.fakes["hypothesis"].requests
        assert sent.inputs.params["case"] == case
        stages = (await env.client.get(env.url("/stages"))).json()["data"]
        assert [(s["stage_key"], s["case_version"]) for s in stages] == [
            ("dataset", 2),
            ("hypothesis", 3),
        ]
        # The PI sees the same, so it can tell a stage ran on an earlier case.
        async with env.harness.factory() as db:
            run = await db.get(ResearchRun, env.run_id)
            views = await pipeline_view(db, env.harness.app.state, run)
        assert [(v.stage_key, v.case_version) for v in views] == [
            ("dataset", 2),
            ("hypothesis", 3),
            ("experiment_design", None),  # not started yet
        ]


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


# --- Part D: visible state -----------------------------------------------------------------
