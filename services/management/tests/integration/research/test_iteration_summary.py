import pytest
from logos_contract import REVISION_RESPONSE, ReviewFindings, RevisionResponse
from sqlalchemy import select

from management.research.models import RunEvent, StageRun
from management.research.orchestrator import advice_from_summary
from tests.fakes.engines import engine_overrides, install_fake_engines, seed_models
from tests.helpers.harness import open_harness
from tests.helpers.identity import login, mutation_headers
from tests.helpers.projects import PROJECTS, create_project

ZERO = {"blocking": 0, "major": 0, "minor": 0}


@pytest.fixture
async def api(tmp_path):
    async with open_harness(tmp_path, **engine_overrides()) as harness:
        fakes = install_fake_engines(harness)
        for fake in fakes.values():
            fake.scripted()
        async with harness.client() as client:
            session = await login(harness, client, uid="owner", email="owner@example.com")
            project = await create_project(client, session)
            await seed_models(harness, session["user"]["id"])
            yield harness, client, session, project, fakes


def csrf(session):
    return mutation_headers(session["csrf_token"])


def run_url(project, run, tail=""):
    return f"{PROJECTS}/{project['id']}/runs/{run['id']}{tail}"


async def current(client, project, run):
    return (await client.get(run_url(project, run))).json()["data"]["current_stage"]


async def approve(client, session, project, run):
    stage = await current(client, project, run)
    base = run_url(project, run, f"/stages/{stage['stage_run_id']}")
    gate = stage["open_gate"]["gate_id"]
    response = await client.post(
        f"{base}/gates/{gate}", json={"action": "approve"}, headers=csrf(session)
    )
    assert response.status_code == 200, response.text
    return stage, base


async def refined_experiment_design(client, session, project, fake):
    """Experiment design completed once, then revised with 2 researcher findings. The fake does
    not run on by itself, so the test plays the revising engine."""
    created = await client.post(
        f"{PROJECTS}/{project['id']}/runs",
        json={
            "problem": "Compare two retrieval methods",
            "intent": {"kind": "compare", "text": "Choose a retrieval method to use"},
            "domains": ["ml"],
            "interaction_mode": "light",
        },
        headers=csrf(session),
    )
    run = created.json()["data"]
    stage, base = await approve(client, session, project, run)
    accepted = await client.post(
        f"{base}/accept", json={"selection": {"hypothesis_ids": ["H1"]}}, headers=csrf(session)
    )
    assert accepted.status_code == 200, accepted.text
    _, base = await approve(client, session, project, run)
    fake._scripted = False  # noqa: SLF001 - the test plays the engine from here
    sent = await client.post(
        f"{base}/send-back",
        json={
            "target_stage_key": "experiment_design",
            "findings": [
                {"locator": "section:controls", "issue": "No control"},
                {"locator": "section:metrics", "issue": "Wrong metric"},
            ],
        },
        headers=csrf(session),
    )
    assert sent.status_code == 200, sent.text
    return run, list(fake.states)[-1]


def review(findings, round=1):
    return ReviewFindings(
        round=round,
        reviewed_artifact_id="x",
        reviewer_model="review",
        findings=findings,
        passed=not any(f["severity"] == "blocking" for f in findings),
    )


def finding(finding_id, severity, **fields):
    return {
        "finding_id": finding_id,
        "anchor": {"artifact_id": None, "locator": "section:controls"},
        "severity": severity,
        "issue": "Something is off",
        "author": "reviewer",
    } | fields


async def summaries(harness):
    async with harness.factory() as db:
        rows = await db.scalars(select(RunEvent).where(RunEvent.type == "iteration.summary"))
        return [r.payload for r in rows]


async def test_iteration_two_completion_appends_a_summary_and_advice(api):
    harness, client, session, project, fakes = api
    fake = fakes["experiment_design"]
    run, engine_id = await refined_experiment_design(client, session, project, fake)
    assert await summaries(harness) == []  # iteration 1 completed without one

    response = RevisionResponse(
        round=1,
        artifact_before="a",
        artifact_after="b",
        items=[
            {"finding_id": "R1", "outcome": "fixed"},
            {"finding_id": "R2", "outcome": "not_fixed", "note": "Needs a new design"},
            {"finding_id": "F9", "outcome": "rebutted", "note": "Not a researcher finding"},
        ],
    )
    await fake._upload(  # noqa: SLF001
        engine_id, REVISION_RESPONSE, response.model_dump_json().encode(), review_round=1
    )
    await fake.open_review_gate(
        engine_id,
        findings=review([finding("F1", "major"), finding("F2", "major"), finding("F3", "minor")]),
    )
    await approve(client, session, project, run)

    (payload,) = await summaries(harness)
    assert payload == {
        "iteration": 2,
        "stage_key": "experiment_design",
        "open": {"blocking": 0, "major": 2, "minor": 1},
        "answered": {"fixed": 1, "declined": 0, "needs_redo": 1},
        "needs_redo_ids": ["R2"],
        "previous": {"open": ZERO},
    }
    item = (await client.get(run_url(project, run))).json()["data"]
    assert item["recovery"]["advice"] == "A redo is needed: R2"


async def test_a_converged_iteration_says_so(api):
    harness, client, session, project, fakes = api
    fake = fakes["experiment_design"]
    run, engine_id = await refined_experiment_design(client, session, project, fake)
    response = RevisionResponse(
        round=1,
        artifact_before="a",
        artifact_after="b",
        items=[{"finding_id": "R1", "outcome": "fixed"}, {"finding_id": "R2", "outcome": "fixed"}],
    )
    await fake._upload(  # noqa: SLF001
        engine_id, REVISION_RESPONSE, response.model_dump_json().encode(), review_round=1
    )
    await fake.open_review_gate(engine_id, findings=review([finding("F1", "minor")]))
    await approve(client, session, project, run)
    (payload,) = await summaries(harness)
    assert payload["needs_redo_ids"] == [] and payload["answered"]["fixed"] == 2
    item = (await client.get(run_url(project, run))).json()["data"]
    assert item["recovery"]["advice"] == "Converged: no major findings remain"


async def test_the_summary_counts_only_open_findings(api):
    harness, client, session, project, fakes = api
    fake = fakes["experiment_design"]
    run, engine_id = await refined_experiment_design(client, session, project, fake)
    await fake.open_review_gate(
        engine_id,
        findings=review(
            [
                finding("F1", "major"),
                finding("F2", "major", open=False),  # fixed in the revision
                finding("F3", "blocking", open=False),
                finding("F4", "minor"),
            ]
        ),
    )
    await approve(client, session, project, run)
    (payload,) = await summaries(harness)
    assert payload["open"] == {"blocking": 0, "major": 1, "minor": 1}


async def test_every_revision_response_of_the_stage_run_counts(api):
    harness, client, session, project, fakes = api
    fake = fakes["experiment_design"]
    run, engine_id = await refined_experiment_design(client, session, project, fake)
    first = RevisionResponse(
        round=1,
        artifact_before="a",
        artifact_after="b",
        items=[
            {"finding_id": "R1", "outcome": "fixed"},
            {"finding_id": "R2", "outcome": "not_fixed", "note": "Needs a new design"},
        ],
    )
    # A later automatic round answers reviewer ids only, and R2 once more.
    second = RevisionResponse(
        round=2,
        artifact_before="b",
        artifact_after="c",
        items=[
            {"finding_id": "F1", "outcome": "fixed"},
            {"finding_id": "R2", "outcome": "fixed"},
        ],
    )
    for response in (first, second):
        await fake._upload(  # noqa: SLF001
            engine_id,
            REVISION_RESPONSE,
            response.model_dump_json().encode(),
            review_round=response.round,
        )
    await fake.open_review_gate(engine_id, findings=review([finding("F9", "minor")], round=2))
    await approve(client, session, project, run)
    (payload,) = await summaries(harness)
    assert payload["answered"] == {"fixed": 2, "declined": 0, "needs_redo": 0}  # R1 and R2
    assert payload["needs_redo_ids"] == []


async def test_a_rerun_row_names_the_artifact_of_the_last_published_row_before_it(api):
    harness, client, session, project, fakes = api
    run, _ = await refined_experiment_design(client, session, project, fakes["experiment_design"])
    async with harness.factory() as db:
        rows = list(await db.scalars(select(StageRun).order_by(StageRun.created_at)))
        revising = rows[-1]  # running: it has published nothing
        accepted = next(r for r in rows if r.id == revising.prior_stage_run_id)
        published = accepted.config_snapshot["published_artifact_id"]
        assert not (revising.config_snapshot or {}).get("published_artifact_id")
        db.add(
            StageRun(
                research_run_id=revising.research_run_id,
                iteration=revising.iteration,
                stage_key=revising.stage_key,
                engine_key=revising.engine_key,
                status="PENDING",
                prior_stage_run_id=revising.id,
                config_snapshot={},
            )
        )
        await db.commit()
    stages = (await client.get(run_url(project, run, "/stages"))).json()["data"]
    assert [s["previous_artifact_id"] for s in stages][-2:] == [published, published]


def summary(*, major, blocking=0, redo=(), previous_major=None):
    return {
        "open": {"blocking": blocking, "major": major, "minor": 0},
        "needs_redo_ids": list(redo),
        "previous": None
        if previous_major is None
        else {"open": {"blocking": 0, "major": previous_major, "minor": 0}},
    }


@pytest.mark.parametrize(
    ("given", "advice"),
    [
        (summary(major=0, redo=["R1", "R2"]), "A redo is needed: R1, R2"),
        (summary(major=3, redo=["R1"], previous_major=1), "A redo is needed: R1"),
        (summary(major=0, previous_major=2), "Converged: no major findings remain"),
        ({"open": None, "needs_redo_ids": [], "previous": None}, None),  # no review to judge
        (  # more blocking findings, fewer major: still no progress
            summary(major=0, blocking=2, previous_major=1),
            "This iteration did not reduce the major findings; consider stopping or a redo",
        ),
        (
            summary(major=2, previous_major=2),
            "This iteration did not reduce the major findings; consider stopping or a redo",
        ),
        (
            summary(major=3, previous_major=2),
            "This iteration did not reduce the major findings; consider stopping or a redo",
        ),
        (summary(major=1, previous_major=2), None),
        (summary(major=1), None),
        (
            summary(major=0, blocking=1, previous_major=0),
            "This iteration did not reduce the major findings; consider stopping or a redo",
        ),
    ],
)
def test_advice_rules(given, advice):
    assert advice_from_summary(given) == advice


async def test_a_summary_error_never_blocks_the_publish(api, monkeypatch):
    # Review 2026-10-21: a storage error in the display-only summary failed run.published.
    harness, client, session, project, fakes = api
    fake = fakes["experiment_design"]
    run, engine_id = await refined_experiment_design(client, session, project, fake)

    async def broken(*args, **kwargs):
        raise RuntimeError("storage throttled")

    monkeypatch.setattr("management.research.orchestrator.append_iteration_summary", broken)
    await fake.open_review_gate(engine_id, findings=review([finding("F1", "minor")]))
    stage, _ = await approve(client, session, project, run)
    assert await summaries(harness) == []
    item = (await client.get(run_url(project, run))).json()["data"]
    assert item["current_stage"]["status"] == "COMPLETED"
