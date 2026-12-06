"""A completed stage goes straight to the stage outcome; obligations, notes and run totals."""

import pytest
from logos_contract import Anchor, Finding, ReviewFindings

from management.research.models import ResearchRun
from tests.helpers.pi_env import blocked_outcome, blocking, decided, next_outcome, pi_env
from tests.helpers.projects import PROJECTS

pytestmark = pytest.mark.slow

RISK_LINE = "Known risk on H1: F1-1, no falsification criterion yet"


# --- the stage outcome and notes ----------------------------------------------------------


# --- models and tokens --------------------------------------------------------------------


# --- obligations --------------------------------------------------------------------------


async def accept_over_the_risk(env):
    outcome = await blocked_outcome(env, blocking("item:H1"))
    await env.pi.respond(
        outcome,
        decided(
            outcome,
            {"action": "accept", "selection": {"hypothesis_ids": ["H1", "H2"]}},
            handoff=[RISK_LINE],
        ),
    )
    assert (await env.consultation(outcome)).status == "applied"


async def obligations(env):
    return (await env.rows(ResearchRun, ResearchRun.id == env.run_id))[0].obligations


async def test_an_accepted_blocking_finding_becomes_an_obligation_for_the_next_stage(tmp_path):
    async with pi_env(tmp_path, "auto", scripted=False) as env:
        await accept_over_the_risk(env)
        (item,) = await obligations(env)
        assert item == {
            "obligation_id": "R1",
            "source_stage_key": "hypothesis",
            "item_id": "H1",
            "finding_id": "F1-1",
            "text": "No falsification criterion",
            "target_stage_key": "experiment_design",
            "status": "open",
            "locator": None,
            "note": None,
            "checked_by": None,
        }
        sent = env.fakes["experiment_design"].requests[0].inputs
        assert [(r.request_id, r.text, r.status) for r in sent.open_requests] == [
            ("R1", "No falsification criterion", "open")
        ]
        assert any(
            line.startswith("Known risk R1 (from hypothesis, H1, finding F1-1)")
            for line in sent.params["guidance"]
        )
        overview = (await env.client.get(env.url("/pi"))).json()["data"]
        assert [o["obligation_id"] for o in overview["obligations"]] == ["R1"]


CHECKS = [
    {"obligation_id": "R1", "status": "controlled", "locator": "plan:falsification"},
    {"obligation_id": "R2", "status": "unresolved", "note": "No kill rule was written"},
    {"obligation_id": "R9", "status": "controlled", "locator": "plan:nowhere"},
]


async def test_a_decision_marks_the_obligations_of_its_stage_and_the_rest_travel_on(tmp_path):
    async with pi_env(tmp_path, "auto", scripted=False) as env:
        findings = blocking("item:H1")
        findings.findings.append(blocking("item:H2", "F1-2", "No stopping rule").findings[0])
        outcome = await blocked_outcome(env, findings)
        await env.pi.respond(
            outcome,
            decided(
                outcome,
                {"action": "accept", "selection": {"hypothesis_ids": ["H1", "H2"]}},
                handoff=[RISK_LINE, "Known risk on H2: F1-2, no stopping rule yet"],
            ),
        )
        assert [o["obligation_id"] for o in await obligations(env)] == ["R1", "R2"]
        (engine_run_id,) = env.fakes["experiment_design"].states
        passed = ReviewFindings(
            round=1, reviewed_artifact_id="x", reviewer_model="review", findings=[], passed=True
        )
        await env.fakes["experiment_design"].open_review_gate(engine_run_id, findings=passed)
        second = next_outcome(env)
        assert second.situation.stage_key == "experiment_design"
        await env.pi.respond(
            second,
            decided(second, {"action": "accept", "obligation_checks": CHECKS}),
        )
        assert (await env.consultation(second)).status == "applied"
        stored = {o["obligation_id"]: o for o in await obligations(env)}
        assert set(stored) == {"R1", "R2"}
        assert {
            k: (o["target_stage_key"], o["status"], o["locator"], o["note"], o["checked_by"])
            for k, o in stored.items()
        } == {
            "R1": (
                "experiment_design",
                "controlled",
                "plan:falsification",
                None,
                second.consultation_id,
            ),
            "R2": ("close", "unresolved", None, "No kill rule was written", second.consultation_id),
        }


async def test_a_blocking_finding_on_the_whole_artifact_is_a_known_risk_not_a_send_back(tmp_path):
    # A harness stage anchors its findings to `<object>.<field>`, never to an item.
    async with pi_env(tmp_path, "auto", scripted=False) as env:
        findings = blocking("greeting.text", "F1", "A reader sees no sign the greeting was chosen")
        outcome = await blocked_outcome(env, findings)
        assert {a.action: a.targets for a in outcome.allowed} == {
            "accept": [],
            "send_back": [outcome.situation.stage_key],
        }
        await env.pi.respond(
            outcome,
            decided(outcome, {"action": "accept", "selection": {"hypothesis_ids": ["H1", "H2"]}}),
        )
        assert (await env.consultation(outcome)).status == "applied"
        (item,) = await obligations(env)
        assert (item["item_id"], item["finding_id"], item["status"]) == (None, "F1", "open")
        assert item["target_stage_key"] == "experiment_design"
        quality = (await env.client.get(env.url())).json()["data"]["quality"]
        assert quality["blocking"] == 1 and quality["obligations_open"] == 1


SHORT_QUOTE = "add a rival H2: weaker students select into tutoring"
LONG_QUOTE = " ".join(f"word{i}" for i in range(180))[:1251]


@pytest.mark.parametrize(
    ("severity", "open_obligations", "quote"),
    [
        # a request of the researcher that the stage left open is published as a blocking finding
        # (category other on the wire): accepting over it makes an obligation
        ("blocking", 1, SHORT_QUOTE),
        # a note of 1251 characters: the next stage starts and reads it whole
        ("blocking", 1, LONG_QUOTE),
        # control: no blocking finding, no obligation
        ("minor", 0, SHORT_QUOTE),
    ],
)
async def test_an_open_request_in_the_review_of_a_runs_stage_is_an_open_obligation(
    tmp_path, severity, open_obligations, quote
):
    findings = ReviewFindings(
        round=1,
        reviewed_artifact_id="x",
        reviewer_model="review",
        findings=[
            Finding(
                finding_id="F1",
                anchor=Anchor(locator="greeting"),
                severity=severity,
                category="other",
                issue=f"The researcher asked for this and it is not done: {quote} "
                f"(evidence: {quote})",
                author="reviewer",
            )
        ],
        passed=severity != "blocking",
    )
    async with pi_env(tmp_path, "auto", scripted=False) as env:
        outcome = await blocked_outcome(env, findings)
        await env.pi.respond(
            outcome,
            decided(outcome, {"action": "accept", "selection": {"hypothesis_ids": ["H1", "H2"]}}),
        )
        assert (await env.consultation(outcome)).status == "applied"
        assert len(await obligations(env)) == open_obligations
        quality = (await env.client.get(env.url())).json()["data"]["quality"]
        assert quality["obligations_open"] == open_obligations
        sent = env.fakes["experiment_design"].requests[0].inputs
        assert [r.text for r in sent.open_requests] == (
            [findings.findings[0].issue] * open_obligations
        )
        assert all(quote in r.text for r in sent.open_requests)
        assert all(len(line) <= 500 for line in sent.params.get("guidance", []))


# --- inputs of the next stage and the run API ---------------------------------------------


async def test_the_run_api_reports_the_budget_and_the_tokens_used(tmp_path):
    async with pi_env(tmp_path, "auto") as env:
        url = f"{PROJECTS}/{env.project['id']}/runs"
        data = (await env.client.get(env.url())).json()["data"]
        assert (data["token_budget"], data["tokens_used"]) == (30_000_000, 0)
        async with env.harness.factory() as db:
            (await db.get(ResearchRun, env.run_id)).tokens_used = 12_345
            await db.commit()
        assert (await env.client.get(env.url())).json()["data"]["tokens_used"] == 12_345
        listed = (await env.client.get(url)).json()["data"]
        assert [item["tokens_used"] for item in listed] == [12_345]
