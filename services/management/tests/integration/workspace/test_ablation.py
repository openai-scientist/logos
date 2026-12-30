"""With one mechanism of the bench's ablation ladder off, the Run, the critique and the package say
so."""

from __future__ import annotations

from uuid import UUID

import pytest
from logos_agent import Role

from management.core import ablation
from management.workspace import research
from management.workspace.configuration import critic_of, model_of
from tests.helpers.harness import Harness, open_harness
from tests.integration.workspace.helpers import records, study, workspace
from tests.integration.workspace.test_workspace_critic import _critic, _critic_review, _ready

LABEL = "ablation: {}, bench only"


@pytest.fixture(autouse=True)
def _ablation_ends_with_the_test(monkeypatch):
    """The ablation is a setting of the process: it is set back after each test."""
    monkeypatch.setattr(ablation, "_current", ablation.NONE)


@pytest.fixture
async def bench(tmp_path, request):
    async with open_harness(
        tmp_path, logos_ablation=request.param, logos_bench_mode=True
    ) as harness:
        yield harness


async def _start(client, s, ws, title="Bench arm") -> dict:
    made = await client.post(f"{s.base}/{ws['id']}/runs", json={"title": title},
                             headers=s.headers)  # fmt: skip
    assert made.status_code == 201, made.text
    return made.json()["data"]


@pytest.mark.parametrize("bench", [ablation.NO_CRITIC], indirect=True)
async def test_no_critic_calls_no_critic_and_the_critique_says_why(bench: Harness):
    harness = bench
    async with harness.client() as client:
        s, ws, base = await _ready(harness, client)
        # a critic model is there: the ablation, not its absence, keeps it from running
        critic = _critic(harness, s, [])
        found = await _critic_review(harness, client, s, base)
        reviewer = await critic_of(harness.app.state, UUID(ws["id"]))
        skeptic = await model_of(harness.app.state, UUID(ws["id"]), Role.CRITIC)
    assert not critic.calls
    assert found["state"] == "not_independent"
    assert found["critique"]["reason"] == "ablation"
    assert (reviewer.model, reviewer.why) == (None, "ablation")
    assert skeptic is None
    rows = await records(harness, ws["id"])
    assert not any((r.payload or {}).get("role") == "critic" for r in rows if r.kind == "usage")


@pytest.mark.parametrize("bench", [ablation.NO_CRITIC], indirect=True)
async def test_a_run_records_the_ablation_and_hashes_that_tell_the_arms_apart(
    bench: Harness, monkeypatch
):
    harness = bench
    async with harness.client() as client:
        s = await study(harness, client)
        ws = await workspace(client, s, kind="question")
        arm = await _start(client, s, ws)
        ended = await client.post(f"{s.base}/{ws['id']}/runs/{arm['id']}/finish",
                                  json={"status": "stopped", "reason": "next arm"},
                                  headers=s.headers)  # fmt: skip
        assert ended.status_code == 200, ended.text
        monkeypatch.setattr(ablation, "_current", ablation.NONE)
        full = await _start(client, s, ws, title="Full")
    held = arm["ablation"]
    assert held["value"] == ablation.NO_CRITIC
    assert held["label"] == LABEL.format(ablation.NO_CRITIC)
    assert full["ablation"]["value"] == ablation.NONE and full["ablation"]["label"] is None
    # the same software, models and settings: only the flag differs
    assert held["without_ablation_sha256"] == full["ablation"]["without_ablation_sha256"]
    assert held["configuration_sha256"] != full["ablation"]["configuration_sha256"]
    (opened, _) = [r for r in await records(harness, ws["id"]) if r.kind == "run.started"]
    assert LABEL.format(ablation.NO_CRITIC) in opened.payload["summary"]
    assert opened.payload["data"]["ablation"] == held


@pytest.mark.parametrize("tier", [ablation.NO_CRITIC, ablation.NO_PLAN_CHECK, ablation.NO_SKILLS])
def test_a_package_made_under_an_ablation_carries_its_label_and_the_check_it_lacked(
    monkeypatch, tier
):
    contents = {"limitations": [{"source": "plan", "text": "A limit of the plan."}]}
    assert ablation.marked(contents, "# Report") == (contents, "# Report")
    assert research.build({}, {}, {})["ablation"] is None

    monkeypatch.setattr(ablation, "_current", tier)
    held, report = ablation.marked(contents, "# Report")
    label = LABEL.format(tier)
    assert report.startswith(f"> **{label}.**") and report.endswith("# Report")
    assert held["ablation"] == label
    assert held["limitations"][-1] == {"source": "ablation", "text": ablation.LIMITATIONS[tier]}
    assert tier in held["limitations"][-1]["text"]
    page = research.build({}, {}, {})
    assert page["ablation"] == {"label": label, "limitation": ablation.LIMITATIONS[tier]}
    assert label in research._md(page).decode()
