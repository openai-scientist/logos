"""The bench's ablation ladder: with one mechanism off, the flow goes on, the mechanism does not
run, and the Run and the package say so. In bench mode only: without it the setting is ignored.

- ``no_critic``: no critic model is called; the critique is recorded as not independent, with
  ``ablation`` as its reason; the design's skeptic has no model either.
- ``no_plan_check``: a plan that answers another question raises no ``code:promise`` item and
  waits for nobody.
- ``no_skills``: the agent's instructions hold no Skill index and its tools no ``read_skill``;
  the critic gets no Skills either.
"""

from __future__ import annotations

import importlib.util
import logging
from pathlib import Path
from uuid import UUID

import pytest
from logos_agent import READ_SKILL, Role
from logos_design.critique import PROMISE

from management.core import ablation
from management.core.config import Settings
from management.workspace import research
from management.workspace.configuration import critic_of, model_of
from management.workspace.data import critic as critic_module
from management.workspace.design import service as design_service
from management.workspace.record import Actor
from tests.helpers.harness import Harness, open_harness
from tests.integration.workspace.helpers import agent_session, records, study, workspace
from tests.integration.workspace.test_skill_registry import _runtime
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


@pytest.mark.parametrize("bench", [ablation.NO_SKILLS], indirect=True)
async def test_no_skills_gives_the_agents_no_skill(bench: Harness):
    harness = bench
    async with harness.client() as client:
        s = await study(harness, client)
        ws = await workspace(client, s)
        sess = await agent_session(client, s, ws["id"])
        ws_row, runtime = await _runtime(harness, ws["id"], sess["id"])
        platform = await critic_module._platform_skills(
            harness.app.state, ws_row.id, Actor("agent", None, "critic:test")
        )
    assert "## Skills" not in runtime.instructions
    assert "- codes-and-zeros:" not in runtime.instructions  # a seeded Skill
    assert READ_SKILL not in runtime.specs
    assert platform is None


def _design_fixtures():
    """The design package's example inputs (its tests' fixtures), loaded by path."""
    path = Path(__file__).parents[5] / "packages" / "design" / "tests" / "fixtures.py"
    spec = importlib.util.spec_from_file_location("design_fixtures_for_ablation", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _drifted_design() -> design_service.Design:
    """A design whose plan reads the development rows where the question asked unseen rows."""
    f = _design_fixtures()
    asked = {
        "claim_kind": "predict", "level": "confirmatory", "confirm_on": "unseen rows",
        "outcome": "y", "direction": "> 0", "rivals": [], "confounders": [],
        "answered_when": "The gain over the baseline is estimated on the sealed rows.",
    }  # fmt: skip
    size = {"value": 0.01, "basis": "practical", "source": "The team acts on one point."}
    hypothesis = {"asked": asked, "direction": "increase", "sesoi_suggestion": size}
    return design_service.Design(
        object_id="design-1",
        workspace_id="ws-design",
        title="Drifted",
        created_by=None,
        question=f.bank_question(question_type="predict", hypothesis=hypothesis),
        data=f.bank_data(),
        data_workspace_id="ws-data",
        decisions=f.bank_decisions(arms=[], sesoi=0.01, level="exploration"),
        # a critique ran: what it still stops is read
        critic={"items": [], "independent": True, "model": "critic-model", "plan_hash": "x"},
    )


def _plan_check(design) -> tuple[list[str], list[str]]:
    made = design_service.filled(design)
    items = [i.id for i in made.protocol.critique.items]
    return items, [p.code for p in made.problems]


def test_no_plan_check_reads_no_plan_against_the_question(monkeypatch):
    design = _drifted_design()
    items, problems = _plan_check(design)
    assert PROMISE in items and "QUESTION_CHANGED" in problems  # the mechanism, when on

    monkeypatch.setattr(ablation, "_current", ablation.NO_PLAN_CHECK)
    items, problems = _plan_check(design)
    assert PROMISE not in items and "QUESTION_CHANGED" not in problems


@pytest.mark.parametrize("asked", [ablation.NO_CRITIC, ablation.NO_PLAN_CHECK, ablation.NO_SKILLS])
async def test_without_bench_mode_the_ablation_is_ignored_and_said(tmp_path, asked):
    said: list[str] = []
    handler = logging.Handler(logging.WARNING)
    handler.emit = lambda record: said.append(record.getMessage())  # type: ignore[method-assign]
    logging.getLogger(ablation.__name__).addHandler(handler)
    try:
        async with open_harness(tmp_path, logos_ablation=asked) as harness:
            assert ablation.current() == ablation.NONE and ablation.label() is None
            harness.app.state.workspace_models = lambda role: None
            assert (await critic_of(harness.app.state, UUID(int=1))).why == "missing"
    finally:
        logging.getLogger(ablation.__name__).removeHandler(handler)
    assert any("is ignored" in text and asked in text for text in said), said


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


def test_bench_mode_is_refused_outside_local_and_test():
    with pytest.raises(ValueError, match="logos_bench_mode"):
        Settings(
            _env_file=None, app_env="staging", resend_api_key="key", app_url="https://x.example",
            logos_bench_mode=True, logos_ablation=ablation.NO_CRITIC,
        )  # fmt: skip
