"""A design Workspace through the API: a design is made on a question and
on the published handoff of a data Workspace, the researcher's decisions are recorded and the
standard fills the Protocol, a submission is refused while anything blocks it, the Project
Manager approves (and locks) or returns it; a question not approved, a handoff not published, a
stale write, a member not assigned and a design not a design Workspace are refused by their
codes; no route returns a row of data."""

from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace
from uuid import UUID

import httpx2
import pytest
from agents.testing import ScriptedModel, assistant_message, function_call
from logos_agent import AgentConfig, Role, build_model
from sqlalchemy import select

from management.research.models import BudgetAccount
from management.workspace import objects, sandbox
from management.workspace.design import service as design_service
from management.workspace.design.run import design_jobs
from management.workspace.model_errors import watched_client
from management.workspace.models import StudyRecord, Workspace
from management.workspace.record import append_record, study_writes
from tests.helpers.harness import Harness
from tests.integration.workspace.helpers import (
    RAW_VALUE,
    make_object,
    read_names,
    records,
    settle,
    study,
    workspace,
)
from tests.integration.workspace.test_dataset_lifecycle import (
    _approve,
    _intake,
    _job,
    _opened,
    _published,
    _step,
    _upload,
    bank,
)
from tests.integration.workspace.test_explore_workspace import LocalSandbox


def _on_a_card(toolkit):
    """``toolkit`` with the code of the run on a card: what a card of Design must hold, tried on
    the call that is simplest to make."""
    return lambda context: [
        replace(t, waits=None) if t.name == "design_write_run_function" else t
        for t in toolkit(context)
    ]



QUESTION = {
    "question_type": "compare_methods",
    "text": "Does class weighting beat no handling on average precision?",
    "looked": "before",
}
DECISIONS = {
    "level": "exploration",
    "outcome": "y",
    "primary_metric": "average_precision",
    "sesoi": 0.02,
    "arms": ["imbalance:none", "imbalance:class_weight"],
}
STATEMENT = (
    "I will say class weight is better only if the average precision difference interval lies "
    "above 0.02; within ±0.02 I will call them equivalent."
)


async def _published_data(harness, client, s) -> dict:
    """A data Workspace on the bank table: checked, sealed (20% at random), checked again with
    the outcome y and its positive class, one reviewed step, published."""
    return await harness.remembered(
        client, ("published_data", bank()), lambda: _publish_data(harness, client, s)
    )


async def _publish_data(harness, client, s) -> dict:
    header, *rows = bank().splitlines()
    income = header.split(b",").index(b"income")
    for i in range(0, len(rows), 10):
        row = rows[i].split(b",")
        row[income] = b"0.0"
        rows[i] = b",".join(row)
    dataset = await _upload(client, s, b"\n".join([header, *rows]), "Bank")
    await read_names(client, s, dataset["id"])
    intake = await _intake(client, s, dataset)
    ws = await _opened(client, s, intake["id"], "predict_or_test", outcome="y", name="Data")
    await _job(harness, client, s, ws, "checks", {"dataset_version_id": intake["id"]})
    await _job(harness, client, s, ws, "seal", {"method": "random", "fraction": 0.2})
    await _job(
        harness,
        client,
        s,
        ws,
        "checks",
        {"dataset_version_id": intake["id"], "outcome": "y", "positive": "yes"},
    )
    revision = await _step(
        client,
        s,
        ws,
        1,
        kind="to_missing",
        columns=["income"],
        params={"values": [0], "reason": "not_applicable"},
    )
    revision = await _approve(client, s, ws, revision)
    await _published(harness, client, s, ws, revision["number"])
    return ws


async def _design(client, s, design_ws: dict, data_ws: dict, **body):
    payload = {"title": "H1·a", "data_workspace_id": data_ws["id"], "external": QUESTION, **body}
    if "question" in body:
        payload.pop("external")
    return await client.post(
        f"{s.base}/{design_ws['id']}/design/designs", json=payload, headers=s.headers
    )


def _base(s, ws) -> str:
    return f"{s.base}/{ws['id']}/design/designs"


def _local_sandbox(harness: Harness) -> None:
    """The platform's harness, scorer and run function, run by this Python in a folder of their
    own: what a rehearsal says of the plan. One test runs them in the platform's own sandbox."""
    harness.app.state.workspace_sandbox = lambda: (LocalSandbox(), None)


@pytest.fixture(autouse=True)
def _in_process(harness: Harness) -> None:
    _local_sandbox(harness)


async def _dry_run(harness, client, s, url: str) -> dict:
    started = await client.post(f"{url}/dry-run", headers=s.headers)
    assert started.status_code == 202, started.text
    await design_jobs(harness.app.state).settle()
    view = (await client.get(url)).json()["data"]
    return view


def _point(text: str, **more) -> dict:
    """What a reviewer writes of one point."""
    return {"where": "the plan", "text": text, "harm": "A reader would trust it too much.",
            "evidence": ["REFORMS 6a"], "level": "important", **more}  # fmt: skip


def _critic_items(view: dict) -> list[dict]:
    return [i for i in view["protocol"]["critique"]["items"] if i["source"] == "critic"]


async def _critic(harness, s, steps) -> ScriptedModel:
    critic = ScriptedModel(steps)
    critic.model = "critic-model"
    assistant = s.model
    harness.app.state.workspace_models = lambda role: critic if role == Role.CRITIC else assistant
    return critic


FAST = [
    {
        "field": "validation.tuning",
        "standard_value": "small_random_search",
        "value": "none",
        "reason": "A short test: the library defaults are enough to show the flow.",
    }
]


async def _vote(client, url: str, headers):
    """The vote on the version last submitted, as the person read it."""
    version = (await client.get(url)).json()["data"]["versions"][-1]["version"]
    return await client.post(f"{url}/approve", json={"version": version}, headers=headers)


async def test_a_confirmation_rehearses_its_scoring_and_keeps_only_the_noise(harness: Harness):
    """The power of a design that opens the sealed rows: its own scoring run once inside the
    development rows. The size of the difference never reaches the record."""
    async with harness.client() as client:
        s = await study(harness, client)
        data_ws = await _published_data(harness, client, s)
        design_ws = await workspace(client, s, kind="design", name="Design")
        design = (await _design(client, s, design_ws, data_ws)).json()["data"]
        url = f"{_base(s, design_ws)}/{design['id']}"
        put = await client.put(
            f"{url}/decisions",
            json={
                "decisions": {**DECISIONS, "level": "confirmation"},
                "base_seq": design["base_seq"],
            },
            headers=s.headers,
        )
        view = put.json()["data"]
        assert view["protocol"]["diagnosis"]["method"] == "pending"
        dev = await client.put(
            f"{url}/deviations",
            json={"deviations": FAST, "base_seq": view["base_seq"]},
            headers=s.headers,
        )
        assert dev.status_code == 200, dev.text
        protocol = (await _dry_run(harness, client, s, url))["protocol"]
        noise, found = protocol["dry_run"]["rehearsal"], protocol["diagnosis"]
        assert set(noise) == {"se", "rows", "sealed_rows", "ordered"}, protocol["dry_run"]
        assert noise["rows"] == noise["sealed_rows"] == 60 and not noise["ordered"]
        assert found["method"] == "sealed_rehearsal" and found["se"] == round(
            max(noise["se"].values()), 6
        )
        assert found["power_at_sesoi_low"] <= found["power_at_sesoi"]
        steps = [r for r in await records(harness, design_ws["id"]) if r.kind.endswith("run_step")]
        (kept,) = [r.payload for r in steps if r.payload["step"] == "rehearsal"]
        assert set(kept["detail"]) == set(noise)


async def test_the_main_flow_from_a_draft_to_a_locked_protocol(harness: Harness, monkeypatch):
    async with harness.client() as client:
        s = await study(harness, client)
        data_ws = await _published_data(harness, client, s)
        design_ws = await workspace(client, s, kind="design", name="Design")

        made = await _design(client, s, design_ws, data_ws)
        assert made.status_code == 201, made.text
        design = made.json()["data"]
        assert design["status"] == "draft"
        assert design["question"]["external"] is True
        assert design["data"]["outcome"] == "y" and design["data"]["outcome_kind"] == "binary"
        assert design["protocol"] is None
        assert design["stale"] == {"question": False, "data": False, "movable": False}
        assert RAW_VALUE not in made.text  # names, counts and states only
        url = f"{_base(s, design_ws)}/{design['id']}"

        # a choice the standard does not allow comes back by its code
        not_allowed = await client.put(
            f"{url}/decisions",
            json={
                "decisions": {
                    **DECISIONS,
                    "primary_metric": "accuracy",
                    "level": "confirmation",
                    "sesoi": None,
                },
                "base_seq": design["base_seq"],
            },
            headers=s.headers,
        )
        assert not_allowed.status_code == 200, not_allowed.text
        view = not_allowed.json()["data"]
        codes = {p["code"] for p in view["problems"]}
        assert "CHOICE_NOT_ALLOWED" in codes and "LEVEL_ABOVE_CEILING" not in codes
        # what the data leave open (phases left early) is a condition the conclusion states
        assert view["protocol"]["level"] == "confirmation"
        assert view["protocol"]["ceiling"]["conditions"]

        # the decisions, then the Protocol the standard fills
        put = await client.put(
            f"{url}/decisions",
            json={"decisions": DECISIONS, "base_seq": view["base_seq"]},
            headers=s.headers,
        )
        assert put.status_code == 200, put.text
        view = put.json()["data"]
        protocol = view["protocol"]
        assert protocol["level"] == "exploration"
        assert protocol["validation"]["scheme"] == "repeated_kfold"
        assert {c["role"] for c in protocol["matrix"]} >= {"baseline", "compared"}
        assert protocol["analysis"]["rule"]["sesoi"] == 0.02
        assert protocol["execution"]["scoring"] == "platform"
        assert protocol["features"] == ["age", "city", "income"]
        codes = [p["code"] for p in view["submit_blockers"]]
        assert codes == [
            "DRY_RUN_REQUIRED",
            "SUBMISSION_NOT_READY",
        ]  # dry run, critique

        # a deviation from the standard, with its reason (the tests run faster without tuning)
        dev = await client.put(
            f"{url}/deviations",
            json={"deviations": FAST, "base_seq": view["base_seq"]},
            headers=s.headers,
        )
        assert dev.status_code == 200, dev.text
        assert dev.json()["data"]["protocol"]["validation"]["tuning"] == "none"

        # a submission now is refused with every blocker listed
        refused = await client.post(f"{url}/submit", headers=s.headers)
        assert refused.status_code == 409, refused.text
        error = refused.json()["error"]
        assert error["code"] == "DESIGN_BLOCKED"
        assert {d["field"] for d in error["details"]} == {
            "DRY_RUN_REQUIRED",
            "SUBMISSION_NOT_READY",
        }

        # the platform's run function, run in the sandbox on the twin
        source = (await client.get(f"{url}/run-function")).json()["data"]
        assert source["by"] == "platform" and "def build(config_id, seed)" in source["source"]
        assert source["problems"] == []
        view = await _dry_run(harness, client, s, url)
        dry = view["protocol"]["dry_run"]
        assert dry["status"] == "passed", dry["problems"]
        assert dry["twin"] is True and dry["rows"] == 240  # the exploration part, 80%
        assert {c["id"] for c in dry["configs"]} == {c["id"] for c in protocol["matrix"]}
        assert dry["scorer_verified"] and dry["environment"]["id"]
        leak = {i["code"]: i["status"] for i in dry["leakage"]}
        assert leak["L1.1"] == leak["L1.2"] == leak["L2"] == "pass"
        assert dry["splits_total"] == 25 and dry["estimate_seconds"] > 0
        # an exploration claims no power: its noise is not known before its result
        assert set(dry["twin_folds"]) == {c["id"] for c in protocol["matrix"]}
        diagnosis = view["protocol"]["diagnosis"]
        assert diagnosis["method"] == "twin_folds" and diagnosis["se"] is None, diagnosis
        assert diagnosis["inputs"]["folds_read"] == 5 and "not estimated" in diagnosis["note"]
        # what ran on what, in the record and on the stream: the data, the code, the sandbox
        prov = dry["provenance"]
        assert prov["data"]["rows"] == 240 and prov["data"]["sealed_rows_untouched"] == 60
        assert prov["data"]["outcome_shuffled_with_seed"] and RAW_VALUE not in str(prov)
        assert prov["hashes_checked"]["score.py"] == prov["code"]["score.py"]

        # the critic reads the Protocol alone and notes one problem
        await _critic(
            harness,
            s,
            [
                [
                    function_call(
                        "review_point",
                        _point(
                            "Without tuning, the models may be compared at poor settings.",
                            evidence=["SAP 27f", "validation.tuning"],
                        ),
                        call_id="n1",
                    )
                ],
                [assistant_message("One problem noted.")],
            ],
        )
        criticised = await client.post(f"{url}/critique", headers=s.headers)
        assert criticised.status_code == 200, criticised.text
        view = criticised.json()["data"]
        critique = view["protocol"]["critique"]
        assert critique["independent"] is True and critique["model"] == "critic-model"
        items = {i["id"]: i for i in critique["items"]}
        (noted,) = [i for i in critique["items"] if i["source"] == "critic"]
        assert noted["resolution"] is None and noted["harm"]
        dev_item = items["code:deviation:validation.tuning"]
        assert dev_item["resolution"] == "limit"  # its reason was given with the deviation
        twice = await client.post(f"{url}/critique", headers=s.headers)
        assert twice.status_code == 200 and twice.json()["data"]["critique"]["runs"] == 1

        answered = await client.put(
            f"{url}/critique/{noted['id']}",
            json={
                "resolution": "limit",
                "reason": "Defaults are a fair floor; tuned results are a sensitivity analysis.",
                "base_seq": view["base_seq"],
            },
            headers=s.headers,
        )
        assert answered.status_code == 200, answered.text
        view = answered.json()["data"]
        assert any("poor settings" in x for x in view["protocol"]["limits"])
        # a stale write is refused
        stale = await client.put(
            f"{url}/statement",
            json={"statement": STATEMENT, "base_seq": design["base_seq"]},
            headers=s.headers,
        )
        assert (
            stale.status_code == 409 and stale.json()["error"]["reason"] == "CHANGED_SINCE_LOADED"
        )
        said = await client.put(
            f"{url}/statement",
            json={"statement": STATEMENT, "base_seq": view["base_seq"]},
            headers=s.headers,
        )
        assert said.status_code == 200, said.text
        assert said.json()["data"]["submit_blockers"] == []

        submitted = await client.post(f"{url}/submit", headers=s.headers)
        assert submitted.status_code == 200, submitted.text
        assert submitted.json()["data"]["status"] == "proposed"
        # a submitted design waits: it cannot change
        frozen = await client.put(
            f"{url}/statement",
            json={"statement": STATEMENT, "base_seq": submitted.json()["data"]["base_seq"]},
            headers=s.headers,
        )
        assert frozen.status_code == 409 and frozen.json()["error"]["code"] == "DESIGN_SUBMITTED"

        # the Project Manager returns it with a reason, then approves the next submission
        unnamed = await client.post(f"{url}/approve", json={}, headers=s.headers)
        assert unnamed.status_code == 422  # a vote names the version that was read
        returned = await client.post(
            f"{url}/return", json={"reason": "State the calibration check too.", "version": 2},
            headers=s.headers,
        )  # fmt: skip
        assert returned.status_code == 200, returned.text
        assert returned.json()["data"]["status"] == "rejected"
        again = await client.post(f"{url}/submit", headers=s.headers)
        assert again.status_code == 200, again.text
        # the plan is approved by another manager when the project has one, never by its designer
        from tests.helpers.identity import login, mutation_headers
        from tests.helpers.projects import add_member

        async with harness.client() as other:
            await login(harness, other, uid="pm2", email="pm2@example.com")
            await add_member(
                client, s.session, s.project["id"], "pm2@example.com", "project_manager"
            )

        # Data publishes between the submission and the approval: who approves reads it, and so
        # does the locked plan
        async def moved_on(*_):
            return True

        monkeypatch.setattr("management.workspace.design.facts.data_stale", moved_on)
        waiting = (await client.get(url)).json()["data"]
        assert "after the plan was submitted" in str(waiting["brief"])
        own = await _vote(client, url, s.headers)
        assert own.status_code == 403 and own.json()["error"]["code"] == "SELF_APPROVAL"
        async with harness.client() as other:
            second = await login(harness, other, uid="pm2", email="pm2@example.com")
            approved = await _vote(other, url, mutation_headers(second["csrf_token"]))
        assert approved.status_code == 200, approved.text
        locked = (await client.get(url)).json()["data"]
        said = [x for x in locked["protocol"]["limits"] if "after the plan was submitted" in x]
        assert len(said) == 1
        assert not locked["versions"][-1].get("self_approved")
        assert not any("not an independent check" in x for x in locked["limits"])
        assert locked["status"] == "committed"
        statuses = [(v["version"], v["status"]) for v in locked["versions"]]
        assert statuses[0] == (1, "draft")
        assert (2, "rejected") in statuses
        assert (3, "superseded") in statuses  # the approved version, superseded by its lock
        assert statuses[-1][1] == "committed"
        lock = locked["versions"][-1]["hash"]
        assert len(lock) == 64
        # a locked design shows the Protocol it was locked with, word for word
        from logos_design import lock_hash
        from logos_design.model import Protocol

        assert lock_hash(Protocol.model_validate(locked["protocol"])) == lock
        assert locked["submit_blockers"] == []

        listed = await client.get(_base(s, design_ws))
        (item,) = listed.json()["data"]
        assert item["status"] == "committed" and item["locked_hash"] == lock
        assert item["level"] == "exploration" and item["runs"] >= 2

        # what the design hands on: the plan, the notebook, the machine-readable Protocol
        machine = await client.get(f"{url}/export/json")
        assert machine.status_code == 200, machine.text
        body = machine.json()
        assert body["lock_hash"] == lock and body["admin"]["status"] == "committed"
        assert len(body["manifest"]) == 25 * len(protocol["matrix"])
        assert body["protocol"]["dry_run"]["status"] == "passed"
        assert "def build(config_id, seed)" in body["run_function"]
        page = await client.get(f"{url}/document")
        assert page.status_code == 200, page.text
        assert page.json()["data"]["locked"] and page.json()["data"]["lock_hash"] == lock

        # every step is in the Study Record, and no row of data is
        rows = await records(harness, design_ws["id"])
        kinds = {r.kind for r in rows}
        assert kinds >= {"design.decided", "design.deviation", "design.dry_run",
                         "design.critique_answered", "object.approved"}  # fmt: skip
        assert all(RAW_VALUE not in str(r.payload) for r in rows)

        # what the Workspace adds up to: every phase, takeaways led by what would break a
        # conclusion, every analysis drawable or saying why it is empty, every file made from it
        results_url = f"{s.base}/{design_ws['id']}/results"
        made = (await client.get(results_url)).json()["data"]
        o = made["overview"]
        assert [p["key"] for p in made["phases"]][0] == "estimand"
        assert made["first_screen"]["usable_for"] == "locked"
        assert o["headline"]["lock_hash"] == lock
        # a plan read on development rows has no power estimate, and says so
        power = [t["text"] for t in o["takeaways"] if t["section"] == "power"]
        assert power and all("not estimated" in t for t in power), power
        (curve,) = [a for a in o["analyses"] if a["key"] == "power_curve"]
        assert all("not estimated" in n for n in curve["notes"])
        assert curve["rows"] == [] and "not estimated" in curve["empty"]
        for f in o["take_away"]:
            got = await client.get(f"{results_url}/files/{f['name']}")
            if f["name"] == "plan.pdf" and got.status_code == 404:
                continue  # no TeX engine here: the plan stays as its LaTeX source
            assert got.status_code == 200, (f["name"], got.text)
            assert got.content, f["name"]


async def test_a_comparison_of_groups_is_diagnosed_from_counts_never_the_relation(
    harness: Harness,
):
    """Step 6 of a comparison of groups: the group sizes on the rows answered and the pooled
    share of the outcome on the exploration rows, kept as counts; the power follows."""
    async with harness.client() as client:
        s = await study(harness, client)
        data_ws = await _published_data(harness, client, s)
        design_ws = await workspace(client, s, kind="design", name="Design")
        external = {
            "question_type": "compare_groups",
            "text": "Do clients aged 50 or more say yes more often?",
            "looked": "before",
        }
        design = (await _design(client, s, design_ws, data_ws, external=external)).json()["data"]
        url = f"{_base(s, design_ws)}/{design['id']}"
        decisions = {
            "level": "exploration",
            "outcome": "y",
            "primary_metric": "risk_difference",
            "sesoi": 0.1,
            "sesoi_basis": "practical",
            "sesoi_source": "The campaign changes its target group for ten points.",
            "known_before": "The column list only.",
            "population": "Clients contacted by the campaign",
            "groups": {
                "a": [{"column": "age", "op": ">=", "value": 50}],
                "b": [{"column": "age", "op": "<", "value": 50}],
                "a_label": "50 or more",
                "b_label": "Under 50",
            },
        }
        put = await client.put(
            f"{url}/decisions",
            json={"decisions": decisions, "base_seq": design["base_seq"]},
            headers=s.headers,
        )
        assert put.status_code == 200, put.text
        view = put.json()["data"]
        protocol = view["protocol"]
        assert protocol is not None, (view["decisions"], view["status"], view["versions"])
        assert protocol.get("estimand"), (protocol["standard"], view["problems"])
        assert protocol["estimand"]["population"] == "Clients contacted by the campaign"
        assert protocol["strategy"]["part"] == "exploration_rows"
        diagnosis = protocol["diagnosis"]
        assert diagnosis["method"] == "analytic" and 0 < diagnosis["se"] < 0.2, diagnosis
        assert diagnosis["power_at_sesoi"] is not None and diagnosis["curve"][0]["margin"] == 0
        kept = [r for r in await records(harness, design_ws["id"]) if r.kind == "design.aggregates"]
        assert len(kept) == 1
        found = kept[0].payload["aggregates"]
        assert found["n_a"] + found["n_b"] == 240 and 0 < found["p_a"] < 1
        # counts, shares and summaries only, by column: never a list of rows

        def plain(v) -> bool:
            if isinstance(v, dict):
                return all(isinstance(k, str) and plain(x) for k, x in v.items())
            return isinstance(v, int | float | str)

        assert all(plain(v) for v in found.values())
        assert found["missing"] and all(0 <= x <= 1 for x in found["missing"].values())
        assert all(set(b) == {"smd", "a", "b"} for b in found.get("balance", {}).values())
        assert RAW_VALUE not in str(kept[0].payload)
        # saving the same decisions again computes nothing new
        again = await client.put(
            f"{url}/decisions",
            json={"decisions": decisions, "base_seq": view["base_seq"]},
            headers=s.headers,
        )
        assert again.status_code == 200
        kept = [r for r in await records(harness, design_ws["id"]) if r.kind == "design.aggregates"]
        assert len(kept) == 1


def _design_input(data_ws: str, clean: str, sha: str, **hypothesis) -> dict:
    """A document of the Design Input Standard on the bank table."""
    col = lambda name, role, measured="before_time_zero", kind="numeric": {  # noqa: E731
        "name": name, "meaning": f"the {name}", "kind": kind, "role": role, "measured": measured,
    }  # fmt: skip
    h = {
        "id": "H1",
        "statement": "Clients aged 50 or more say yes more often.",
        "question_type": "compare_groups",
        "claim": "associational",
        "population": {"text": "Clients reached by the campaign"},
        "outcome": {"column": "y", "positive_class": "yes"},
        "contrast": {
            "kind": "groups",
            "groups": {
                "a": [{"column": "age", "op": ">=", "value": 50}],
                "b": [{"column": "age", "op": "<", "value": 50}],
                "a_label": "50 or more",
                "b_label": "Under 50",
            },
            "text": "Clients aged 50 or more against younger clients",
        },
        "direction": "increase",
        "prediction": "A larger share of older clients say yes.",
        "falsification": "An interval wholly within ten points.",
        "summary_measure": "risk_difference",
        "rivals": [
            {
                "statement": "Older clients live in other cities",
                "check": {"kind": "adjust_for", "column": "city"},
            },
        ],  # fmt: skip
        "sesoi_suggestion": {"value": 0.1, "basis": "practical", "source": "The campaign team"},
        "origin": {"kind": "theory"},
        **hypothesis,
    }
    return {
        "schema": "logos.design-input/1.0",
        "produced_by": "hypothesis stage",
        "produced_at": "2026-12-09T10:00:00Z",
        "data": {
            "workspace_id": data_ws,
            "clean_version_id": clean,
            "sha256": sha,
            "rows": 300,
            "source": "A test table",
            "unit": "one client",
            "time_zero": "the call",
            "dictionary": [
                col("age", "exposure"),
                col("city", "covariate", kind="categorical"),
                col("income", "covariate", "unknown"),
                col("y", "outcome", "at_outcome", "binary"),
            ],
        },
        "hypotheses": [h],
        "researcher": {"prior_knowledge": "The column list only.", "intended_use": "The team"},
    }


async def test_inputs_that_may_not_be_pinned_are_refused(harness: Harness):
    async with harness.client() as client:
        s = await study(harness, client)
        data_ws = await _published_data(harness, client, s)
        design_ws = await workspace(client, s, kind="design", name="Design")

        # a question still a draft
        question_ws = await workspace(client, s, kind="question", name="Questions")
        ref = await make_object(harness, question_ws["id"], "question")
        async with harness.app.state.session_factory() as db:
            row = await db.scalar(select(StudyRecord).where(StudyRecord.object_id == ref["id"]))
            row.payload = {**row.payload, "data": QUESTION}
            row.status = "draft"
            await db.commit()
        refused = await _design(
            client, s, design_ws, data_ws, question={"object_id": ref["id"], "version": 1}
        )
        assert refused.status_code == 409, refused.text
        assert refused.json()["error"]["reason"] == "INPUT_NOT_OFFICIAL"

        # a data Workspace with nothing published
        dataset = await _upload(client, s, bank(seed=9), "Bank 2")
        intake = await _intake(client, s, dataset)
        raw_ws = await _opened(client, s, intake["id"], "predict_or_test", outcome="y", name="Raw")
        unpublished = await _design(client, s, design_ws, raw_ws)
        assert unpublished.status_code == 409, unpublished.text
        assert unpublished.json()["error"]["reason"] == "INPUT_NOT_OFFICIAL"

        # a route of a design Workspace on another kind
        wrong = await client.get(f"{s.base}/{data_ws['id']}/design/designs")
        assert (
            wrong.status_code == 409 and wrong.json()["error"]["code"] == "NOT_A_DESIGN_WORKSPACE"
        )


async def test_a_confirmation_on_sealed_rows_held_or_opened_is_not_approved(harness: Harness):
    """Sealed rows confirm once: a submitted confirmation is not locked while another locked
    design holds them, nor once they were opened after it was submitted."""
    async with harness.client() as client:
        s = await study(harness, client)
        data_ws = await _published_data(harness, client, s)
        design_ws = await workspace(client, s, kind="design", name="Design")
        workspace_id, me = UUID(design_ws["id"]), UUID(s.session["user"]["id"])
        urls = []
        for _ in range(2):
            design = (await _design(client, s, design_ws, data_ws)).json()["data"]
            urls.append(f"{_base(s, design_ws)}/{design['id']}")
            put = await client.put(
                f"{urls[-1]}/decisions",
                json={"decisions": {**DECISIONS, "level": "confirmation"},
                      "base_seq": design["base_seq"]},
                headers=s.headers,
            )  # fmt: skip
            plan = put.json()["data"]["protocol"]
            assert plan["level"] == "confirmation" and plan["data"]["sealed"]["spent"] is False
            async with study_writes(harness.app.state, workspace_id) as db:
                await objects.create_object(
                    db, await db.get(Workspace, workspace_id), object_kind="design.protocol",
                    object_id=design["id"], status="proposed", actor_kind="user", actor_user_id=me,
                    data={"protocol": plan, "warnings": [], "after_lock": False},
                )  # fmt: skip
        first, url = urls
        # the approval of the plan covers its final check, as its page said it
        page = (await client.get(first)).json()["data"]
        shown = page["final_check"]
        locked = await client.post(
            f"{first}/approve", headers=s.headers,
            json={"final_check": shown, "version": page["versions"][-1]["version"]},
        )  # fmt: skip
        assert locked.status_code == 200, locked.text
        (kept,) = [r.payload["data"]["final_check"]
                   for r in await records(harness, design_ws["id"])
                   if "final_check" in (r.payload.get("data") or {})]  # fmt: skip
        assert kept["said"] == shown and kept["by"] == str(me)
        taken = await _vote(client, url, s.headers)
        assert taken.status_code == 409, taken.text
        assert taken.json()["error"]["code"] == "SEALED_HELD"
        shown = (await client.get(url)).json()["data"]["submit_blockers"]
        assert [p["code"] for p in shown] == ["SEALED_HELD"]
        async with study_writes(harness.app.state, workspace_id) as db:
            await append_record(
                db, workspace_id, kind="execution.seal_opened", actor_kind="user",
                actor_user_id=me, payload={"seal_id": plan["data"]["sealed"]["id"]},
            )  # fmt: skip
        opened = await _vote(client, url, s.headers)
        assert opened.status_code == 409, opened.text
        assert opened.json()["error"]["code"] == "SEALED_OPENED"
        assert (await client.get(url)).json()["data"]["status"] == "proposed"


async def test_only_the_designer_the_assignee_or_the_manager_change_a_design(harness: Harness):
    """A researcher who is neither the designer nor assigned the question may read the design
    but not change it; once the Project Manager assigns the question to them they
    may; approving, returning and assigning stay the Project Manager's (403)."""
    from tests.helpers.identity import login, mutation_headers
    from tests.helpers.projects import add_member

    async with harness.client() as client, harness.client() as other:
        s = await study(harness, client)
        data_ws = await _published_data(harness, client, s)
        design_ws = await workspace(client, s, kind="design", name="Design")
        made = await _design(client, s, design_ws, data_ws)
        assert made.status_code == 201, made.text
        design = made.json()["data"]
        url = f"{_base(s, design_ws)}/{design['id']}"

        member = await login(harness, other, uid="member", email="member@example.com")
        await add_member(client, s.session, s.project["id"], "member@example.com", "researcher")
        headers = mutation_headers(member["csrf_token"])

        seen = await other.get(url)
        assert seen.status_code == 200, seen.text
        refused = await other.put(
            f"{url}/decisions",
            json={"decisions": DECISIONS, "base_seq": design["base_seq"]},
            headers=headers,
        )
        assert refused.status_code == 403, refused.text
        error = refused.json()["error"]
        assert error["code"] == "DESIGN_NOT_YOURS" and error["reason"] == "NOT_YOUR_DESIGN"
        for action in ("approve", "return"):
            body = {"reason": "Not the member's call to make here.", "version": 1}
            denied = await other.post(f"{url}/{action}", json=body, headers=headers)
            assert denied.status_code == 403, denied.text
            why = {"approve": "ROLE_REQUIRED", "return": "DESIGN_NOT_YOURS"}[action]
            assert denied.json()["error"]["code"] == why
        denied = await other.post(
            f"{s.base}/{design_ws['id']}/design/assignments",
            json={"question_key": "q-1:1", "assignee_user_id": member["user"]["id"]},
            headers=headers,
        )
        assert denied.status_code == 403 and denied.json()["error"]["code"] == "ROLE_REQUIRED"

        listed = await client.get(_base(s, design_ws))
        key = listed.json()["data"][0]["question"]["key"]
        assigned = await client.post(
            f"{s.base}/{design_ws['id']}/design/assignments",
            json={"question_key": key, "assignee_user_id": member["user"]["id"]},
            headers=s.headers,
        )
        assert assigned.status_code == 201, assigned.text
        assignments = await client.get(f"{s.base}/{design_ws['id']}/design/assignments")
        assert [a["question_key"] for a in assignments.json()["data"]] == [key]
        standard = await client.get(f"{s.base}/{design_ws['id']}/design/standard")
        assert standard.json()["data"]["id"] == "ed-1.2"
        allowed = await other.put(
            f"{url}/decisions",
            json={"decisions": DECISIONS, "base_seq": design["base_seq"]},
            headers=headers,
        )
        assert allowed.status_code == 200, allowed.text
        assert allowed.json()["data"]["protocol"]["level"] == "exploration"

        # who works on the plan takes a submission back: a vote on it then changes nothing
        async def submitted() -> int:
            view = (await client.get(url)).json()["data"]
            async with study_writes(harness.app.state, UUID(design_ws["id"])) as db:
                held = await db.get(Workspace, UUID(design_ws["id"]), with_for_update=True)
                row = await objects.create_object(
                    db, held, object_kind=design_service.KIND, object_id=design["id"],
                    status="proposed", actor_kind="user", actor_user_id=UUID(member["user"]["id"]),
                    data={"protocol": view["protocol"]},
                )  # fmt: skip
                return row.version

        first = await submitted()
        back = await other.post(
            f"{url}/return", json={"reason": "One more look.", "version": first}, headers=headers
        )
        assert back.status_code == 200, back.text
        assert back.json()["data"]["versions"][-1]["taken_back"] is True
        assert back.json()["data"]["status"] == "rejected"
        voted = await client.post(f"{url}/approve", json={"version": first}, headers=s.headers)
        assert voted.status_code == 409 and "NOT_SUBMITTED" in voted.text
        await submitted()
        for action in ("approve", "return"):  # read before it was taken back and sent again
            late = await client.post(
                f"{url}/{action}", json={"version": first, "reason": "late"}, headers=s.headers
            )
            assert late.status_code == 409 and late.json()["error"]["code"] == "STALE", late.text
        assert (await client.get(url)).json()["data"]["status"] == "proposed"


async def _decided(harness, client, s, **decisions):
    data_ws = await _published_data(harness, client, s)

    async def build():
        design_ws = await workspace(client, s, kind="design", name="Design")
        design = (await _design(client, s, design_ws, data_ws)).json()["data"]
        url = f"{_base(s, design_ws)}/{design['id']}"
        put = await client.put(
            f"{url}/decisions",
            json={"decisions": {**DECISIONS, **decisions}, "base_seq": design["base_seq"]},
            headers=s.headers,
        )
        view = put.json()["data"]
        dev = await client.put(
            f"{url}/deviations", json={"deviations": FAST, "base_seq": view["base_seq"]},
            headers=s.headers,
        )  # fmt: skip
        return design_ws, url, dev.json()["data"]

    key = ("decided", repr(sorted(decisions.items())))
    return data_ws, *await harness.remembered(client, key, build)


BROKEN = "def build(config_id, seed):\n    raise ValueError('no model')\n"


async def test_a_run_function_is_checked_and_each_failed_run_counted(harness: Harness):
    async with harness.client() as client:
        s = await study(harness, client)
        _, _, url, view = await _decided(harness, client, s)
        harness.app.state.design_auto_fix = False  # the researcher fixes it here, by hand

        # text that reaches the files or a pickle is refused before it runs
        sneaky = "import os\nimport pickle\n\n" + BROKEN
        refused = await client.put(
            f"{url}/run-function",
            json={"source": sneaky, "base_seq": view["base_seq"]},
            headers=s.headers,
        )
        assert refused.status_code == 422, refused.text
        error = refused.json()["error"]
        assert error["reason"] == "RUN_FUNCTION_MISMATCH" and len(error["details"]) == 2

        put = await client.put(
            f"{url}/run-function",
            json={"source": BROKEN, "base_seq": view["base_seq"]},
            headers=s.headers,
        )
        assert put.status_code == 200, put.text
        assert put.json()["data"]["run_function"]["by"] == "user"
        for attempt in (1, 2):
            view = await _dry_run(harness, client, s, url)
            dry = view["protocol"]["dry_run"]
            assert dry["status"] == "failed" and dry["attempt"] == attempt
            assert all(c["error"] == "ValueError" and c["line"] == 2 for c in dry["configs"])
        assert any(p["code"] == "DRY_RUN_FAILED" for p in view["submit_blockers"])

        # back to the platform's run function: a new plan, a new budget
        back = await client.put(
            f"{url}/run-function", json={"source": None, "base_seq": view["base_seq"]},
            headers=s.headers,
        )  # fmt: skip
        view = back.json()["data"]
        assert view["run_function"]["by"] == "platform" and view["dry_run"]["attempts"] == 0
        codes = {p["code"] for p in view["submit_blockers"]}  # it waits for a rehearsal of its own
        assert "DRY_RUN_REQUIRED" in codes and "DRY_RUN_FAILED" not in codes


async def test_the_critique_without_an_independent_model_is_a_stated_limit(harness: Harness):
    async with harness.client() as client:
        s = await study(harness, client)
        _, _, url, _ = await _decided(harness, client, s)
        harness.app.state.workspace_models = lambda role: s.model  # the critic is the assistant
        done = await client.post(f"{url}/critique", headers=s.headers)
        assert done.status_code == 200, done.text
        critique = done.json()["data"]["protocol"]["critique"]
        assert critique["independent"] is False
        (item,) = [i for i in critique["items"] if i["id"] == "code:independent"]
        assert item["resolution"] == "limit" and item["ref"] == "CRITIC_NOT_INDEPENDENT"
        assert any("Not reviewed independently" in x for x in done.json()["data"]["limits"])


async def test_a_review_that_fails_twice_is_a_stated_limit_and_a_later_one_counts(harness: Harness):
    """The reviewer's model did not answer: nothing was kept, and the plan could not be locked."""
    async with harness.client() as client:
        s = await study(harness, client)
        _, _, url, _ = await _decided(harness, client, s)
        critic = await _critic(harness, s, [])  # no reply left: every turn fails
        first = await client.post(f"{url}/critique", headers=s.headers)
        assert first.status_code == 503, first.text
        second = await client.post(f"{url}/critique", headers=s.headers)
        assert second.status_code == 200, second.text
        view = second.json()["data"]
        assert view["protocol"]["critique"]["independent"] is False
        assert any("Not reviewed independently" in x for x in view["limits"])
        assert not any(p["field"] == "critique" for p in view["submit_blockers"])
        critic.extend([[assistant_message("Nothing to add.")]])
        read = await client.post(f"{url}/critique", headers=s.headers)
        assert read.status_code == 200, read.text
        view = read.json()["data"]
        assert not any("Not reviewed independently" in x for x in view["limits"])


async def test_a_rule_code_finds_broken_holds_the_plan_until_the_plan_changes(
    harness: Harness, monkeypatch
):
    broken = [True]
    monkeypatch.setattr("logos_design.critique.fails", lambda *_: broken[0])
    async with harness.client() as client:
        s = await study(harness, client)
        _, _, url, _ = await _decided(harness, client, s)
        note = _point("The income column may be filled in after the call.",
                      rule="no_leaking_columns")  # fmt: skip
        critic = await _critic(harness, s, [
            [function_call("review_point", note, call_id="n1")],
            [assistant_message("Noted.")],
        ])  # fmt: skip
        done = await client.post(f"{url}/critique", headers=s.headers)
        view = done.json()["data"]
        (item,) = _critic_items(view)
        answer_url = f"{url}/critique/{item['id']}"

        def stops(view):
            return [p for p in view["submit_blockers"] if p["field"] == item["id"]]

        async def answered(resolution, view):
            return await client.put(
                answer_url, headers=s.headers,
                json={"resolution": resolution, "reason": "It is out.",
                      "base_seq": view["base_seq"]},
            )  # fmt: skip

        assert item["blocking"] is True and stops(view)[0]["code"] == "CRITIQUE_BLOCKING"
        limit = await answered("limit", view)
        assert limit.status_code == 422 and limit.json()["error"]["reason"] == "CRITIQUE_BLOCKING"
        # a word for a repair lifts nothing; the plan does, as code reads it
        said = await answered("fixed", view)
        assert said.status_code == 200 and stops(said.json()["data"])
        broken[0] = False
        view = (await client.get(url)).json()["data"]
        assert not stops(view)
        assert any("nobody checked it again" in x for x in view["limits"])
        # an answer starts no review: it goes with the plan as nobody checked it
        read = await client.post(f"{url}/critique", headers=s.headers)
        assert read.status_code == 200 and len(critic.calls) == 2, read.text
        # what the lock rests on was read with the plan: the outcome with no group beside it
        assert "exploration rows, pooled" in str(critic.calls[0].input)


async def test_design_reviews_respect_the_frozen_project_budget(harness: Harness):
    async with harness.client() as client:
        s = await study(harness, client)
        _, _, url, _ = await _decided(harness, client, s)
        async with harness.factory() as db:
            db.add(
                BudgetAccount(
                    project_id=UUID(s.project["id"]),
                    state="frozen",
                    purged_credits=0,
                    kept_credits=0,
                )
            )
            await db.commit()
        refused = await client.post(f"{url}/critique", headers=s.headers)
        assert refused.status_code == 409, refused.text
        assert refused.json()["error"]["code"] == "ACCOUNT_FROZEN"


def _two_hypotheses(data_ws: str, clean: str, sha: str) -> dict:
    doc = _design_input(data_ws, clean, sha)
    second = {
        **doc["hypotheses"][0],
        "id": "H2",
        "statement": "Clients with a higher income say yes more often.",
        "contrast": {
            "kind": "groups",
            "groups": {
                "a": [{"column": "income", "op": ">=", "value": 3000}],
                "b": [{"column": "income", "op": "<", "value": 3000}],
                "a_label": "Higher income",
                "b_label": "Lower income",
            },
            "text": "Higher against lower income",
        },
        "rivals": [],
    }
    doc["hypotheses"].append(second)
    return doc


@pytest.mark.slow
async def test_a_comparison_of_groups_passes_its_rehearsal(harness: Harness):
    """A comparison of groups hands Execution a registered program: the dry run runs that very
    program on the twin, through Execution's registry, and keeps only whether it computes."""
    from management.workspace.design.toolkit import design_toolkit

    async with harness.client() as client:
        s = await study(harness, client)
        data_ws = await _published_data(harness, client, s)
        design_ws = await workspace(client, s, kind="design", name="Design")
        first = (await _design(client, s, design_ws, data_ws)).json()["data"]
        stored = next(
            r for r in await records(harness, design_ws["id"]) if r.object_id == first["id"]
        )
        data = stored.payload["data"]["data"]
        doc = _design_input(data_ws["id"], data["clean_version_id"], data["clean_sha256"])
        made = await client.post(
            f"{_base(s, design_ws)}/from-input",
            json={"title": "Groups", "hypothesis_id": "H1", "input": doc},
            headers=s.headers,
        )
        view = made.json()["data"]
        url = f"{_base(s, design_ws)}/{view['id']}"
        put = await client.put(
            f"{url}/decisions",
            json={"decisions": {**view["decisions"], "sesoi": 0.1}, "base_seq": view["base_seq"]},
            headers=s.headers,
        )
        assert put.status_code == 200, put.text
        # the platform's own sandbox: groups are compared by libraries the other one never calls
        if (found := sandbox.client_and_options(SimpleNamespace())) is None:
            pytest.skip("no Docker sandbox image here")
        harness.app.state.workspace_sandbox = lambda: found
        view = await _dry_run(harness, client, s, url)
        assert view["protocol"]["dry_run"]["status"] == "passed"

        harness.app.state.workspace_toolkits = {"design": design_toolkit}
        s.model.extend(
            [
                [function_call("design_read", {"design_id": view["id"]}, call_id="read-run")],
                [assistant_message("I read the design and its dry run.")],
            ]
        )
        asked = await client.post(
            f"{s.base}/{design_ws['id']}/ask",
            json={"text": "What counts as an event?"},
            headers=s.headers,
        )
        assert asked.status_code == 202, asked.text
        await settle(harness)
        (output,) = [
            item["output"]
            for item in s.model.calls[-1].input
            if isinstance(item, dict)
            and item.get("call_id") == "read-run"
            and item["type"] == "function_call_output"
        ]
        context = json.loads(json.loads(output)["design"])
        assert context["outcome"] == {"column": "y", "kind": "binary", "positive_class": "yes"}
        assert context["dry_run"]["data"] == {
            "part": "exploration part",
            "rows": 240,
            "sealed_rows_untouched": 60,
            "outcome_shuffled": True,
        }


async def test_a_project_asking_for_review_before_lock_refuses_an_unreviewed_plan(
    harness: Harness,
):
    from management.workspace import objects
    from management.workspace.design.service import KIND
    from management.workspace.models import Workspace
    from management.workspace.record import study_writes

    async with harness.client() as client:
        s = await study(harness, client)
        _, design_ws, url, view = await _decided(harness, client, s)
        asked = await client.patch(
            f"{s.base.removesuffix('/workspaces')}/settings/review",
            json={"version": 0, "values": {"before_lock": True}}, headers=s.headers,
        )  # fmt: skip
        assert asked.status_code == 200, asked.text
        # known before it is submitted, by the same rule that refuses the lock
        now = (await client.get(url)).json()["data"]
        assert "REVIEW_REQUIRED" in [p["code"] for p in now["submit_blockers"]]
        # submitted with the critique of the assistant's own model: not independent
        async with study_writes(harness.app.state, UUID(design_ws["id"])) as db:
            held = await db.get(Workspace, UUID(design_ws["id"]), with_for_update=True)
            protocol = {**view["protocol"], "critique": {"plan_hash": "x", "independent": False}}
            await objects.create_object(
                db, held, object_kind=KIND, object_id=view["id"], status="proposed",
                actor_kind="user", actor_user_id=UUID(s.session["user"]["id"]),
                data={"protocol": protocol, "warnings": [], "after_lock": False},
            )  # fmt: skip
        refused = await _vote(client, url, s.headers)
        assert refused.status_code == 409, refused.text
        assert refused.json()["error"]["code"] == "REVIEW_REQUIRED"
        relaxed = await client.patch(
            f"{s.base.removesuffix('/workspaces')}/settings/review",
            json={"version": 1, "values": {"before_lock": False}}, headers=s.headers,
        )  # fmt: skip
        assert relaxed.status_code == 200, relaxed.text
        approved = await _vote(client, url, s.headers)
        assert approved.status_code == 200, approved.text


@pytest.mark.parametrize("status", [429, 503])
async def test_a_busy_model_provider_is_said_with_when_to_try_again(harness: Harness, status: int):
    async with harness.client() as client:
        s = await study(harness, client)
        _, _, url, _ = await _decided(harness, client, s)
        calls = []

        def provider(request: httpx2.Request) -> httpx2.Response:
            calls.append(request)
            return httpx2.Response(status, headers={"retry-after": "180"}, json={})

        refusals: dict = {}
        critic = build_model(
            AgentConfig(base_url="http://provider.test/v1", model="critic-model", api_key="k"),
            http_client=watched_client(refusals, transport=httpx2.MockTransport(provider)),
        )
        critic.refusals = refusals
        assistant = s.model
        harness.app.state.workspace_models = lambda role: (
            critic if role == Role.CRITIC else assistant
        )
        done = await client.post(f"{url}/critique", headers=s.headers)
        assert done.status_code == 503, done.text
        assert done.headers["retry-after"] == "180"
        assert done.json()["error"]["code"] == "AI_SERVICE_BUSY"
        assert done.json()["message"] == "The AI service is busy. Try again in about 3 minutes."
        assert len(calls) == 1
        stored = (await client.get(url)).json()["data"]["protocol"]["critique"]
        assert stored["model"] is None  # nothing was recorded
