"""A design Workspace through the API: a design is made on a question and
on the published handoff of a data Workspace, the researcher's decisions are recorded and the
standard fills the Protocol, a submission is refused while anything blocks it, the Project
Manager approves (and locks) or returns it; a question not approved, a handoff not published, a
stale write, a member not assigned and a design not a design Workspace are refused by their
codes; no route returns a row of data."""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from types import SimpleNamespace
from uuid import UUID

import pytest
from agents.testing import ScriptedModel, assistant_message, function_call
from logos_agent import Role
from sqlalchemy import select

from management.research.models import BudgetAccount
from management.workspace import objects
from management.workspace.design import initiative
from management.workspace.design import service as design_service
from management.workspace.design.routes import settle_reviews
from management.workspace.design.run import design_jobs
from management.workspace.models import StudyRecord, Workspace
from management.workspace.record import append_record, study_reads, study_writes
from tests.helpers.harness import Harness
from tests.integration.workspace.helpers import (
    RAW_VALUE,
    agent_session,
    make_object,
    records,
    settle,
    study,
    turn,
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


@pytest.fixture(autouse=True)
def _agents_read_on_request(harness: Harness):
    """The agents read a new design at once on a running platform; here they read only when a
    test asks them, so scripted models answer the turns each test makes."""
    harness.app.state.design_auto_review = False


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
    """The SDK's local sandbox stands in for Docker: the same harness, scorer and run function,
    run as the sandbox runs them, in a folder of its own. The SDK has no local sandbox on
    Windows: there the Docker sandbox the platform uses runs them, or the test is skipped."""
    if sys.platform == "win32":
        from types import SimpleNamespace

        from management.workspace.sandbox import client_and_options

        found = client_and_options(SimpleNamespace())
        if found is None:
            pytest.skip("no local sandbox on Windows and no Docker sandbox image")
        harness.app.state.workspace_sandbox = lambda: found
        return
    from agents.sandbox.sandboxes.unix_local import (
        UnixLocalSandboxClient,
        UnixLocalSandboxClientOptions,
    )

    harness.app.state.workspace_sandbox = lambda: (
        UnixLocalSandboxClient(),
        UnixLocalSandboxClientOptions(),
    )


async def _dry_run(harness, client, s, url: str) -> dict:
    started = await client.post(f"{url}/dry-run", headers=s.headers)
    assert started.status_code == 202, started.text
    await design_jobs(harness.app.state).settle()
    view = (await client.get(url)).json()["data"]
    return view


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


async def test_a_confirmation_rehearses_its_scoring_and_keeps_only_the_noise(harness: Harness):
    """The power of a design that opens the sealed rows: its own scoring run once inside the
    development rows. The size of the difference never reaches the record."""
    async with harness.client() as client:
        s = await study(harness, client)
        data_ws = await _published_data(harness, client, s)
        design_ws = await workspace(client, s, kind="design", name="Design")
        _local_sandbox(harness)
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


async def _waits_for(harness, ws) -> str:
    async with study_reads(harness.app.state) as db:
        held = await db.get(Workspace, UUID(ws["id"]))
        found = await initiative.stands(harness.app.state, db, held)
    return found.what


async def test_the_main_flow_from_a_draft_to_a_locked_protocol(harness: Harness):
    async with harness.client() as client:
        s = await study(harness, client)
        data_ws = await _published_data(harness, client, s)
        design_ws = await workspace(client, s, kind="design", name="Design")
        _local_sandbox(harness)

        made = await _design(client, s, design_ws, data_ws)
        assert made.status_code == 201, made.text
        design = made.json()["data"]
        assert design["status"] == "draft"
        assert design["question"]["external"] is True
        assert design["data"]["outcome"] == "y" and design["data"]["outcome_kind"] == "binary"
        assert design["protocol"] is None
        assert design["stale"] == {"question": False, "data": False}
        assert RAW_VALUE not in made.text  # names, counts and states only
        url = f"{_base(s, design_ws)}/{design['id']}"

        # a malformed decision is refused; one the standard does not allow comes back by its code
        malformed = await client.put(
            f"{url}/decisions",
            json={"decisions": {**DECISIONS, "sesoi": -1}, "base_seq": design["base_seq"]},
            headers=s.headers,
        )
        assert malformed.status_code == 422, malformed.text
        assert malformed.json()["error"]["reason"] == "DECISION_INVALID"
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
            "SUBMISSION_NOT_READY",
        ]  # dry run, critique, statement

        # a deviation from the standard, with its reason (the tests run faster without tuning)
        dev = await client.put(
            f"{url}/deviations",
            json={"deviations": FAST, "base_seq": view["base_seq"]},
            headers=s.headers,
        )
        assert dev.status_code == 200, dev.text
        assert dev.json()["data"]["protocol"]["validation"]["tuning"] == "none"

        # each build of the plan is recorded part by part, for the screen to show
        rows = await records(harness, design_ws["id"])
        build_id = [r for r in rows if r.kind == "design.build_started"][-1].payload["build_id"]
        of_build = [r for r in rows if r.payload.get("build_id") == build_id]
        parts = [r.payload for r in of_build if r.kind == "design.build_step"]
        assert [p["step"] for p in parts][:3] == ["inputs", "estimand", "variables"]
        assert parts[-1]["step"] == "report" and all(p["line"] for p in parts)
        assert [r.kind for r in of_build].count("design.built") == 1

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
        from logos_design.explain import STEPS

        assert [x["step"] for x in view["steps"]] == list(STEPS)
        estimand = view["protocol"]["estimand"]
        assert estimand["claim"] == "predictive" and estimand["population"]
        assert {v["use"] for v in view["protocol"]["variables"]} >= {"outcome", "feature"}
        assert view["protocol"]["strategy"]["split"] and view["protocol"]["if_then"]
        # what ran on what, in the record and on the stream: the data, the code, the sandbox
        prov = dry["provenance"]
        assert prov["data"]["rows"] == 240 and prov["data"]["part"] == "exploration part"
        assert prov["data"]["sealed_rows_untouched"] == 60
        assert (
            prov["data"]["outcome_shuffled_with_seed"] and len(prov["data"]["table_sha256"]) == 64
        )
        assert "y" in prov["data"]["columns"] and RAW_VALUE not in str(prov)
        assert set(prov["code"]) == {"harness.py", "score.py", "runfn.py", "plan.json"}
        assert prov["hashes_checked"]["score.py"] == prov["code"]["score.py"]
        steps = [r.payload["step"] for r in await records(harness, design_ws["id"])
                 if r.kind == "design.dry_run_step"]  # fmt: skip
        assert steps == ["data", "sandbox", "harness", "scorer"]

        # the critic reads the Protocol alone and notes one problem
        await _critic(
            harness,
            s,
            [
                [
                    function_call(
                        "design_critique_note",
                        {
                            "ref": "SAP 27f",
                            "text": "Without tuning, the models may be compared at poor settings.",
                            "verdict": "limit",
                        },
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
        assert items["critic:1"]["resolution"] is None
        dev_item = items["code:deviation:validation.tuning"]
        assert dev_item["resolution"] == "limit"  # its reason was given with the deviation
        twice = await client.post(f"{url}/critique", headers=s.headers)
        assert twice.status_code == 200 and twice.json()["data"]["critique"]["runs"] == 1

        answered = await client.put(
            f"{url}/critique/critic:1",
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

        assert "lock it" in await _waits_for(harness, design_ws)
        submitted = await client.post(f"{url}/submit", headers=s.headers)
        assert "the project manager approves" in await _waits_for(harness, design_ws)
        assert submitted.status_code == 200, submitted.text
        assert submitted.json()["data"]["status"] == "proposed"
        assert submitted.json()["data"]["steps"][-1]["state"] == "waiting"
        # a submitted design waits: it cannot change
        frozen = await client.put(
            f"{url}/statement",
            json={"statement": STATEMENT, "base_seq": submitted.json()["data"]["base_seq"]},
            headers=s.headers,
        )
        assert frozen.status_code == 409 and frozen.json()["error"]["code"] == "DESIGN_SUBMITTED"

        # the Project Manager returns it with a reason, then approves the next submission
        returned = await client.post(
            f"{url}/return", json={"reason": "State the calibration check too."}, headers=s.headers
        )
        assert returned.status_code == 200, returned.text
        assert returned.json()["data"]["status"] == "rejected"
        again = await client.post(f"{url}/submit", headers=s.headers)
        assert again.status_code == 200, again.text
        # four eyes: with another Project Manager in the project, the designer does not approve
        from tests.helpers.identity import login, mutation_headers
        from tests.helpers.projects import add_member

        async with harness.client() as other:
            pm = await login(harness, other, uid="pm2", email="pm2@example.com")
            await add_member(
                client, s.session, s.project["id"], "pm2@example.com", "project_manager"
            )
            approved = await other.post(
                f"{url}/approve", headers=mutation_headers(pm["csrf_token"])
            )
        assert approved.status_code == 200, approved.text
        locked = approved.json()["data"]
        assert locked["versions"][-1]["self_approved"] is False
        assert locked["status"] == "committed"
        assert locked["steps"][-1]["state"] == "done"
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

        # what it hands on, in the shared contract the run's design stage also publishes
        from logos_contract.artifacts import ExperimentIndex
        from logos_contract.erp import ErpSection, section_hash

        handed = await client.get(f"{url}/handoff")
        assert handed.status_code == 200, handed.text
        body = handed.json()["data"]
        index = ExperimentIndex.model_validate(body["experiment_index"])
        assert index.plan_sha256 == lock and index.experiments[0].metrics[0] == "average_precision"
        assert index.experiments[0].type == "controlled_experiment"
        found = {x["key"]: ErpSection.model_validate(x) for x in body["sections"]}
        assert set(found) == {"protocol", "design"}
        for section in found.values():
            assert section.sha256 == section_hash(section.content)
        (hypothesis,) = found["protocol"].content["hypotheses"]
        assert hypothesis["estimand"]["population"] and hypothesis["claim_type"] == "predictive"
        assert hypothesis["decision_rule"]["sesoi"] == 0.02
        assert found["protocol"].content["lock"]["hash"] == lock
        assert found["design"].content["design_diagnosis"]["method"] == "twin_folds"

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
        tex = await client.get(f"{url}/export/tex")
        assert tex.status_code == 200 and "\\section{Leakage checks" in tex.text
        assert "attachment" in tex.headers["content-disposition"]
        book = await client.get(f"{url}/export/ipynb")
        assert book.status_code == 200 and book.json()["nbformat"] == 4
        # the page the platform shows is the locked plan, section for section with the PDF's source
        page = await client.get(f"{url}/document")
        assert page.status_code == 200, page.text
        doc = page.json()["data"]
        assert doc["locked"] and doc["lock_hash"] == lock
        assert [line[9:-1] for line in tex.text.splitlines() if line.startswith("\\section{")] == [
            sec["title"] for sec in doc["sections"]
        ]
        # the one page of the person who locks it is served with the design
        one_page = (await client.get(url)).json()["data"]["brief"]
        assert [sec["id"] for sec in one_page["sections"]][:2] == ["does", "reads"]
        pdf = await client.get(f"{url}/export/pdf")
        assert pdf.status_code in (200, 503), pdf.text
        if pdf.status_code == 503:
            assert pdf.json()["error"]["code"] == "PDF_UNAVAILABLE"
        else:
            assert pdf.content.startswith(b"%PDF")

        # every step is in the Study Record, and no row of data is
        rows = await records(harness, design_ws["id"])
        kinds = [r.kind for r in rows]
        for kind in (
            "design.decided",
            "design.deviation",
            "design.dry_run_started",
            "design.dry_run",
            "design.critique",
            "design.critique_answered",
            "design.statement",
            "object.proposed",
            "object.rejected",
            "object.approved",
            "object.committed",
        ):
            assert kind in kinds
        assert all(RAW_VALUE not in str(r.payload) for r in rows)

        # what the Workspace adds up to: every phase, takeaways led by what would break a
        # conclusion, every analysis drawable or saying why it is empty, every file made from it
        results_url = f"{s.base}/{design_ws['id']}/results"
        made = (await client.get(results_url)).json()["data"]
        o = made["overview"]
        assert [p["key"] for p in made["phases"]][0] == "estimand"
        assert made["first_screen"]["usable_for"] == "locked"
        assert o["headline"]["lock_hash"] == lock
        importance = [t["importance"] for t in o["takeaways"]]
        assert importance == sorted(importance, reverse=True)
        # a plan read on development rows has no power estimate, and says so
        power = [t["text"] for t in o["takeaways"] if t["section"] == "power"]
        assert power and all("not estimated" in t for t in power), power
        (curve,) = [a for a in o["analyses"] if a["key"] == "power_curve"]
        assert all("not estimated" in n for n in curve["notes"])
        assert all(a["rows"] or a["empty"] for a in o["analyses"])
        drawn = {a["key"]: a for a in o["analyses"]}
        assert drawn["power_curve"]["rows"] == []  # no estimate: no curve is drawn
        assert "not estimated" in drawn["power_curve"]["empty"]
        assert drawn["readings"]["rows"]
        assert drawn["leakage"]["rows"] and drawn["critique"]["rows"]
        assert all(r["outcome_shuffled"] for r in drawn["rehearsal"]["rows"])
        one = await client.get(f"{results_url}/analyses/readings")
        assert one.status_code == 200 and one.json()["data"]["rows"], one.text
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


async def test_a_design_is_made_from_a_standard_input(harness: Harness):
    """A document of the Design Input Standard makes a design: the data version it names is
    pinned, the hypothesis is the question, the researcher's words are the first decisions, the
    suggested margin a proposal; a missing field and another data version are refused by name."""
    async with harness.client() as client:
        s = await study(harness, client)
        data_ws = await _published_data(harness, client, s)
        design_ws = await workspace(client, s, kind="design", name="Design")
        first = (await _design(client, s, design_ws, data_ws)).json()["data"]
        stored = next(
            r for r in await records(harness, design_ws["id"]) if r.object_id == first["id"]
        )
        data = stored.payload["data"]["data"]
        clean, sha = data["clean_version_id"], data["clean_sha256"]
        standard = await client.get(f"{s.base}/{design_ws['id']}/design/input-standard")
        assert standard.json()["data"]["id"] == "logos.design-input/1.0"
        url = f"{_base(s, design_ws)}/from-input"
        body = {"title": "From input", "hypothesis_id": "H1"}
        made = await client.post(
            url,
            json={**body, "input": _design_input(data_ws["id"], clean, sha)},
            headers=s.headers,
        )
        assert made.status_code == 201, made.text
        view = made.json()["data"]
        assert view["decisions"]["population"] == "Clients reached by the campaign"
        # the input asks for confirmation (a theory), but the data stage holds these columns at
        # exploration: the design starts at the level the data allow
        assert view["decisions"]["level"] == view["protocol"]["ceiling"]["level"]
        # the level asked for is kept, and the one filled in is not recorded as the person's
        assert view["protocol"]["level_asked"] == "confirmation"
        level = next(c for c in view["protocol"]["choices"] if c["field"] == "level")
        assert (level["value"], level["set_by"]) == (view["decisions"]["level"], "platform")
        assert view["decisions"]["primary_metric"] == "risk_difference"
        assert view["decisions"].get("sesoi") is None  # the margin waits for the researcher
        assert any(x["field"] == "sesoi" and x["value"] == 0.1 for x in view["suggestions"])
        protocol = view["protocol"]
        assert protocol["estimand"]["direction"] == "increase"
        assert protocol["diagnosis"]["method"] == "analytic"
        assert any(f["source"] == "rival" for f in protocol["forks"])
        income = next(c for c in view["data"]["columns"] if c["name"] == "income")
        assert income["timing_open"] is True  # the input tightened the data facts
        assert view["question"]["external"] is True

        missing = _design_input(data_ws["id"], clean, sha, outcome=None)
        refused = await client.post(url, json={**body, "input": missing}, headers=s.headers)
        assert refused.status_code == 409
        assert refused.json()["error"]["code"] == "INPUT_INCOMPLETE"
        assert refused.json()["error"]["details"][0]["field"] == "hypotheses.outcome"
        other = await client.post(
            url,
            json={**body, "input": _design_input(data_ws["id"], clean, "b" * 64)},
            headers=s.headers,
        )
        assert other.status_code == 409 and other.json()["error"]["code"] == "INPUT_DATA_MISMATCH"
        bad = await client.post(
            url, json={**body, "input": {"schema": "logos.design-input/1.0"}}, headers=s.headers
        )
        assert bad.status_code == 422 and bad.json()["error"]["code"] == "INPUT_INVALID"

        # the results of the Workspace: both designs, neither locked, each named in its rows
        results_url = f"{s.base}/{design_ws['id']}/results"
        made = (await client.get(results_url)).json()["data"]
        o = made["overview"]
        assert [p["key"] for p in made["phases"]][0] == "estimand"
        assert made["first_screen"]["usable_for"] is None
        assert o["headline"]["design_id"] == view["id"] and o["headline"]["work"]["designs"] == 2
        importance = [t["importance"] for t in o["takeaways"]]
        assert importance == sorted(importance, reverse=True)
        texts = [t["text"] for t in o["takeaways"]]
        assert any("no plan yet" in t for t in texts) and any("not locked" in t for t in texts)
        assert all(a["rows"] or a["empty"] for a in o["analyses"])
        drawn = {a["key"]: a for a in o["analyses"]}
        assert {r["design"] for r in drawn["readings"]["rows"]} == {"From input"}
        assert drawn["rehearsal"]["empty"]  # no dry run: it says so, it is not left out
        # the question only suggested a smallest difference and nobody set one: power is not
        # judged against it, and what the design can find is still said
        power = [t["text"] for t in o["takeaways"] if t["section"] == "power"]
        assert any("Power not assessed: no smallest difference" in t for t in power), power
        assert any("finds 80% of the time" in t for t in power), power
        assert not o["failed"]
        asked = {r["field"]: r["state"] for r in o["comparisons"]["question_and_design"]}
        assert asked["outcome"] == "kept"
        for f in o["take_away"]:
            got = await client.get(f"{results_url}/files/{f['name']}")
            if f["name"] == "plan.pdf" and got.status_code == 404:
                continue  # no TeX engine here: the plan stays as its LaTeX source
            assert got.status_code == 200, (f["name"], got.text)
            assert got.content, f["name"]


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


async def test_every_reader_sees_the_plan_submit_will_see_once_the_sealed_rows_are_held(
    harness: Harness,
):
    """Another locked design holds the sealed rows: this one is an exploration for the screen, the
    list, the assistant and the submission alike."""
    from management.workspace.design.toolkit import design_toolkit

    async with harness.client() as client:
        s = await study(harness, client)
        data_ws = await _published_data(harness, client, s)
        design_ws = await workspace(client, s, kind="design", name="Design")
        design = (await _design(client, s, design_ws, data_ws)).json()["data"]
        url = f"{_base(s, design_ws)}/{design['id']}"
        put = await client.put(
            f"{url}/decisions",
            json={"decisions": {**DECISIONS, "level": "confirmation"},
                  "base_seq": design["base_seq"]},
            headers=s.headers,
        )  # fmt: skip
        plan = put.json()["data"]["protocol"]
        assert plan["level"] == "confirmation"
        async with study_writes(harness.app.state, UUID(design_ws["id"])) as db:
            other = await objects.create_object(
                db, await db.get(Workspace, UUID(design_ws["id"])), object_kind="design.protocol",
                data={"title": "First", "question": plan["question"], "data": plan["data"],
                      "data_workspace_id": data_ws["id"], "protocol": plan},
                status="committed", actor_kind="user",
                actor_user_id=UUID(s.session["user"]["id"]),
            )  # fmt: skip
        view = (await client.get(url)).json()["data"]
        assert view["sealed_held_by"] == other.object_id
        async with harness.factory() as db:
            read = await design_service.design_of(db, UUID(design_ws["id"]), design["id"])
            listed = await design_service.designs_of(db, UUID(design_ws["id"]))
        (same,) = [d for d in listed if d.object_id == design["id"]]
        context = SimpleNamespace(
            app_state=harness.app.state, workspace_id=UUID(design_ws["id"]), design_id=None,
            user_id=UUID(s.session["user"]["id"]), role="design", model="m",
        )  # fmt: skip
        (tool,) = [t for t in design_toolkit(context) if t.name == "design_read"]
        told = json.loads((await tool.fn(design["id"])).data["design"])
    levels = [
        view["protocol"]["level"],
        design_service.filled(read).protocol.level,
        design_service.filled(same).protocol.level,
    ]
    assert levels == ["exploration"] * 3
    assert "LEVEL_ABOVE_CEILING" in json.dumps(told)


async def test_a_confirmation_on_sealed_rows_held_or_opened_is_not_approved(harness: Harness):
    """Sealed rows confirm once: a submitted confirmation is not locked while another locked
    design holds them, nor once they were opened after it was submitted."""
    async with harness.client() as client:
        s = await study(harness, client)
        data_ws = await _published_data(harness, client, s)
        design_ws = await workspace(client, s, kind="design", name="Design")
        design = (await _design(client, s, design_ws, data_ws)).json()["data"]
        url, workspace_id = f"{_base(s, design_ws)}/{design['id']}", UUID(design_ws["id"])
        put = await client.put(
            f"{url}/decisions",
            json={"decisions": {**DECISIONS, "level": "confirmation"},
                  "base_seq": design["base_seq"]},
            headers=s.headers,
        )  # fmt: skip
        plan, me = put.json()["data"]["protocol"], UUID(s.session["user"]["id"])
        assert plan["level"] == "confirmation" and plan["data"]["sealed"]["spent"] is False
        async with study_writes(harness.app.state, workspace_id) as db:
            held = await db.get(Workspace, workspace_id)
            await objects.create_object(
                db, held, object_kind="design.protocol", object_id=design["id"],
                data={"protocol": plan, "warnings": [], "after_lock": False}, status="proposed",
                actor_kind="user", actor_user_id=me,
            )  # fmt: skip
            await objects.create_object(
                db, held, object_kind="design.protocol", status="committed", actor_kind="user",
                actor_user_id=me,
                data={"title": "First", "question": plan["question"], "data": plan["data"],
                      "data_workspace_id": data_ws["id"], "protocol": plan},
            )  # fmt: skip
        taken = await client.post(f"{url}/approve", headers=s.headers)
        assert taken.status_code == 409, taken.text
        assert taken.json()["error"]["code"] == "SEALED_HELD"
        async with study_writes(harness.app.state, workspace_id) as db:
            await append_record(
                db, workspace_id, kind="execution.seal_opened", actor_kind="user",
                actor_user_id=me, payload={"seal_id": plan["data"]["sealed"]["id"]},
            )  # fmt: skip
        opened = await client.post(f"{url}/approve", headers=s.headers)
        assert opened.status_code == 409, opened.text
        assert opened.json()["error"]["code"] == "SEALED_OPENED"
        assert (await client.get(url)).json()["data"]["status"] == "proposed"


async def test_two_designs_compare_by_the_researchers_decisions(harness: Harness):
    async with harness.client() as client:
        s = await study(harness, client)
        data_ws = await _published_data(harness, client, s)
        design_ws = await workspace(client, s, kind="design", name="Design")
        ids = []
        for sesoi in (0.02, 0.05):
            d = (await _design(client, s, design_ws, data_ws)).json()["data"]
            await client.put(
                f"{_base(s, design_ws)}/{d['id']}/decisions",
                json={"decisions": {**DECISIONS, "sesoi": sesoi}, "base_seq": d["base_seq"]},
                headers=s.headers,
            )
            ids.append(d["id"])
        compared = await client.get(f"{_base(s, design_ws)}/{ids[0]}/compare/{ids[1]}")
        assert compared.status_code == 200, compared.text
        fields = [d["field"] for d in compared.json()["data"]["differences"]]
        assert fields[0] == "decisions.sesoi"
        assert "analysis.rule" in fields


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
            body = {"reason": "Not the member's call to make here."} if action == "return" else None
            denied = await other.post(f"{url}/{action}", json=body, headers=headers)
            assert denied.status_code == 403, denied.text
            assert denied.json()["error"]["code"] == "ROLE_REQUIRED"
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


async def _decided(harness, client, s, **decisions):
    data_ws = await _published_data(harness, client, s)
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
    return data_ws, design_ws, url, dev.json()["data"]


async def test_a_dry_run_without_a_sandbox_fails_and_is_not_counted(harness: Harness):
    async with harness.client() as client:
        s = await study(harness, client)
        _, _, url, _ = await _decided(harness, client, s)
        harness.app.state.workspace_sandbox = lambda: None  # no Docker, no image
        view = await _dry_run(harness, client, s, url)
        dry = view["protocol"]["dry_run"]
        assert dry["status"] == "failed" and dry["rows"] == 0
        assert "No sandbox" in dry["problems"][0]["message"]
        assert view["dry_run"]["attempts"] == 0  # not counted against the fixes
        _local_sandbox(harness)
        view = await _dry_run(harness, client, s, url)
        assert view["protocol"]["dry_run"]["status"] == "passed"


BROKEN = "def build(config_id, seed):\n    raise ValueError('no model')\n"


async def test_a_run_function_is_checked_and_its_fixes_are_bounded(harness: Harness):
    async with harness.client() as client:
        s = await study(harness, client)
        _, _, url, view = await _decided(harness, client, s)
        _local_sandbox(harness)
        harness.app.state.design_auto_fix = False  # the researcher fixes it here, by hand

        # text that reads the table or scores by itself is refused before it runs
        sneaky = "import os\nfrom sklearn.metrics import roc_auc_score\n\n" + BROKEN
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
        for attempt in (1, 2, 3):  # the first run and the budget's two fixes
            view = await _dry_run(harness, client, s, url)
            dry = view["protocol"]["dry_run"]
            assert dry["status"] == "failed" and dry["attempt"] == attempt
            assert all(c["error"] == "ValueError" and c["line"] == 2 for c in dry["configs"])
        more = await client.post(f"{url}/dry-run", headers=s.headers)
        assert more.status_code == 202 and "already failed 3 times" in more.json()["data"]["note"]
        await design_jobs(harness.app.state).settle()
        assert any(p["code"] == "DRY_RUN_FAILED" for p in view["submit_blockers"])

        # back to the platform's run function: a new plan, a new budget
        back = await client.put(
            f"{url}/run-function", json={"source": None, "base_seq": view["base_seq"]},
            headers=s.headers,
        )  # fmt: skip
        assert back.json()["data"]["run_function"]["by"] == "platform"
        view = await _dry_run(harness, client, s, url)
        assert view["protocol"]["dry_run"]["status"] == "passed"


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


async def test_a_blocking_critique_item_is_fixed_never_accepted(harness: Harness):
    async with harness.client() as client:
        s = await study(harness, client)
        _, design_ws, url, view = await _decided(harness, client, s)
        note = {
            "ref": "REFORMS 6a",
            "text": "The income column may be filled in after the call.",
            "verdict": "fix",
            "level_one": "no_leaking_columns",
        }
        await _critic(
            harness,
            s,
            [
                [function_call("design_critique_note", note, call_id="n1")],
                [assistant_message("Noted.")],
            ],
        )
        done = await client.post(f"{url}/critique", headers=s.headers)
        view = done.json()["data"]
        item = next(i for i in view["protocol"]["critique"]["items"] if i["id"] == "critic:1")
        assert item["blocking"] is True
        assert any(p["code"] == "CRITIQUE_BLOCKING" for p in view["submit_blockers"])
        limit = await client.put(
            f"{url}/critique/critic:1",
            json={"resolution": "limit", "reason": "x" * 30, "base_seq": view["base_seq"]},
            headers=s.headers,
        )
        assert limit.status_code == 422 and limit.json()["error"]["reason"] == "CRITIQUE_BLOCKING"
        reason = "The plan now reads income only as recorded before the call."
        changed = await client.put(
            f"{url}/decisions",
            json={"decisions": {**DECISIONS, "forecast": 0.6}, "base_seq": view["base_seq"]},
            headers=s.headers,
        )
        view = changed.json()["data"]
        fixed = await client.put(
            f"{url}/critique/critic:1",
            json={"resolution": "fixed", "reason": reason, "base_seq": view["base_seq"]},
            headers=s.headers,
        )
        assert fixed.status_code == 200, fixed.text
        view = fixed.json()["data"]
        assert not any(p["code"] == "CRITIQUE_BLOCKING" for p in view["submit_blockers"])
        # the fix counts once the critic, reading the plan as it is now, says it holds
        assert any(
            p["field"] == "critic:1" and "check your fix" in p["message"]
            for p in view["submit_blockers"]
        )
        harness.app.state.workspace_models(Role.CRITIC).extend(
            [
                [
                    function_call(
                        "design_fix_check",
                        {
                            "item_id": "critic:1",
                            "resolved": False,
                            "because": "Income is still read.",
                        },
                        call_id="v1",
                    )
                ],
                [assistant_message("Checked.")],
                [
                    function_call(
                        "design_fix_check",
                        {"item_id": "critic:1", "resolved": True, "because": "Income is out."},
                        call_id="v2",
                    )
                ],
                [assistant_message("Checked.")],
            ]
        )
        no = await client.post(f"{url}/critique/verify", headers=s.headers)
        assert no.status_code == 200, no.text
        assert any(
            p["field"] == "critic:1" and "does not yet fix" in p["message"]
            for p in no.json()["data"]["submit_blockers"]
        )
        yes = await client.post(f"{url}/critique/verify", headers=s.headers)
        assert not any(p["field"] == "critic:1" for p in yes.json()["data"]["submit_blockers"])
        # settled on this plan with this answer: the critic, with no reply left, is not asked again
        again = await client.post(f"{url}/critique/verify", headers=s.headers)
        assert again.status_code == 200, again.text
        assert not any(p["field"] == "critic:1" for p in again.json()["data"]["submit_blockers"])


async def test_a_change_of_the_main_number_is_read_again_and_no_other(harness: Harness):
    async with harness.client() as client:
        s = await study(harness, client)
        _, design_ws, url, _ = await _decided(harness, client, s)
        marker = "A conversation-only note for the assistant."
        s.model.extend([[assistant_message("Recorded in conversation.")]])
        asked = await client.post(f"{url}/ask", json={"text": marker}, headers=s.headers)
        assert asked.status_code == 202, asked.text
        await settle(harness)
        note = {"ref": "SAP", "text": "Check calibration.", "verdict": "limit"}
        blocker = {
            **note,
            "text": "Keep each unit in one fold.",
            "verdict": "fix",
            "level_one": "units_whole",
        }
        critic = await _critic(harness, s, [
            [
                function_call("design_critique_note", note, call_id="first"),
                function_call("design_critique_note", blocker, call_id="blocker"),
            ],
            [assistant_message("One limitation.")],
            [
                function_call("design_fix_check", {"item_id": "critic:1", "resolved": True,
                                                   "because": "It is calibrated."}, call_id="c1"),
                function_call("design_critique_note", {
                    **blocker, "text": "City is filled in after the call.",
                    "level_one": "no_leaking_columns",
                }, call_id="leak"),
            ],
            [assistant_message("The change lets a column leak.")],
        ])  # fmt: skip
        first = await client.post(f"{url}/critique", headers=s.headers)
        assert first.status_code == 200, first.text
        view = first.json()["data"]
        (skill,) = view["critique"]["skills"]["critic"]
        assert skill["name"] == "design-review"
        assert [c.name for c in critic.calls[0].tools] == ["design_critique_note"]
        assert marker not in str(critic.calls[0].input)
        assert "Platform design review guidance" in critic.calls[0].system_instructions
        rows = await records(harness, design_ws["id"])
        (trace,) = [
            r.payload
            for r in rows
            if r.kind == "skill.read" and r.payload.get("name") == "design-review"
        ]
        (run,) = [
            r.payload
            for r in rows
            if r.kind == "turn.started" and r.payload.get("role") == "critic"
        ]
        assert trace["turn_id"] == run["turn_id"]
        assert trace["version"] == skill["version"] and trace["sha256"] == skill["sha256"]
        first_item = next(
            i for i in view["protocol"]["critique"]["items"] if i["source"] == "critic"
        )
        accepted = await client.put(
            f"{url}/critique/{first_item['id']}",
            json={
                "resolution": "limit", "reason": "Calibration will be checked in a separate study.",
                "base_seq": view["base_seq"],
            },
            headers=s.headers,
        )  # fmt: skip
        assert accepted.status_code == 200, accepted.text
        assert "note" not in accepted.json()["data"]
        # accepted with no reason: never refused; the limit and the answer say so
        bare = await client.put(
            f"{url}/critique/{first_item['id']}",
            json={"resolution": "limit", "base_seq": accepted.json()["data"]["base_seq"]},
            headers=s.headers,
        )
        assert bare.status_code == 200, bare.text
        assert "accepted without a stated reason" in bare.json()["data"]["note"]
        (answered,) = [
            i for i in bare.json()["data"]["protocol"]["critique"]["items"]
            if i["id"] == first_item["id"]
        ]  # fmt: skip
        assert answered["reason"] == "accepted without a stated reason"
        last = [r.payload for r in await records(harness, design_ws["id"])
                if r.kind == "design.critique_answered"][-1]  # fmt: skip
        assert len(last["text_sha256"]) == 64
        accepted = bare
        changed = await client.put(
            f"{url}/decisions",
            json={"decisions": {**DECISIONS, "forecast": 0.6},
                  "base_seq": accepted.json()["data"]["base_seq"]},
            headers=s.headers,
        )  # fmt: skip
        assert changed.status_code == 200, changed.text
        # how likely they think it is changes no number: the review stands and the change is told
        view = changed.json()["data"]
        assert not any(p["code"] == "REVIEW_STALE" for p in view["submit_blockers"])
        assert view["critique"]["changed_after"] == ["How likely you think it is (added)"]
        assert any(x.startswith("Changed after the review:") for x in view["protocol"]["limits"])
        same = await client.post(f"{url}/critique", headers=s.headers)
        assert same.status_code == 200 and len(critic.calls) == 2  # answered as it stands
        # the main number changed and leaks now: the reviewer reads the difference and stops it
        features = [f for f in view["protocol"]["features"] if f != "income"]
        planted = await client.put(
            f"{url}/decisions",
            json={"decisions": {**DECISIONS, "forecast": 0.6, "features": features},
                  "base_seq": view["base_seq"]},
            headers=s.headers,
        )  # fmt: skip
        assert planted.status_code == 200, planted.text
        assert any(p["code"] == "REVIEW_STALE" for p in planted.json()["data"]["submit_blockers"])
        submit = await client.post(f"{url}/submit", headers=s.headers)
        assert submit.status_code == 409
        assert any(x["field"] == "REVIEW_STALE" for x in submit.json()["error"]["details"])
        latest = await client.post(f"{url}/critique", headers=s.headers)
        assert latest.status_code == 200, latest.text
        told = str(critic.calls[2].input)
        assert "The difference in the main part" in told and "columns read" in told
        view = latest.json()["data"]
        items = {i["text"]: i for i in view["protocol"]["critique"]["items"]}
        assert not any(p["code"] == "REVIEW_STALE" for p in view["submit_blockers"])
        assert items[blocker["text"]]["blocking"]  # the check never drops an earlier one
        leak = items["City is filled in after the call."]
        stops = {p["field"] for p in view["submit_blockers"] if p["code"] == "CRITIQUE_BLOCKING"}
        assert {leak["id"], items[blocker["text"]]["id"]} <= stops
        assert view["critique"]["runs"] == 1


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
        for review_url in ("critique", "steps/plan/review"):
            refused = await client.post(f"{url}/{review_url}", headers=s.headers)
            assert refused.status_code == 409, refused.text
            assert refused.json()["error"]["code"] == "ACCOUNT_FROZEN"


async def test_a_steps_agents_propose_challenge_and_never_decide(harness: Harness):
    """Step 1's methodologist proposes a population, the skeptic (another model) challenges it,
    code says what the proposal changes; the decisions stay the researcher's."""
    async with harness.client() as client:
        s = await study(harness, client)
        _, design_ws, url, view = await _decided(harness, client, s)
        methodologist = ScriptedModel(
            [
                [
                    function_call(
                        "step_propose",
                        {
                            "field": "population",
                            "value_json": json.dumps("Clients reached by the campaign"),
                            "reason": "The question is about the campaign's clients only.",
                            "source": "ICH E9 Revision 1",
                        },
                        call_id="p1",
                    ),
                    function_call(
                        "step_propose",
                        {"field": "sesoi", "value_json": "0.5", "reason": "x", "source": "x"},
                        call_id="p2",
                    ),
                ],
                [assistant_message("Proposed.")],
            ]
        )
        methodologist.model = "stage-model"
        skeptic = ScriptedModel(
            [
                [
                    function_call(
                        "step_challenge",
                        {
                            "target": "population",
                            "text": "Clients reached twice count twice: say how repeats "
                            "are handled.",
                            "severity": "major",
                        },
                        call_id="c1",
                    )
                ],
                [assistant_message("Challenged.")],
            ]
        )
        skeptic.model = "review-model"
        harness.app.state.workspace_models = lambda role: (
            skeptic if role == Role.CRITIC else methodologist
        )
        done = await client.post(f"{url}/steps/estimand/review", headers=s.headers)
        assert done.status_code == 200, done.text
        # the agents work in the background: the screen sees them start, then their review
        rows = await records(harness, design_ws["id"])
        assert any(r.kind == "design.review_started" for r in rows)
        await settle_reviews(harness.app.state)
        after = (await client.get(url)).json()["data"]
        found = after["reviews"]["estimand"]
        assert [p["field"] for p in found["proposals"]] == ["population"]  # sesoi refused
        assert found["proposals"][0]["checks"]["valid"] is True
        assert found["challenges"][0]["severity"] == "major" and found["independent"] is True
        assert found["models"] == {"methodologist": "stage-model", "skeptic": "review-model"}
        assert set(found["skills"]) == {"methodologist", "skeptic"}
        (guide,) = found["skills"]["methodologist"]
        assert guide["name"] == "design-review" and guide["version"] and guide["sha256"]
        assert found["skills"]["skeptic"] == [guide]
        assert found["plan_hash"] == after["plan_hash"]
        assert '"matrix"' not in str(methodologist.calls[0].input)
        assert "The methodologist's proposals" in skeptic.calls[0].input[0]["content"]
        assert after["decisions"] == view["decisions"]  # nothing decided for the researcher
        assert any(x["field"] == "population" for x in after["suggestions"])
        refused = await client.post(f"{url}/steps/dry_run/review", headers=s.headers)
        assert refused.status_code == 409


async def test_a_newer_publication_of_the_data_marks_the_design_stale(harness: Harness):
    async with harness.client() as client:
        s = await study(harness, client)
        data_ws, _, url, view = await _decided(harness, client, s)
        assert view["stale"]["data"] is False
        revision = await _step(
            client, s, data_ws, 3, kind="cast", columns=["age"], params={"to": "text"},
        )  # fmt: skip
        revision = await _approve(client, s, data_ws, revision)
        await _published(harness, client, s, data_ws, revision["number"])
        view = (await client.get(url)).json()["data"]
        assert view["stale"]["data"] is True
        refreshed = await client.post(f"{url}/refresh", headers=s.headers)
        assert refreshed.status_code == 200, refreshed.text
        assert refreshed.json()["data"]["stale"]["data"] is False


async def _say(harness, client, s, ws, sess, *steps) -> None:
    """One turn in which the model makes ``steps`` (calls), then answers."""
    s.model.extend([*([step] for step in steps), [assistant_message("done")]])
    await turn(harness, client, s, ws["id"], sess["id"])


def _on_a_card(toolkit):
    """``toolkit`` with the code of the run on a card: what a card of Design must hold, tried on
    the call that is simplest to make."""
    return lambda context: [
        replace(t, waits=None) if t.name == "design_write_run_function" else t
        for t in toolkit(context)
    ]


def _finished(rows) -> dict[str, dict]:
    return {r.payload["call_id"]: r.payload for r in rows if r.kind == "tool.finished"}


async def test_the_assistant_explains_proposes_and_dry_runs_but_never_decides(harness: Harness):
    from management.workspace.design.toolkit import design_toolkit

    async with harness.client() as client:
        s = await study(harness, client)
        _, design_ws, url, view = await _decided(harness, client, s)
        design_id = url.rsplit("/", 1)[1]
        _local_sandbox(harness)
        harness.app.state.workspace_toolkits = {"design": design_toolkit}
        # the tutor of one design answers through /ask, in a session bound to that design
        s.model.extend([[step] for step in (
            function_call("design_explain", {"design_id": design_id, "field": "validation.scheme"},
                          call_id="w1"),
            function_call("design_suggest", {"design_id": design_id, "field": "sesoi",
                          "value_json": "0.05", "why_text": "a guess"}, call_id="w2"),
            function_call("design_suggest", {"design_id": design_id, "field": "primary_metric",
                          "value_json": "\"roc_auc\"", "why_text": "Ranks every threshold."},
                          call_id="w3"),
            function_call("design_dry_run", {"design_id": design_id}, call_id="w4"),
        )] + [[assistant_message("done")]])  # fmt: skip
        asked = await client.post(f"{url}/ask", json={"text": "Check this design."},
                                  headers=s.headers)  # fmt: skip
        assert asked.status_code == 202, asked.text
        await settle(harness)
        await design_jobs(harness.app.state).settle()
        done = _finished(await records(harness, design_ws["id"]))
        assert done["w1"]["status"] == "ran", done["w1"]
        assert done["w2"]["status"] != "ran"  # the smallest difference is the researcher's
        assert done["w3"]["status"] == "ran" and done["w4"]["status"] == "ran"

        view = (await client.get(url)).json()["data"]
        assert view["decisions"]["primary_metric"] == "average_precision"  # nothing changed
        (suggestion,) = view["suggestions"]
        assert suggestion["field"] == "primary_metric" and suggestion["value"] == "roc_auc"
        assert view["protocol"]["dry_run"]["status"] == "passed"
        assert [st["state"] for st in view["steps"]][5] == "done"

        # the researcher accepts the proposal: the record of choices says whose it was
        accepted = await client.put(
            f"{url}/decisions",
            json={
                "decisions": {**DECISIONS, "primary_metric": "roc_auc"},
                "accepted": ["primary_metric"],
                "base_seq": view["base_seq"],
            },
            headers=s.headers,
        )
        assert accepted.status_code == 200, accepted.text
        choices = {c["field"]: c for c in accepted.json()["data"]["protocol"]["choices"]}
        assert choices["primary_metric"]["set_by"] == "agent_accepted"
        assert choices["sesoi"]["set_by"] == "researcher"

        # the design Workspace's agents read the design Skills of the Registry, not the data ones
        from management.workspace.models import Workspace as WorkspaceRow
        from management.workspace.skill_context import skill_entries

        async with harness.factory() as db:
            row = await db.get(WorkspaceRow, UUID(design_ws["id"]))
        names = {e.skill.name for e in await skill_entries(harness.app.state, row)}
        assert {"research-methodology", "dry-run-fixes"} <= names
        assert "codes-and-zeros" not in names

        why = await client.get(f"{url}/why", params={"field": "validation.scheme"})
        assert why.status_code == 200, why.text
        body = why.json()["data"]
        assert body["step"] == "rows" and body["teach"]["title"] == "Which rows, and what was seen"
        assert body["choice"]["set_by"] == "standard" and body["standard"]


async def test_the_assistant_answers_a_note_of_the_critique_in_its_own_name(
    harness: Harness,
):
    """The assistant answers a note of the critique in its own name: a newcomer is not asked to
    settle points of method one by one. A blocking item takes no limit."""
    from management.workspace.design.toolkit import design_toolkit

    async with harness.client() as client:
        s = await study(harness, client)
        _, design_ws, url, view = await _decided(harness, client, s)
        design_id = url.rsplit("/", 1)[1]
        items = view["protocol"]["critique"]["items"]
        open_item = next(i for i in items if i["verdict"] != "pass" and not i["blocking"])
        harness.app.state.workspace_toolkits = {"design": design_toolkit}
        sess = await agent_session(client, s, design_ws["id"])
        reason = "The question stage is not set up for this test project; recorded as a limit."
        item = open_item["id"]
        await _say(
            harness,
            client,
            s,
            design_ws,
            sess,
            function_call("design_draft_answer", {"design_id": design_id, "answers": [
                {"item_id": item, "resolution": "limit", "answer_text": reason},
                {"item_id": "none", "resolution": "fixed", "answer_text": "at step 2"},
            ]}, call_id="d1"),
        )  # fmt: skip
        done = _finished(await records(harness, design_ws["id"]))
        assert done["d1"]["status"] == "ran", done["d1"]
        after = (await client.get(url)).json()["data"]
        still = next(
            i for i in after["protocol"]["critique"]["items"] if i["id"] == open_item["id"]
        )
        # it counts as answered, under the assistant's name, and the researcher may change it
        assert (still["resolution"], still["reason"]) == ("limit", reason)
        (answered,) = [r for r in await records(harness, design_ws["id"])
                       if r.kind == "design.critique_answered"]  # fmt: skip
        assert answered.payload["set_by"] == "agent" and answered.actor_kind == "agent"


async def test_the_reviewer_reads_the_assistants_fix_of_a_note_that_blocks(harness: Harness):
    """The assistant says where the plan settles a blocking note; only the reviewer lifts it. No
    route of the researcher's stands between the two."""
    from management.workspace.design.toolkit import design_toolkit

    async with harness.client() as client:
        s = await study(harness, client)
        _, design_ws, url, _ = await _decided(harness, client, s)
        design_id = url.rsplit("/", 1)[1]
        note = {"ref": "REFORMS 6a", "text": "Income may be filled in after the call.",
                "verdict": "fix", "level_one": "no_leaking_columns"}  # fmt: skip
        await _critic(harness, s, [
            [function_call("design_critique_note", note, call_id="n1")],
            [assistant_message("Noted.")],
        ])  # fmt: skip
        await client.post(f"{url}/critique", headers=s.headers)
        harness.app.state.workspace_toolkits = {"design": design_toolkit}
        sess = await agent_session(client, s, design_ws["id"])

        async def blocked() -> bool:
            view = (await client.get(url)).json()["data"]
            return any(p["field"] == "critic:1" or p["code"] == "CRITIQUE_BLOCKING"
                       for p in view["submit_blockers"])  # fmt: skip

        for at, resolved in enumerate((False, True)):
            harness.app.state.workspace_models(Role.CRITIC).extend([
                [function_call("design_fix_check", {
                    "item_id": "critic:1", "resolved": resolved, "because": "Read in the plan.",
                }, call_id=f"v{at}")],
                [assistant_message("Checked.")],
            ])  # fmt: skip
            await _say(harness, client, s, design_ws, sess, function_call(
                "design_draft_answer", {"design_id": design_id, "answers": [
                    {"item_id": "critic:1", "resolution": "fixed",
                     "answer_text": "The plan reads income as recorded before the call."},
                ]}, call_id=f"d{at}"))  # fmt: skip
            assert await blocked() is not resolved


async def test_an_answer_to_a_point_that_blocks_nothing_opens_no_reading(harness: Harness):
    """Each answer sent the reviewer over the whole plan again. The next review reads them all."""
    from management.workspace.design.toolkit import design_toolkit

    async with harness.client() as client:
        s = await study(harness, client)
        _, design_ws, url, _ = await _decided(harness, client, s)
        design_id = url.rsplit("/", 1)[1]
        notes = [{"ref": "SAP 12", "text": f"Point {i}.", "verdict": "fix"} for i in (1, 2)]
        await _critic(harness, s, [
            [function_call("design_critique_note", n, call_id=f"n{i}") for i, n in
             enumerate(notes)],
            [assistant_message("Noted.")],
        ])  # fmt: skip
        await client.post(f"{url}/critique", headers=s.headers)
        critic = harness.app.state.workspace_models(Role.CRITIC)
        read = len(critic.calls)
        harness.app.state.workspace_toolkits = {"design": design_toolkit}
        sess = await agent_session(client, s, design_ws["id"])
        for i in (1, 2):
            await _say(harness, client, s, design_ws, sess, function_call(
                "design_draft_answer", {"design_id": design_id, "answers": [
                    {"item_id": f"critic:{i}", "resolution": "fixed", "answer_text": "Added."},
                ]}, call_id=f"d{i}"))  # fmt: skip
        assert len(critic.calls) == read
        critic.extend([
            [function_call("design_fix_check", {
                "item_id": f"critic:{i}", "resolved": True, "because": "Read in the plan.",
            }, call_id=f"v{i}") for i in (1, 2)],
            [assistant_message("Checked.")],
        ])  # fmt: skip
        for i in (1, 2):  # the second time nothing is left to read
            await _say(harness, client, s, design_ws, sess, function_call(
                "design_critique", {"design_id": design_id}, call_id=f"r{i}"))  # fmt: skip
        assert len(critic.calls) == read + 2
        items = (await client.get(url)).json()["data"]["protocol"]["critique"]["items"]
        assert {i["resolution"] for i in items if i["source"] == "critic"} == {"fixed"}


SCREEN = {
    "stage": "check",
    "stage_label": "Run it on a twin",
    "step": "3",
    "in_view": ["How the plan was checked", "Figure 6. Power at each true difference"],
    "focus": {"kind": "figure", "label": "Power at each true difference", "text": "A curve"},
    "unsaved": [{"field": "sesoi", "saved": "0.02", "draft": "0.03"}],
    "waiting": ["Run the dry run"],
}


async def test_the_assistant_hears_the_screen_and_keeps_one_conversation(harness: Harness):
    """A question about a design goes with what the researcher sees: the stage, the figure they
    asked from, what they changed and did not save, and what the platform knows of the design.
    Every question of the researcher goes on in one conversation; while a change waits for their
    approval, a new question is refused by its code."""
    from management.workspace.design.toolkit import design_toolkit

    async with harness.client() as client:
        s = await study(harness, client)
        _, design_ws, url, _ = await _decided(harness, client, s)
        design_id = url.rsplit("/", 1)[1]
        harness.app.state.workspace_toolkits = {"design": _on_a_card(design_toolkit)}
        s.model.extend([[assistant_message("It is the power curve.")]])
        first = await client.post(
            f"{url}/ask", json={"text": "What is this?", "screen": SCREEN}, headers=s.headers
        )
        assert first.status_code == 202, first.text
        await settle(harness)
        (started,) = [
            r for r in await records(harness, design_ws["id"]) if r.kind == "turn.started"
        ]
        text = started.payload["text"]
        assert text.startswith(f'About the design "H1·a" (id {design_id}): What is this?')
        assert "<screen>" in text and "Run it on a twin" in text
        assert "Power at each true difference" in text and "saved 0.02" in text
        assert "status draft" in text and "What still stops the submission" in text

        s.model.extend([[assistant_message("Again.")]])
        second = await client.post(f"{url}/ask", json={"text": "And now?"}, headers=s.headers)
        assert second.status_code == 202, second.text
        await settle(harness)
        assert second.json()["data"]["session_id"] == first.json()["data"]["session_id"]

        platform = (await client.get(f"{url}/run-function")).json()["data"]["source"]
        call = function_call(
            "design_write_run_function",
            {"design_id": design_id, "source": "# mine\n" + platform, "why_text": "A test."},
            call_id="a1",
        )
        s.model.extend([[call], [assistant_message("done")]])
        waits = await client.post(f"{url}/ask", json={"text": "Change it"}, headers=s.headers)
        assert waits.status_code == 202, waits.text
        await settle(harness)
        refused = await client.post(f"{url}/ask", json={"text": "Hello?"}, headers=s.headers)
        assert refused.status_code == 409
        assert refused.json()["error"]["code"] == "APPROVAL_WAITING"


async def test_design_assistant_is_scoped_to_the_open_plan(harness: Harness):
    from management.workspace.design.toolkit import design_toolkit

    async with harness.client() as client:
        s = await study(harness, client)
        harness.app.state.workspace_toolkits = {"design": design_toolkit}
        data_ws, design_ws, first, _ = await _decided(harness, client, s)
        first_id = first.rsplit("/", 1)[1]
        made = await _design(client, s, design_ws, data_ws, title="Another plan")
        assert made.status_code == 201, made.text
        other_id = made.json()["data"]["id"]
        second = f"{_base(s, design_ws)}/{other_id}"
        platform = (await client.get(f"{first}/run-function")).json()["data"]["source"]
        marker = "A private marker from the first plan."
        s.model.extend(
            [
                [
                    function_call(
                        "set_plan",
                        {
                            "steps": [
                                {
                                    "task": marker,
                                    "why": "test",
                                    "needs_decision": False,
                                    "tool": "design_read",
                                }
                            ]
                        },
                        call_id="plan",
                    )
                ],
                [assistant_message(marker)],
                [
                    function_call("design_read", {"design_id": first_id}, call_id="foreign"),
                    function_call("read_input", {"object_id": first_id}, call_id="shared"),
                    function_call("design_read", {"design_id": other_id}, call_id="same"),
                    function_call(
                        "design_write_run_function",
                        {"design_id": first_id, "source": platform, "why_text": "A test."},
                        call_id="foreign-write",
                    ),
                ],
                [assistant_message("I am on the second plan.")],
            ]
        )
        asked_first = await client.post(f"{first}/ask", json={"text": marker}, headers=s.headers)
        assert asked_first.status_code == 202, asked_first.text
        await settle(harness)
        asked_second = await client.post(
            f"{second}/ask",
            json={"text": "Check this step.", "screen": {"stage": "design", "step": "dry_run"}},
            headers=s.headers,
        )
        assert asked_second.status_code == 202, asked_second.text
        await settle(harness)
        first_turn, second_turn = [r.json()["data"] for r in (asked_first, asked_second)]
        assert first_turn["session_id"] != second_turn["session_id"]
        rows = await records(harness, design_ws["id"])
        finishes = _finished(rows)
        assert finishes["same"]["status"] == "ran"
        for call in ("foreign", "shared", "foreign-write"):
            assert finishes[call]["status"] == "refused", finishes[call]
        assert not any(r.kind == "approval.requested" for r in rows)
        assert not any(r.kind == "design.run_function" for r in rows)
        assert any(
            r.kind == "skill.read"
            and r.payload.get("turn_id") == second_turn["turn_id"]
            and r.payload.get("name") == "dry-run-fixes"
            and r.payload.get("sha256")
            for r in rows
        )
        registry = await client.get(f"{s.base}/{design_ws['id']}/skills")
        assert registry.status_code == 200, registry.text
        (dry_skill,) = [v for v in registry.json()["data"] if v["name"] == "dry-run-fixes"]
        assert dry_skill["pinned"] and "dry_run" in dry_skill["phases"]
        assert "Focus: dry_run" in s.model.calls[-2].system_instructions
        assert marker not in s.model.calls[-2].system_instructions
        assert marker not in str(s.model.calls[-2].input)
        assert marker not in str(s.model.calls[-1].input)


async def test_the_assistant_writes_the_code_of_the_run_without_a_card(harness: Harness):
    """Nobody new to research can judge code: it is rehearsed, and the plan is read at the lock."""
    from management.workspace.design.toolkit import design_toolkit

    async with harness.client() as client:
        s = await study(harness, client)
        harness.app.state.workspace_toolkits = {"design": design_toolkit}
        _, design_ws, url, view = await _decided(harness, client, s)
        platform = (await client.get(f"{url}/run-function")).json()["data"]["source"]
        given = {"design_id": view["id"], "source": "# mine\n" + platform, "why_text": "A test."}
        s.model.extend([
            [function_call("design_write_run_function", given, call_id="write")],
            [assistant_message("Done.")],
        ])  # fmt: skip
        asked = await client.post(f"{url}/ask", json={"text": "Fix it."}, headers=s.headers)
        assert asked.status_code == 202, asked.text
        await settle(harness)
        rows = await records(harness, design_ws["id"])
        assert _finished(rows)["write"]["status"] == "ran"
        assert not any(r.kind == "approval.requested" for r in rows)
        assert (await client.get(f"{url}/run-function")).json()["data"]["by"] == "agent"


async def test_design_assistant_rechecks_the_saved_revision_on_approval(harness: Harness):
    """A change that waits for the researcher: nothing changes while it waits or when they reject
    it, and an approval of a plan that changed since is refused. Writing the platform's
    own text back, unchanged, goes back to the platform's function."""
    from management.workspace.design.toolkit import design_toolkit

    async with harness.client() as client:
        s = await study(harness, client)
        harness.app.state.workspace_toolkits = {"design": _on_a_card(design_toolkit)}
        _, design_ws, url, view = await _decided(harness, client, s)
        design_id = view["id"]
        platform = (await client.get(f"{url}/run-function")).json()["data"]["source"]
        source = "# approved by the researcher\n" + platform

        async def ask_for_write(call_id: str, source: str = source) -> dict:
            s.model.extend(
                [
                    [
                        function_call(
                            "design_write_run_function",
                            {"design_id": design_id, "source": source, "why_text": "A test."},
                            call_id=call_id,
                        )
                    ],
                    [assistant_message("Done.")],
                ]
            )
            asked = await client.post(
                f"{url}/ask", json={"text": "Update the run function."}, headers=s.headers
            )
            assert asked.status_code == 202, asked.text
            await settle(harness)
            return asked.json()["data"]

        async def decide(call_id: str, session_id: str, approve: bool = True) -> dict:
            response = await client.post(
                f"{s.base}/{design_ws['id']}/sessions/{session_id}/approvals",
                json={"decisions": [{"call_id": call_id, "approve": approve}]},
                headers=s.headers,
            )
            assert response.status_code == 202, response.text
            await settle(harness)
            return (await client.get(f"{url}/run-function")).json()["data"]

        rejected = await ask_for_write("rejected")
        unchanged = (await client.get(f"{url}/run-function")).json()["data"]
        assert unchanged["by"] == "platform"
        after = await decide("rejected", rejected["session_id"], approve=False)
        assert after["by"] == "platform" and after["source"] == platform

        pending = await ask_for_write("stale")
        waiting = await client.get(
            f"{s.base}/{design_ws['id']}/design/sessions/waiting", params={"design_id": design_id}
        )
        assert waiting.json()["data"] == [
            {"id": pending["session_id"], "turn_id": pending["turn_id"], "design_id": design_id}
        ]
        anywhere = await client.get(f"{s.base}/{design_ws['id']}/design/sessions/waiting")
        assert anywhere.json()["data"] == waiting.json()["data"]
        elsewhere = await client.get(
            f"{s.base}/{design_ws['id']}/design/sessions/waiting", params={"design_id": "other"}
        )
        assert elsewhere.json()["data"] == []
        changed = await client.put(
            f"{url}/decisions",
            json={"decisions": {**DECISIONS, "forecast": 0.6}, "base_seq": view["base_seq"]},
            headers=s.headers,
        )
        assert changed.status_code == 200, changed.text
        await decide("stale", pending["session_id"])
        rows = await records(harness, design_ws["id"])
        assert _finished(rows)["stale"]["status"] == "refused"
        assert "saved plan changed" in str(s.model.last_call.input)
        assert not any(r.kind == "design.run_function" for r in rows)

        refreshed = await ask_for_write("fresh")
        assert refreshed["session_id"] == pending["session_id"]
        after = await decide("fresh", refreshed["session_id"])
        assert after["by"] == "agent"
        assert after["source"] == source

        s.model.extend(
            [[function_call("design_read_run_function", {"design_id": design_id}, call_id="read")]]
        )
        restored = await ask_for_write("restore", platform)
        assert (await decide("restore", restored["session_id"]))["by"] == "platform"
        assert _finished(await records(harness, design_ws["id"]))["read"]["status"] == "ran"


async def test_a_failed_dry_run_goes_to_the_researchers_assistant(harness: Harness):
    """A dry run the researcher started that fails is handed to their assistant at once, with
    each failing configuration and its line; the assistant may wait for a dry run it starts."""
    from management.workspace.design.toolkit import design_toolkit

    async with harness.client() as client:
        s = await study(harness, client)
        _, design_ws, url, view = await _decided(harness, client, s)
        design_id = url.rsplit("/", 1)[1]
        _local_sandbox(harness)
        harness.app.state.workspace_toolkits = {"design": design_toolkit}
        put = await client.put(
            f"{url}/run-function",
            json={"source": BROKEN, "base_seq": view["base_seq"]},
            headers=s.headers,
        )
        assert put.status_code == 200, put.text
        s.model.extend(
            [
                [function_call("design_dry_run_wait", {"design_id": design_id}, call_id="f1")],
                [assistant_message("build() raises on line 2: it builds no model.")],
            ]
        )
        await _dry_run(harness, client, s, url)
        await settle(harness)
        rows = await records(harness, design_ws["id"])
        (started,) = [r for r in rows if r.kind == "turn.started"]
        text = started.payload["text"]
        assert text.startswith(f'About the design "H1·a" (id {design_id}): [dry run failed]')
        assert "line 2" in text and "try 1 of 3" in text
        waited = _finished(rows)["f1"]
        assert waited["status"] == "ran", waited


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


async def test_the_hypotheses_of_one_input_are_designed_and_read_as_one_family(harness: Harness):
    """One input document with two hypotheses makes a design for each, read as one family: each
    design knows the other, the family's table shows each hypothesis's rule, the researcher sets
    how they combine (separate questions need a reason) until one is submitted, and the family
    hands on only once every design is locked."""
    from management.workspace.design.toolkit import design_toolkit

    async with harness.client() as client:
        s = await study(harness, client)
        harness.app.state.workspace_toolkits = {"design": _on_a_card(design_toolkit)}
        data_ws = await _published_data(harness, client, s)
        design_ws = await workspace(client, s, kind="design", name="Design")
        first = (await _design(client, s, design_ws, data_ws)).json()["data"]
        stored = next(
            r for r in await records(harness, design_ws["id"]) if r.object_id == first["id"]
        )
        data = stored.payload["data"]["data"]
        doc = _two_hypotheses(data_ws["id"], data["clean_version_id"], data["clean_sha256"])
        made = await client.post(
            f"{_base(s, design_ws)}/from-input/family",
            json={"title": "Campaign", "input": doc},
            headers=s.headers,
        )
        assert made.status_code == 201, made.text
        body = made.json()["data"]
        assert [c["hypothesis"] for c in body["created"]] == ["H1", "H2"]
        key = body["family"]
        again = await client.post(
            f"{_base(s, design_ws)}/from-input/family",
            json={"title": "Campaign", "input": doc},
            headers=s.headers,
        )
        assert again.status_code == 409  # each hypothesis has its design already

        url = f"{_base(s, design_ws)}/{body['created'][0]['id']}"
        view = (await client.get(url)).json()["data"]
        assert view["title"] == "H1: Campaign"
        members = view["family"]["members"]
        assert [m["hypothesis"] for m in members] == ["H1", "H2"]
        assert all(m["design_id"] for m in members)
        assert view["protocol"]["family"]["combine"] == "holm"
        assert any(r["id"] == "worse" or r["id"] == "better_meaningful"
                   for r in view["protocol"]["readings"])  # fmt: skip
        assert view["protocol"]["figures"][0]["key"] == "flow"

        family_url = f"{s.base}/{design_ws['id']}/design/families/{key}"
        table = (await client.get(family_url)).json()["data"]
        assert table["combine"] == "holm" and table["can_change"] is True
        assert [h["hypothesis"] for h in table["hypotheses"]] == ["H1", "H2"]
        assert table["hypotheses"][0]["rule"] and table["hypotheses"][1]["design_id"]

        no_reason = await client.put(family_url, json={"combine": "separate"}, headers=s.headers)
        assert no_reason.status_code == 422
        assert no_reason.json()["error"]["code"] == "REASON_REQUIRED"
        platform = (await client.get(f"{url}/run-function")).json()["data"]["source"]
        s.model.extend(
            [
                [
                    function_call(
                        "design_write_run_function",
                        {
                            "design_id": view["id"],
                            "source": "# proposed\n" + platform,
                            "why_text": "Rerun this design.",
                        },
                        call_id="family-write",
                    )
                ],
                [assistant_message("The family changed while the change waited for approval.")],
            ]
        )
        asked = await client.post(
            f"{url}/ask", json={"text": "Update the code."}, headers=s.headers
        )
        assert asked.status_code == 202, asked.text
        await settle(harness)
        put = await client.put(family_url, json={"combine": "all"}, headers=s.headers)
        assert put.status_code == 200, put.text
        view = (await client.get(url)).json()["data"]
        assert view["protocol"]["family"]["combine"] == "all"
        assert view["protocol"]["family"]["combine_set_by"] == "researcher"

        session = asked.json()["data"]["session_id"]
        approved = await client.post(
            f"{s.base}/{design_ws['id']}/sessions/{session}/approvals",
            json={"decisions": [{"call_id": "family-write", "approve": True}]},
            headers=s.headers,
        )
        assert approved.status_code == 202, approved.text
        await settle(harness)
        assert (
            _finished(await records(harness, design_ws["id"]))["family-write"]["status"]
            == "refused"
        )
        assert (await client.get(f"{url}/run-function")).json()["data"]["source"] == platform

        handoff = await client.get(f"{family_url}/handoff")
        assert handoff.status_code == 409 and handoff.json()["error"]["code"] == "NOT_LOCKED"


async def test_the_agents_read_the_plan_again_once_it_changed(harness: Harness):
    """The agents read the whole plan and may propose a decision of any step. A review holds for
    the plan it read: when the decisions change the plan, the agents read it again on their own."""
    async with harness.client() as client:
        s = await study(harness, client)
        _, design_ws, url, view = await _decided(harness, client, s)
        proposal = {
            "field": "sesoi_basis",
            "value_json": json.dumps("practical"),
            "reason": "The bank acts on a gain it can see in its calls.",
            "source": "Lakens, Scheel and Isager 2018",
        }
        script = ScriptedModel(
            [
                [function_call("step_propose", proposal, call_id="propose")],
                [assistant_message("Proposed.")],
                *[[assistant_message("Nothing to change.")]] * 4,
            ]
        )
        script.model = "stage-model"
        skeptic = ScriptedModel([[assistant_message("No challenge.")]] * 4)
        skeptic.model = "review-model"
        harness.app.state.workspace_models = lambda role: skeptic if role == Role.CRITIC else script
        await client.post(f"{url}/steps/plan/review", headers=s.headers)
        await settle_reviews(harness.app.state)
        first = (await client.get(url)).json()["data"]
        assert first["reviews"]["plan"]["plan_hash"] == first["plan_hash"]
        assert [p["field"] for p in first["reviews"]["plan"]["proposals"]] == ["sesoi_basis"]
        harness.app.state.design_auto_review = True
        changed = await client.put(
            f"{url}/decisions",
            json={"decisions": {**DECISIONS, "sesoi": 0.03}, "base_seq": first["base_seq"]},
            headers=s.headers,
        )
        assert changed.status_code == 200, changed.text
        await settle_reviews(harness.app.state)
        after = (await client.get(url)).json()["data"]
        assert after["plan_hash"] != first["plan_hash"]
        assert after["reviews"]["plan"]["plan_hash"] == after["plan_hash"]


async def test_the_agents_read_again_only_a_new_main_number_nobody_reviews(harness: Harness):
    """Three readers of one plan: a change beside the main number has nobody read again, and once
    the reviewer read the plan, the reviewer alone reads its changes."""
    async with harness.client() as client:
        s = await study(harness, client)
        _, design_ws, url, view = await _decided(harness, client, s)
        script = ScriptedModel([[assistant_message("Nothing to change.")]] * 6)
        script.model = "stage-model"
        skeptic = ScriptedModel([[assistant_message("Nothing to note.")]] * 6)
        skeptic.model = "review-model"
        harness.app.state.workspace_models = lambda role: skeptic if role == Role.CRITIC else script
        await client.post(f"{url}/steps/plan/review", headers=s.headers)
        await settle_reviews(harness.app.state)
        harness.app.state.design_auto_review = True

        async def readings(**decided) -> int:
            now = (await client.get(url)).json()["data"]
            changed = await client.put(
                f"{url}/decisions",
                json={"decisions": {**DECISIONS, **decided}, "base_seq": now["base_seq"]},
                headers=s.headers,
            )
            assert changed.status_code == 200, changed.text
            await settle_reviews(harness.app.state)
            rows = await records(harness, design_ws["id"])
            return len([r for r in rows if r.kind == "design.review_started"])

        assert await readings(forecast=0.6) == 1
        assert await readings(forecast=0.6, sesoi=0.03) == 2
        reviewed = await client.post(f"{url}/critique", headers=s.headers)
        assert reviewed.status_code == 200, reviewed.text
        assert await readings(forecast=0.6, sesoi=0.04) == 2


async def test_the_agents_proposals_link_to_the_call_and_turn_that_made_them(harness: Harness):
    """Each proposal names the methodologist's call that made it; the methodologist's turn names
    the request that started the review, the skeptic's turn the methodologist's, and the review
    the turn it ends."""
    async with harness.client() as client:
        s = await study(harness, client)
        _, design_ws, url, view = await _decided(harness, client, s)
        proposal = {
            "field": "sesoi_basis",
            "value_json": json.dumps("practical"),
            "reason": "The bank acts on a gain it can see in its calls.",
            "source": "Lakens, Scheel and Isager 2018",
        }
        script = ScriptedModel(
            [[function_call("step_propose", proposal, call_id="propose")],
             [assistant_message("Proposed.")]]
        )  # fmt: skip
        script.model = "stage-model"
        skeptic = ScriptedModel([[assistant_message("No challenge.")]])
        skeptic.model = "review-model"
        harness.app.state.workspace_models = lambda role: skeptic if role == Role.CRITIC else script
        await client.post(f"{url}/steps/plan/review", headers=s.headers)
        await settle_reviews(harness.app.state)
    rows = await records(harness, design_ws["id"])
    by_id = {r.id: r for r in rows}
    started = next(r for r in rows if r.kind == "design.review_started")
    turns = {r.payload["role"]: r for r in rows if r.kind == "turn.started"}
    assert turns["assistant"].causation_id == started.id
    asked = by_id[turns["critic"].causation_id]
    assert asked.kind == "turn.finished" and asked.payload["role"] == "assistant"
    (suggested,) = [r for r in rows if r.kind == "design.suggested" and r.actor_kind == "agent"]
    call = by_id[suggested.causation_id]
    assert (call.kind, call.payload["tool"]) == ("tool.started", "step_propose")
    review = next(r for r in rows if r.kind == "design.step_review")
    assert by_id[review.causation_id].payload["role"] == "critic"
    assert "causes" not in review.payload and "finished" not in review.payload


async def test_a_plan_changed_while_the_agents_read_it_is_read_again(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
):
    """The decisions changed while the agents were still reading; their review was
    for the old plan. Once they finish they read the plan as it is now."""
    import asyncio

    from management.workspace.design import review as step_agents

    async with harness.client() as client:
        s = await study(harness, client)
        _, design_ws, url, view = await _decided(harness, client, s)
        script = ScriptedModel([[assistant_message("Nothing to change.")]] * 8)
        script.model = "stage-model"
        skeptic = ScriptedModel([[assistant_message("No challenge.")]] * 8)
        skeptic.model = "review-model"
        harness.app.state.workspace_models = lambda role: skeptic if role == Role.CRITIC else script
        gate = asyncio.Event()
        real = step_agents.review_step
        calls: list[int] = []

        async def held(*args, **kwargs):
            calls.append(1)
            if len(calls) == 1:
                await gate.wait()
            return await real(*args, **kwargs)

        monkeypatch.setattr(step_agents, "review_step", held)
        harness.app.state.design_auto_review = True
        started = await client.post(f"{url}/steps/plan/review", headers=s.headers)
        assert started.status_code < 300, started.text
        first = (await client.get(url)).json()["data"]
        changed = await client.put(
            f"{url}/decisions",
            json={"decisions": {**DECISIONS, "sesoi": 0.03}, "base_seq": first["base_seq"]},
            headers=s.headers,
        )
        assert changed.status_code == 200, changed.text
        gate.set()
        await settle_reviews(harness.app.state)
        after = (await client.get(url)).json()["data"]
        assert len(calls) == 2
        assert after["reviews"]["plan"]["plan_hash"] == after["plan_hash"]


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
        _local_sandbox(harness)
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
            f"{url}/ask", json={"text": "What counts as an event?"}, headers=s.headers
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


async def test_a_design_keeps_the_level_the_configuration_gave_when_it_was_made(
    harness: Harness,
):
    from logos_design.model import Protocol
    from logos_design.standard import load, standard_of

    async with harness.client() as client:
        s = await study(harness, client)
        settings = f"{s.base.removesuffix('/workspaces')}/configuration"
        set_ = await client.patch(
            settings, json={"version": 0, "set": {"design.alpha": 0.01}}, headers=s.headers
        )
        assert set_.status_code == 200, set_.text
        data_ws, design_ws, url, view = await _decided(harness, client, s)
        assert view["protocol"]["alpha"] == 0.01
        assert view["protocol"]["diagnosis"]["alpha"] == 0.01
        # a later change reaches only the designs made after it
        back = await client.patch(
            settings, json={"version": 1, "unset": ["design.alpha"]}, headers=s.headers
        )
        assert back.status_code == 200, back.text
        kept = (await client.get(url)).json()["data"]["protocol"]
        assert kept["alpha"] == 0.01
        # what Execution reads of the locked plan is the plan's level, never the standard's
        assert standard_of(Protocol.model_validate(kept)).alpha == 0.01
        fresh = (await _design(client, s, design_ws, data_ws)).json()["data"]
        put = await client.put(
            f"{_base(s, design_ws)}/{fresh['id']}/decisions",
            json={"decisions": DECISIONS, "base_seq": fresh["base_seq"]}, headers=s.headers,
        )  # fmt: skip
        plain = put.json()["data"]["protocol"]
        # with no level set the plan is the standard's, as a plan locked before this was
        assert "alpha" not in plain
        assert plain["diagnosis"]["alpha"] == load(plain["standard"]).alpha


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
        # submitted with the critique of the assistant's own model: not independent
        async with study_writes(harness.app.state, UUID(design_ws["id"])) as db:
            held = await db.get(Workspace, UUID(design_ws["id"]), with_for_update=True)
            protocol = {**view["protocol"], "critique": {"plan_hash": "x", "independent": False}}
            await objects.create_object(
                db, held, object_kind=KIND, object_id=view["id"], status="proposed",
                actor_kind="user", actor_user_id=UUID(s.session["user"]["id"]),
                data={"protocol": protocol, "warnings": [], "after_lock": False},
            )  # fmt: skip
        refused = await client.post(f"{url}/approve", headers=s.headers)
        assert refused.status_code == 409, refused.text
        assert refused.json()["error"]["code"] == "REVIEW_REQUIRED"
        relaxed = await client.patch(
            f"{s.base.removesuffix('/workspaces')}/settings/review",
            json={"version": 1, "values": {"before_lock": False}}, headers=s.headers,
        )  # fmt: skip
        assert relaxed.status_code == 200, relaxed.text
        approved = await client.post(f"{url}/approve", headers=s.headers)
        assert approved.status_code == 200, approved.text
