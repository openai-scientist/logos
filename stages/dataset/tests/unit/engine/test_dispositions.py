"""The tools ``investigate`` and ``record_disposition``: a finding is looked into with read-only
aggregates that never read an outcome, and a disposition explains it without changing a claim, a
finding, the dictionary or the recipe."""

from __future__ import annotations

import hashlib
import json

import pytest
from logos_contract.handoff import DatasetSnapshot
from logos_contract.handoff_dataset import Finding

from logos_dataset import handoff, items
from logos_dataset.engine import contract_of
from logos_dataset.modes import TASK_MODE
from logos_dataset.tools import dataset_tools
from logos_dataset.tools.investigate import investigate_tools
from logos_dataset.workspace import (
    dispositions_of,
    findings_of,
    put,
    put_findings,
)
from tests.support import mapped, prepared, stated

FINDING = "screen:missing_share:Bonus"
AGENT = {"investigate_finding": "agent", "assign_disposition": "agent"}


def run(ctx, ws, name, **args):
    """Run one of the two tools on the workspace, as the agent loop does."""
    from logos_engine.harness import bound_workspace

    held = next(t for t in investigate_tools() if t.tool.name == name)
    with bound_workspace(ws):
        return held.tool.run(ctx, held.tool.args(**args))


@pytest.fixture
def run_ws(tmp_path):
    ctx, ws = prepared(tmp_path)
    mapped(ctx, ws)  # the outcome is JobSat
    put_findings(
        ws,
        [Finding(id=FINDING, check_id="missing_share", category="completeness", columns=["Bonus"])],
    )
    return ctx, ws


def digest(ws, *names):
    return {
        n: hashlib.sha256(json.dumps(ws.get(n), sort_keys=True, default=str).encode()).hexdigest()
        for n in names
    }


GUARDED = ("cleaning_recipe", "dictionary", "findings", "question_map", "data_card", "outcome")


def test_investigate_gives_the_groups_of_a_column_and_an_id_that_is_stored(run_ws):
    ctx, ws = run_ws
    found = run(ctx, ws, "investigate", column="Bonus", by="RemoteWork")
    assert found["id"].startswith("inv:")
    assert {g["label"] for g in found["groups"]} == {"Hybrid", "In-person", "Remote"}
    assert ws.get("investigations")[found["id"]]["kind"] == "table"
    # the same question has the same id
    assert run(ctx, ws, "investigate", column="Bonus", by="RemoteWork")["id"] == found["id"]


def test_investigate_never_reads_an_outcome_and_reads_the_same_column_when_it_is_not_one(run_ws):
    ctx, ws = run_ws
    refused = run(ctx, ws, "investigate", column="JobSat", by="RemoteWork")
    assert "outcome" in refused["error"]
    assert not ws.get("investigations")
    assert "outcome" in run(ctx, ws, "investigate", column="Bonus", by="JobSat")["error"]
    # positive control: the same table and the same column answer once it is no outcome
    put(ws, "outcome", {"column": None, "question_id": None, "concerns": []})
    put(ws, "question_map", [])
    assert run(ctx, ws, "investigate", column="JobSat", by="RemoteWork")["groups"]


def test_investigate_names_the_documentation_passages_about_a_column(run_ws):
    ctx, ws = run_ws
    assert "does not name" in run(ctx, ws, "investigate", column="Bonus", document=True)["error"]
    stated(ws, "bonus is paid once a year")  # "Bonus: the documented values are ..."
    found = run(ctx, ws, "investigate", column="Bonus", document=True)
    assert found["kind"] == "document"
    assert "Bonus" in found["passages"][0]["text"]


def test_a_disposition_must_cite_a_result_about_a_column_of_its_finding(run_ws):
    ctx, ws = run_ws
    other = run(ctx, ws, "investigate", column="Pay", by="RemoteWork")["id"]
    mine = run(ctx, ws, "investigate", column="Bonus", by="RemoteWork")["id"]
    no_evidence = run(ctx, ws, "record_disposition", finding_id=FINDING, label="real")
    assert "needs evidence" in no_evidence["error"]
    wrong = run(
        ctx,
        ws,
        "record_disposition",
        finding_id=FINDING,
        label="real",
        evidence=[{"investigation": other}],
    )
    assert "not a column of the finding" in wrong["error"]
    unknown_id = run(
        ctx,
        ws,
        "record_disposition",
        finding_id=FINDING,
        label="real",
        evidence=[{"investigation": "inv:0"}],
    )
    assert "not a result" in unknown_id["error"]
    assert dispositions_of(ws) == []
    # positive control: a result about a column of the finding is accepted
    ok = run(
        ctx,
        ws,
        "record_disposition",
        finding_id=FINDING,
        label="real",
        evidence=[{"investigation": mine}],
    )
    assert ok["ok"] is True
    (stored,) = dispositions_of(ws)
    assert stored["evidence"][0]["locator"] == f"investigation {mine}"
    assert "Bonus by RemoteWork" in stored["evidence"][0]["quote"]


def test_a_disposition_refuses_an_unknown_finding_a_wrong_label_and_a_quote_not_in_the_text(run_ws):
    ctx, ws = run_ws
    assert (
        "not a finding"
        in run(ctx, ws, "record_disposition", finding_id="nope", label="unknown")["error"]
    )
    with pytest.raises(ValueError):  # a label outside the four
        run(ctx, ws, "record_disposition", finding_id=FINDING, label="guess")
    quote = "Bonus: the documented values are bonus is paid once a year."
    missing = run(
        ctx,
        ws,
        "record_disposition",
        finding_id=FINDING,
        label="structural",
        evidence=[{"quote": quote}],
    )
    assert "not in the documentation" in missing["error"]
    stated(ws, "bonus is paid once a year")
    ok = run(
        ctx,
        ws,
        "record_disposition",
        finding_id=FINDING,
        label="structural",
        evidence=[{"quote": quote}],
    )
    assert ok["ok"] is True
    assert dispositions_of(ws)[0]["evidence"][0]["quote"] == quote


def test_a_search_of_the_documentation_is_not_evidence_but_its_passage_cited_as_a_quote_is(run_ws):
    ctx, ws = run_ws
    stated(ws, "bonus is paid once a year")
    found = run(ctx, ws, "investigate", column="Bonus", document=True)
    passage = found["passages"][0]["text"]
    by_id = run(
        ctx, ws, "record_disposition", finding_id=FINDING, label="structural",
        evidence=[{"investigation": found["id"]}],
    )  # fmt: skip
    assert "cite the one that states the cause as a quote" in by_id["error"]
    assert dispositions_of(ws) == []
    # positive control: the passage the agent chose, cited as a quote, is accepted
    quote = passage[passage.index("Bonus:") :]
    ok = run(
        ctx, ws, "record_disposition", finding_id=FINDING, label="structural",
        evidence=[{"quote": quote}],
    )  # fmt: skip
    assert ok["ok"] is True
    assert dispositions_of(ws)[0]["evidence"][0]["locator"] == "book.pdf"


def test_unknown_needs_no_evidence_and_a_second_record_replaces_the_first(run_ws):
    ctx, ws = run_ws
    run(ctx, ws, "record_disposition", finding_id=FINDING, label="unknown")
    run(ctx, ws, "record_disposition", finding_id=FINDING, label="unknown")
    assert [d["label"] for d in dispositions_of(ws)] == ["unknown"]


def test_recording_a_disposition_changes_no_claim_finding_dictionary_or_recipe(run_ws):
    ctx, ws = run_ws
    before = digest(ws, *GUARDED)
    inv = run(ctx, ws, "investigate", column="Bonus", by="RemoteWork")["id"]
    run(
        ctx,
        ws,
        "record_disposition",
        finding_id=FINDING,
        label="error",
        evidence=[{"investigation": inv}],
    )
    assert digest(ws, *GUARDED) == before
    # positive control: the digest does see a change to one of the guarded objects
    put(
        ws, "findings", [*findings_of(ws), {"id": "x", "check_id": "x", "category": "plausibility"}]
    )
    assert digest(ws, *GUARDED) != before


def test_the_snapshot_publishes_a_disposition_only_for_a_finding_that_exists(run_ws):
    ctx, ws = run_ws
    run(ctx, ws, "record_disposition", finding_id=FINDING, label="unknown")
    snapshot = handoff.build_snapshot(ws)
    assert isinstance(snapshot, DatasetSnapshot)
    assert [d.finding_id for d in snapshot.dispositions] == [FINDING]
    put_findings(ws, [], drop_prefix="screen:")  # the finding is replaced away
    assert handoff.build_snapshot(ws).dispositions == []


def test_the_two_tools_are_the_agents_only_when_both_tasks_run_as_an_agent_with_a_proof():
    names = lambda tools: {t.tool.name for t in tools}  # noqa: E731
    both = {"investigate", "record_disposition"}
    proof = {t: "plans/evidence/dataset-agent-arms/report.json" for t in AGENT}
    assert not names(dataset_tools()) & both
    assert both <= names(dataset_tools(AGENT, proof))
    one = {**TASK_MODE, "investigate_finding": "agent"}
    assert not names(dataset_tools(one, proof)) & both  # positive control: one task is not enough
    with pytest.raises(ValueError, match="no bench report"):
        dataset_tools(AGENT)  # agent with no proof is an error, not a default


# -- the item that asks for a disposition ------------------------------------------------------


def only(ws, *found):
    """The workspace holds these findings and no other: the table has findings of its own."""
    put(ws, "findings", [])
    put_findings(ws, list(found))


def mine():
    return Finding(id=FINDING, check_id="missing_share", category="completeness", columns=["Bonus"])


def rounding():
    return Finding(id="g2", check_id="rounding", category="plausibility", columns=["Pay"])


def note(ws, id="n1", check="possible_pii"):
    put_findings(ws, [Finding(id=id, check_id=check, category="conformance", columns=["Bonus"])])


def test_a_finding_that_claims_a_defect_is_red_until_it_has_a_disposition(run_ws):
    ctx, ws = run_ws
    only(ws, mine())
    red = items.check_dispositions(ws)
    assert not red.ok and FINDING in red.reason  # not recorded yet
    run(ctx, ws, "record_disposition", finding_id=FINDING, label="unknown")
    assert items.check_dispositions(ws).ok  # unknown is a disposition


def test_a_note_needs_no_disposition_and_the_same_finding_under_a_defect_check_does(run_ws):
    _, ws = run_ws
    put(ws, "findings", [])
    note(ws)
    assert items.check_dispositions(ws).ok and items.unexplained(ws) == []
    note(ws, id="n2", check="missing_share")  # positive control: not a note, so it is asked for
    assert items.unexplained(ws) == ["n2"]


def test_the_last_resort_gives_unknown_to_what_is_left_and_keeps_what_the_agent_wrote(run_ws):
    ctx, ws = run_ws
    only(ws, mine(), rounding())
    run(ctx, ws, "record_disposition", finding_id=FINDING, label="unknown")
    assert items.leave_unknown(ws) is True
    labels = {d["finding_id"]: (d["label"], d["evidence"]) for d in ws.get("dispositions")}
    assert labels == {FINDING: ("unknown", []), "g2": ("unknown", [])}
    assert items.leave_unknown(ws) is False  # nothing left to give
    assert items.check_dispositions(ws).ok


def test_the_last_resort_does_not_overwrite_a_label_the_agent_gave(run_ws):
    ctx, ws = run_ws
    inv = run(ctx, ws, "investigate", column="Bonus", by="RemoteWork")["id"]
    run(
        ctx,
        ws,
        "record_disposition",
        finding_id=FINDING,
        label="real",
        evidence=[{"investigation": inv}],
    )
    only(ws, mine(), rounding())
    items.leave_unknown(ws)
    kept = {d["finding_id"]: d["label"] for d in ws.get("dispositions")}
    assert kept == {FINDING: "real", "g2": "unknown"}


def test_the_item_is_in_the_contract_only_when_the_agent_explains_findings():
    keys = lambda c: [item.key for item in c]  # noqa: E731
    proof = {t: "plans/evidence/dataset-agent-arms/report.json" for t in AGENT}
    assert "explain" not in keys(contract_of())
    assert keys(contract_of(AGENT, proof))[-1] == "explain"
    assert keys(contract_of(AGENT, proof))[:-1] == keys(contract_of())
    one = {**TASK_MODE, "assign_disposition": "agent"}
    assert "explain" not in keys(
        contract_of(one, proof)
    )  # positive control: one task is not enough
