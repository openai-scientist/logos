"""The prelude of this stage reads the artifacts a live run of the hypothesis stage saved. The
files are copies of those objects, kept with the hypothesis stage's fixtures; they hold
aggregates and text, never a data row. The prelude is driven alone (``prelude_inputs``), on the
stub context of the other tests, because the steps after it send table jobs to a data host."""

import json
from pathlib import Path

import pytest
from logos_contract.handoff import HypothesisSet, content_hash
from logos_engine import StepError
from logos_engine.harness import Workspace, bound_workspace

from logos_experiment_design.prelude import prelude_inputs
from logos_experiment_design.settings import ExperimentDesignSettings
from tests.support import world

LIVE = Path(__file__).resolve().parents[4] / "stages" / "hypothesis" / "tests" / "fixtures" / "live"
INQUIRY_PARTS = ("rivals", "stakes", "contribution_objective", "evidence_requirements")
CARRIED = (
    "statement",
    "claim_key",
    "claim_type",
    "primary",
    "exposure",
    "outcome",
    "covariates",
    "prediction",
    "origin",
    "contribution_type",
)


def _saved(name: str) -> dict:
    return json.loads((LIVE / name).read_text(encoding="utf-8"))


@pytest.fixture
def prelude(tmp_path):
    """The workspace the prelude writes from the saved snapshot and the saved set, with both."""
    snapshot, saved = _saved("dataset.snapshot.v1.json"), _saved("hypothesis.set.v1.json")
    files = [
        world.input_file(tmp_path, world.SNAPSHOT_SCHEMA, "snapshot.json", snapshot),
        world.input_file(tmp_path, world.SET_SCHEMA, "set.json", saved),
    ]
    ctx = world.StubCtx(ExperimentDesignSettings(**world.FAST), {}, files)
    ws = Workspace(ctx, None)
    with bound_workspace(ws):
        prelude_inputs(ctx, ws)
    return ws, snapshot, saved


def test_the_prelude_reads_the_saved_snapshot_and_set_and_keeps_their_hypotheses(prelude):
    ws, snapshot, saved = prelude
    inputs = ws.get("inputs")
    assert inputs["snapshot"]["id"] == snapshot["id"]
    assert inputs["snapshot"]["hash"] == saved["pinned"][snapshot["id"]]
    assert inputs["set"]["hash"] == content_hash(HypothesisSet.model_validate(saved))
    kept = ws.get("hypotheses")
    assert [h["id"] for h in kept] == [e["id"] for e in saved["hypotheses"]]
    for hypothesis, entry in zip(kept, saved["hypotheses"], strict=True):
        for field in CARRIED:
            assert hypothesis[field] == entry[field], (entry["id"], field)


def test_the_prelude_keeps_the_rivals_stakes_objective_and_requirements_of_each_hypothesis(
    prelude,
):
    ws, _, saved = prelude
    for hypothesis, entry in zip(ws.get("hypotheses"), saved["hypotheses"], strict=True):
        kept = hypothesis.get("inquiry") or {}
        assert {part: kept.get(part) for part in INQUIRY_PARTS} == {
            part: entry["inquiry"][part] for part in INQUIRY_PARTS
        }, entry["id"]


def test_a_rival_the_researcher_added_joins_the_plan_rivals_with_who_wrote_it(prelude):
    from logos_contract.handoff_decisions import RIVAL, rival_subject

    from logos_experiment_design import ledger
    from logos_experiment_design.plan import rivals_of

    ws, _, _ = prelude
    h = ws.get("hypotheses")[0]
    named = rivals_of(h, None, frozenset(), ledger.records(ws))
    statement = "weaker students select into the programme"
    value = {"kind": "selection", "statement": statement, "columns": [], "card_ids": []}
    ledger.write(
        ws,
        kind=RIVAL,
        subject=rival_subject(h["id"], statement),
        value=value,
        by="researcher",
        reason=statement,
        answer_ref="quote:request:Q1",
        said=f"I think {statement}",
    )
    listed = rivals_of(h, None, frozenset(), ledger.records(ws))
    assert listed[: len(named)] == named and all("by" not in r for r in named)
    assert [(r["statement"], r["kind"], r["by"]) for r in listed[len(named) :]] == [
        (statement, "selection", "researcher")
    ]


def test_the_prelude_keeps_the_exploration_trace_of_each_hypothesis(prelude):
    ws, _, saved = prelude
    for hypothesis, entry in zip(ws.get("hypotheses"), saved["hypotheses"], strict=True):
        assert hypothesis.get("exploration") == entry["exploration"], entry["id"]


def _prelude_of(tmp_path, saved: dict):
    snapshot = _saved("dataset.snapshot.v1.json")
    files = [
        world.input_file(tmp_path, world.SNAPSHOT_SCHEMA, "snapshot.json", snapshot),
        world.input_file(tmp_path, world.SET_SCHEMA, "set.json", saved),
    ]
    ctx = world.StubCtx(ExperimentDesignSettings(**world.FAST), {}, files)
    ws = Workspace(ctx, None)
    with bound_workspace(ws):
        prelude_inputs(ctx, ws)
    return ws


def test_a_secondary_hypothesis_with_no_exposure_is_left_out_and_a_broken_primary_stops_the_stage(
    tmp_path,
):
    saved = _saved("hypothesis.set.v1.json")
    primary = next(e for e in saved["hypotheses"] if e["primary"])
    other = next(e for e in saved["hypotheses"] if not e["primary"])
    held = other["exposure"]
    other["exposure"] = []
    kept = _prelude_of(tmp_path, saved).get("hypotheses")
    assert other["id"] not in [h["id"] for h in kept]  # left out
    assert [h["id"] for h in kept if h["primary"]] == [primary["id"]]  # the primary is unchanged
    other["exposure"] = held  # the other one is fine: only the primary is broken now
    primary["exposure"] = []
    with pytest.raises(StepError, match=saved["id"]):  # the stage stops and names the set
        _prelude_of(tmp_path, saved)
