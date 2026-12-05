"""The plan review the Lock gate carries: one object with every hypothesis and decision, its text
built from the object alone, and an edit by a decision's id that becomes the researcher's."""

import contextlib

import pytest
from logos_engine.harness import Actor, bound_workspace

from logos_experiment_design import ledger, plan_review
from logos_experiment_design.tools.lock import lock_question_words, lock_records, record_objection
from logos_experiment_design.workspace import hypotheses_of, mapping, put
from tests.support import world


def _review(ws):
    with bound_workspace(ws):
        return lock_records(None)["plan_review"]


def _data(ws):
    with bound_workspace(ws):
        return lock_records(None)


def test_the_review_carries_every_hypothesis_and_decision_and_its_text_cuts_none(planned):
    ctx, ws = planned
    with bound_workspace(ws):
        held = [h["id"] for h in hypotheses_of(ws)]
        in_force = [r["id"] for r in ledger.plan_records(ws, ())]
        said = lock_question_words(ws)  # it records the gaps it states, so the review follows
    review = _review(ws)
    assert len(held) > 1  # control: a plan of one hypothesis would not show a cut
    assert [h["id"] for h in review["hypotheses"]] == held
    assert set(in_force) <= {d["id"] for d in review["decisions"]}
    for h in review["hypotheses"]:
        assert h["estimand"]["exposure"] and h["method"]["family"]
        assert h["sesoi"] and h["not_adjusted_for"] is not None
    assert {d["by"] for d in review["decisions"]} <= {"agent", "code", "researcher"}
    # the question the gate asks names every hypothesis and every decision, none cut
    assert all(x in said for x in [*held, *(d["id"] for d in review["decisions"])])
    assert plan_review.text(review) in said
    # the gate's data holds the same text, whole, whatever the display does with the question
    data = _data(ws)
    assert data["plan_review_text"] == plan_review.text(data["plan_review"])


@pytest.mark.parametrize("applied_at_the_gate", [True, False])
def test_an_edit_by_id_is_kept_pending_then_recorded_as_the_researchers(
    tmp_path, applied_at_the_gate
):
    """The agent applies the edit at the gate or later, on its own turn: either way the record
    rests on the words the researcher typed at the lock question."""
    ctx, ws = world.filled("lock")
    before = _review(ws)
    chosen = next(d for d in before["decisions"] if d["kind"] == "adjustment_set" and d["editable"])
    hid, held = chosen["subject"], chosen["value"]
    assert before["pending_edits"] == [] and before["changes"] == []
    words = f"{chosen['id']}: I want fewer columns in this set."
    with world.researcher_gate(ws, "lock"), bound_workspace(ws):
        record_objection(ctx, None, words)
    pending = _review(ws)
    assert [p["id"] for p in pending["pending_edits"]] == [chosen["id"]]
    kept = held[:-1]
    scope = world.researcher_gate(ws, "lock") if applied_at_the_gate else contextlib.nullcontext()
    with scope:
        world.call(
            ctx,
            ws,
            "set_adjustment",
            hypothesis_id=hid,
            covariates=kept,
            reason="the researcher asked for fewer columns here",
        )
    after = _review(ws)
    now = next(
        d for d in after["decisions"] if d["kind"] == "adjustment_set" and d["subject"] == hid
    )
    assert now["by"] == "researcher" and now["value"] == kept
    assert chosen["id"] in {c["id"] for c in after["changes"]}
    assert after["pending_edits"] == []


@pytest.mark.parametrize("language", ["en", "vi"])
def test_the_text_is_written_in_the_language_of_the_object(planned, language):
    _, ws = planned
    review = {**_review(ws), "language": language}
    said = plan_review.text(review)
    assert (("Giả thuyết chính" in said) or ("Primary hypothesis" in said)) is True
    assert ("Cố định" in said) is (language == "vi")


def test_a_fork_and_a_negative_control_are_edited_by_id_and_the_words_naming_one_are_not_left(
    tmp_path,
):
    ctx, ws = world.filled("lock")
    with bound_workspace(ws):
        hid = hypotheses_of(ws)[0]["id"]
        held = mapping(ws, "robustness")
        entry = {**held[hid], "negative_control": {"variable": "Age", "reason": "a check"}}
        put(ws, "robustness", {**held, hid: entry}, Actor.code)
    before = _review(ws)
    parts = [d for d in before["decisions"] if d["kind"] in ("fork", "negative_control")]
    assert {d["kind"] for d in parts} == {"fork", "negative_control"}  # control: both are shown
    assert all(d["editable"] for d in parts)
    fork = next(d for d in parts if d["kind"] == "fork")
    control = next(d for d in parts if d["kind"] == "negative_control")
    words = f"Change {fork['id']} and {control['id']}. Keep the main comparison as it is."
    with world.researcher_gate(ws, "lock"), bound_workspace(ws):
        told = record_objection(ctx, None, words)
    assert told["objected"] == sorted([fork["id"], control["id"]])
    assert told["words_left"] == "Keep the main comparison as it is."
    pending = _review(ws)
    assert {p["id"] for p in pending["pending_edits"]} == {fork["id"], control["id"]}
