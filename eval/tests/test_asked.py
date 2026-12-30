"""What a Question handoff asks Design for, read by the column roles Question itself uses."""

from __future__ import annotations

from types import SimpleNamespace

from logos_eval import score

#: the shape the paid Bank run 1221-054048-44df handed on (products.json, question.handoff)
BANK = {
    "question": {"targets": {"exposure": ["opening_script"], "outcome": ["y"]}},
    "hypotheses": [{"id": "hypothesis-0174d431c683a344", "columns": {"group": ["opening_script"],
                    "measure": ["y"]}, "sesoi": {"value": 2.0}, "prediction": "> 0"}],
}  # fmt: skip


def _kept(handoff, *records):
    return SimpleNamespace(of=lambda kind: {"handoff": handoff}, run={},
                           records={"question": list(records)})  # fmt: skip


def test_the_bank_handoff_aims_at_its_outcome_and_its_exposure():
    asked = score._asked(_kept(BANK))["hypothesis-0174d431c683a344"]
    assert asked["outcome"] == "y" and asked["columns"] == ["opening_script"]


def test_a_hypothesis_without_its_own_columns_takes_the_questions_targets():
    bare = {**BANK, "hypotheses": [{"id": "h", "sesoi": {"value": 2.0}}]}
    asked = score._asked(_kept(bare))["h"]
    assert asked["outcome"] == "y" and asked["columns"] == ["opening_script"]


def test_the_older_names_still_read():
    old = {"question": {"targets": {"target": ["y"], "predictors": ["a", "b"]}},
           "hypotheses": [{"id": "h"}]}  # fmt: skip
    asked = score._asked(_kept(old))["h"]
    assert asked["outcome"] == "y" and asked["columns"] == ["a", "b"]


def test_the_rows_asked_for_are_those_of_the_hand_off_and_not_of_a_later_reading():
    """Read after the sealed rows were opened, a hand-off says to confirm on new data (runs
    1227-073145-cf5e and 1227-091122-3694, whose plans kept to what they were handed)."""
    def handed(rows, day=1, kind="question.handed"):
        return {"kind": "object.committed", "object_kind": kind, "payload": {
            "data": {"document": {"hypotheses": [{"id": "h", "confirm_on": rows}]}}},
            "created_at": f"2026-12-{day:02}T00:00:00Z"}  # fmt: skip

    after = {**BANK, "hypotheses": [{"id": "h", "confirm_on": "new data or a replication"}]}
    first, last = handed("new data or a replication"), handed("unseen rows")
    assert score._asked(_kept(after, first, last))["h"]["rows"] == "unseen rows"
    assert score._asked(_kept(after))["h"]["rows"] == "new data or a replication"
    # handed on once more after the lock: the plan answers to what stood when it was locked
    kept = _kept(after, last, handed("new data or a replication", 3))
    kept.records["design"] = [handed("", 2, "design.handed")]
    assert score._asked(kept)["h"]["rows"] == "unseen rows"
