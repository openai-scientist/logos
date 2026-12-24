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


def _kept(handoff):
    return SimpleNamespace(of=lambda kind: {"handoff": handoff}, run={})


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
