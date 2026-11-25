"""When one product of the writing stage changes, only the steps that read it, and the steps that
read what those make, are done again."""

from __future__ import annotations

from logos_writing.flow import affected, changed_since

ORDER = ["evidence", "axis", "outline", "contracts", "draft_discussion", "draft"]
MANIFESTS = {
    "evidence": {"inputs": {}, "outputs": {"EvidenceLedger.json": "e1"}},
    "axis": {"inputs": {"evidence/EvidenceLedger.json": "e1"}, "outputs": {"Statements.json": "a"}},
    "outline": {"inputs": {"axis/Statements.json": "a"}, "outputs": {"Blueprint.json": "o"}},
    "contracts": {
        "inputs": {"outline/Blueprint.json": "o"},
        "outputs": {"SynthesisPlan.json": "s"},
    },
    "draft_discussion": {
        "inputs": {"contracts/SynthesisPlan.json": "s"},
        "outputs": {"Section.json": "d"},
    },
    "draft": {"inputs": {"draft_discussion/Section.json": "d"}, "outputs": {"paper.json": "p"}},
}


def test_only_the_steps_that_read_a_changed_product_are_marked():
    assert affected(MANIFESTS, ORDER, {"contracts/SynthesisPlan.json"}) == [
        "draft_discussion",
        "draft",
    ]


def test_the_marked_steps_come_in_pipeline_order():
    marked = affected(MANIFESTS, ORDER, {"evidence/EvidenceLedger.json"})
    assert marked == ["axis", "outline", "contracts", "draft_discussion", "draft"]


def test_an_unchanged_product_marks_nothing():
    assert affected(MANIFESTS, ORDER, set()) == []
    assert changed_since(MANIFESTS, {"contracts/SynthesisPlan.json": "s"}) == set()
    assert changed_since(MANIFESTS, {"contracts/SynthesisPlan.json": "s2"}) == {
        "contracts/SynthesisPlan.json"
    }
