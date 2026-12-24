"""What an agent is sent of a data publication holds each fact once, and loses none."""

from management.workspace.turns import _said_once


def test_a_publication_says_each_fact_once_and_keeps_what_differs():
    looks, findings = [{"id": "look-1"}], [{"id": "finding-1"}]
    facts = {"looks": looks, "findings": findings, "columns": ["a", "b"]}
    published = {
        "facts": facts,
        "research_contract": {
            "outcome": "price",
            "facts": {"looks": looks, "findings": findings, "columns": ["a"]},
        },
        "product": {"sha256": "abc", "exposure": looks},
    }
    sent = _said_once(published)
    assert sent["facts"] == facts
    # the contract's own list of columns differs from the facts: it is not a repeat
    assert sent["research_contract"] == {"outcome": "price", "facts": {"columns": ["a"]}}
    assert sent["product"] == {"sha256": "abc"}
    # the record's own payload is untouched: its hash is checked again when it is read
    assert published["product"]["exposure"] == looks
