"""The literature a paper writes from: the cards its hypotheses and gaps cite and those whose
findings were extracted, not every card the search kept."""

from __future__ import annotations

from logos_contract.artifacts.hypothesis import EvidenceArtifact

from logos_writing.steps.common import evidence_for


def _card(card_id: str, hypotheses: list[str]) -> dict:
    return {"card_id": card_id, "title": card_id, "hypothesis_ids": hypotheses}


EVIDENCE = EvidenceArtifact.model_validate(
    {
        "cards": [
            _card("c-h1", ["H1"]),
            _card("c-h2", ["H2"]),
            _card("c-gap", []),
            _card("c-found", []),
            _card("c-pool", []),
        ],
        "gaps": [
            {"gap_id": "G1", "text": "open", "card_ids": ["c-gap"], "hypothesis_ids": ["H1"]},
            {"gap_id": "G2", "text": "open", "card_ids": ["c-h2"], "hypothesis_ids": ["H2"]},
        ],
        "findings": [
            {
                "finding_id": "f1",
                "card_id": "c-found",
                "claim": "a claim",
                "quote": "a quote of the abstract",
                "measure": "odds ratio",
                "direction": "negative",
            }
        ],
    }
)


def test_only_the_literature_of_the_held_hypotheses_is_read():
    kept = evidence_for(EVIDENCE, {"H1", "H3"})
    assert [c.card_id for c in kept.cards] == ["c-h1", "c-gap", "c-found"]
    assert [g.gap_id for g in kept.gaps] == ["G1"]
    assert [f.card_id for f in kept.findings] == ["c-found"]
    # every card a kept gap cites is kept: no dangling citation
    assert {cid for g in kept.gaps for cid in g.card_ids} <= {c.card_id for c in kept.cards}
    # an indirect study the record places beside a held pair is read, though no hypothesis cites it
    kept = evidence_for(EVIDENCE, {"H1"}, {"c-pool"})
    assert "c-pool" in [c.card_id for c in kept.cards]


def test_with_no_held_hypothesis_the_literature_is_taken_whole():
    assert evidence_for(EVIDENCE, set()) is EVIDENCE
