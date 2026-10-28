"""The results text code writes: a gate sentence and a verdict statement carry the claim of their
hypothesis, so their words must fit the verdict."""

from dataclasses import replace

import pytest

from logos_paper.facts import build_facts
from logos_paper.lexicon import Claim, build_claims, check_sentence
from logos_paper.results import _GATES, _STATEMENTS, _other, tagged
from logos_paper.tokens import sentences
from tests.support.study import MODELS, load

VERDICTS = ("supported", "trivial", "contradicted", "equivalent", "inconclusive", "not_computed")


@pytest.mark.parametrize("verdict", VERDICTS)
@pytest.mark.parametrize("gate", sorted(_GATES))
@pytest.mark.parametrize("exploratory", [False, True])
def test_a_gate_sentence_fits_every_verdict_of_its_hypothesis(verdict, gate, exploratory):
    claim = Claim(
        id="H2",
        verdict=verdict,
        hypothesis_id="H2",
        observational=True,
        gate_closed=gate == "closed",
        exploratory=exploratory,
    )
    text = tagged(_GATES[gate], "H2")
    found = [check_sentence(s, {"H2": claim}, {}, True) for s in sentences(text)]
    assert found and all(problems == [] for problems in found), found


def test_the_check_refuses_a_verdict_word_in_a_gate_sentence():
    claim = Claim(id="H2", verdict="inconclusive", hypothesis_id="H2", observational=True)
    text = tagged("Gatekeeping opened this test and H2 was supported.", "H2")
    assert check_sentence(sentences(text)[0], {"H2": claim}, {}, True)


@pytest.mark.parametrize("verdict", sorted(_STATEMENTS))
def test_each_verdict_statement_fits_its_verdict_for_observational_data(verdict):
    claim = Claim(id="H1", verdict=verdict, hypothesis_id="H1", observational=True)
    text = tagged(
        _STATEMENTS[verdict].format(e="e", i="i", p="p", s="s", sign="as predicted"), "H1"
    )
    found = [check_sentence(s, {"H1": claim}, {}, True) for s in sentences(text)]
    assert found and all(problems == [] for problems in found), found


def test_an_observational_result_is_never_called_a_real_effect():
    claim = Claim(id="H1", verdict="trivial", hypothesis_id="H1", observational=True)
    text = tagged("The effect is real but too small to matter.", "H1")
    assert any(
        "observational" in p for p in check_sentence(sentences(text)[0], {"H1": claim}, {}, True)
    )


@pytest.mark.parametrize("verdict", sorted(_STATEMENTS))
def test_the_code_written_other_analyses_fit_every_verdict_of_their_hypothesis(verdict):
    study = load()
    bundle = study.bundle.model_dump(mode="json")
    bundle["robustness"].append(
        {"kind": "confounding_evalue", "hypothesis_id": "H2", "point": 1.2, "interval": 1.1}
    )
    bundle = type(study.bundle).model_validate(bundle)
    facts = build_facts(
        bundle, study.plan, study.snapshot, study.literature, study.lock.locked_at, MODELS
    )
    claims = build_claims(bundle, study.plan, study.snapshot)
    claims["H2"] = replace(claims["H2"], verdict=verdict)
    blocks = [b for b in _other(study.plan, bundle, facts) if b.kind == "paragraph"]
    assert any("{{claim:H2}}For H2, an unmeasured confounder" in b.text for b in blocks)
    for block in blocks:
        for sentence in sentences(block.text):
            assert check_sentence(sentence, claims, facts, True) == [], sentence.text
