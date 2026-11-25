from logos_contract.artifacts import EvidenceArtifact

from logos_writing.cards import card_atoms, claims_of, quote_for
from logos_writing.sources import Source

from .support.data import CARD_ABSTRACTS, CARDS

KEMPER = "10.1080/21568235.2020.1718520"


def _source(doi: str, card_id: str, abstract: str = "") -> Source:
    return Source(
        key=card_id.removeprefix("card-"),
        citation=doi,
        note="",
        status="verified",
        doi=doi,
        abstract=abstract,
        card_id=card_id,
    )


def test_a_card_sentence_rests_on_the_sentence_of_the_abstract_that_says_it_as_it_stands():
    abstract = CARD_ABSTRACTS[KEMPER]
    quote = quote_for("Predictions from the first semester alone were less accurate.", abstract)
    assert quote == "Predictions from the first semester alone were less accurate."
    assert quote in abstract
    assert quote_for("Social integration explains dropout better than grades do.", abstract) == ""


def test_two_results_a_card_joins_with_a_semicolon_are_two_atoms_each_with_its_own_quote():
    abstract = (
        "Under the enrollment-only setting, Logistic Regression achieves the best performance "
        "(recall = 0.697; F1 = 0.651). After incorporating first-semester features, performance "
        "improves (recall = 0.792; F1 = 0.779). Second-semester records were added to a model."
    )
    card = (
        "Enrollment-only Logistic Regression achieves recall = 0.697 and F1 = 0.651; "
        "incorporating first-semester features improves recall to 0.792 and F1 to 0.779."
    )
    first, second = claims_of(card)
    assert quote_for(first, abstract, result=True).startswith("Under the enrollment-only")
    assert quote_for(second, abstract, result=True).startswith("After incorporating")
    # A semicolon inside brackets joins values, not claims.
    assert claims_of("It improved (recall = 0.79; F1 = 0.78).") == [
        "It improved (recall = 0.79; F1 = 0.78)."
    ]
    # A result is said only by a sentence that gives its values.
    told = "adding second-semester records yielded 0.935 and 0.080."
    assert quote_for(told, abstract, result=True) == ""
    assert quote_for("Records of 4,424 students.", "We used records of 4424 students.") != ""


def test_every_sentence_of_a_card_whose_paper_is_verified_is_an_atom_with_its_quote_or_none():
    cards = EvidenceArtifact.model_validate(CARDS).cards
    sources = [
        _source(KEMPER, "card-kemper", CARD_ABSTRACTS[KEMPER]),
        _source("10.3102/00346543045001089", "card-tinto"),
    ]
    atoms = card_atoms(cards, sources)
    kemper = [a for a in atoms if a.card_id == "card-kemper"]
    assert [a.atom_id for a in kemper] == ["CARD:card-kemper.finding1", "CARD:card-kemper.finding2"]
    assert all(a.quoted and a.quote in CARD_ABSTRACTS[KEMPER] for a in kemper)
    tinto = [a for a in atoms if a.card_id == "card-tinto"]
    assert tinto and not any(a.quoted for a in tinto)
    unverified = [s.model_copy(update={"status": "unresolved"}) for s in sources]
    assert card_atoms(cards, unverified) == []


def test_the_prior_studies_are_set_beside_this_one_in_their_own_words_and_n_r_elsewhere():
    from logos_contract.artifacts import ExperimentResultPackage

    from logos_writing.cards import NOT_REPORTED, comparison_rows

    from .support.data import erp_bytes

    pkg = ExperimentResultPackage.model_validate_json(erp_bytes())
    cards = EvidenceArtifact.model_validate(CARDS).cards
    kemper = _source(KEMPER, "card-kemper", CARD_ABSTRACTS[KEMPER]).model_copy(
        update={"authors": ["Kemper, L.", "Vorhoff, G."], "year": 2020}
    )
    rows = comparison_rows(card_atoms(cards, [kemper]), [kemper], pkg)
    study, this = rows
    # Two authors are both named; "et al." stands for three or more.
    assert study[0] == "Kemper and Vorhoff (2020)" and study[1] == NOT_REPORTED
    assert "first semester alone were less accurate" in study[-1]
    assert this[0] == "This study" and "+0.111" in this[-1]


def test_a_theory_a_source_states_is_an_atom_and_its_timing_follows_the_hypotheses_drawn_on_it():
    from logos_contract.artifacts import EvidenceCard

    from logos_writing.cards import theories

    abstract = (
        "Drawing on Tinto's model of student integration, we examine first-year dropout. "
        "Academic integration in the first term predicted persistence."
    )
    card = EvidenceCard(
        card_id="card-tinto",
        title="t",
        doi="10.1/tinto",
        theory="Drawing on Tinto's model of student integration, we examine first-year dropout.",
        hypothesis_ids=["H1"],
    )
    atoms = card_atoms([card], [_source("10.1/tinto", "card-tinto", abstract)])
    theory = [a for a in atoms if a.kind == "theory"]
    assert theory and theory[0].quoted and "Tinto" in theory[0].quote
    told = theories(atoms, [card])
    assert told == [
        {
            "atom_id": theory[0].atom_id,
            "key": "tinto",
            "theory": theory[0].quote,
            "drawn_on_before": ["H1"],
        }
    ]
