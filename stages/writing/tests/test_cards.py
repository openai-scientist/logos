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
    # This study's own outcome is the one its Data section states, never "n/r".
    assert this[3] == "dropout against graduate"
    # What a card quotes of the study's people, outcome and split fills its cells, each kept
    # only when the abstract holds it word for word.
    part = CARD_ABSTRACTS[KEMPER].split(".")[0][:40]
    quoting = [
        c.model_copy(update={"quotes": {**c.quotes, "population": [part], "split": ["not there"]}})
        if c.card_id == "card-kemper"
        else c
        for c in cards
    ]
    study, _ = comparison_rows(card_atoms(cards, [kemper]), [kemper], pkg, quoting)
    # A reviewer read the table as raw extracts: a quote stands in quotation marks, as the
    # study's own words, and "n/r" stays bare.
    assert study[2] == f"“{part}”" and study[5] == NOT_REPORTED
    assert study[-1].startswith("“") and study[-1].endswith("”")
    # Only the studies whose reported result the literature review recorded are set beside this
    # one, when it recorded any: a paper read for a method reports nothing to compare.
    atoms = card_atoms(cards, [kemper])
    assert [r[0] for r in comparison_rows(atoms, [kemper], pkg, cards, {"card-other"})] == [
        "This study"
    ]
    assert len(comparison_rows(atoms, [kemper], pkg, cards, {"card-kemper"})) == 2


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


def test_a_quote_drops_the_label_a_record_puts_before_an_abstract():
    """A source's record began "Abstract We predict …": the heading of the abstract is the
    record's label, not the authors' words, and is not quoted with them."""
    from logos_writing.cards import NOT_REPORTED, as_quoted

    assert as_quoted("Abstract We predict dropout.") == "“We predict dropout.”"
    assert as_quoted("Abstract: We predict dropout.") == "“We predict dropout.”"
    # A sentence that opens on the word itself keeps it.
    assert as_quoted("Abstract reasoning scores predicted dropout.") == (
        "“Abstract reasoning scores predicted dropout.”"
    )
    assert as_quoted(NOT_REPORTED) == NOT_REPORTED
    # A quotation the source itself holds takes single marks inside the quote.
    assert (
        as_quoted("Using the dataset “Predict” (n = 4).")
        == "“Using the dataset ‘Predict’ (n = 4).”"
    )


KING_ZENG = (
    "We study rare events data, binary dependent variables with dozens to thousands of times "
    "fewer ones (events, such as wars, vetoes, cases of political activism, or epidemiological "
    "infections) than zeros (“nonevents”). First, popular statistical procedures, such as "
    "logistic regression, can sharply underestimate the probability of rare events. We "
    "recommend corrections that outperform existing methods and change the estimates of absolute "
    "and relative risks by as much as some estimated effects reported in the literature. This "
    "enables scholars to save as much as 99% of their (nonfixed) data collection costs or to "
    "collect much more meaningful explanatory variables."
)


def test_a_card_from_the_full_text_rests_on_the_abstract_sentence_of_its_own_subject():
    """I16: King and Zeng's card on prior correction, written from the full text, rested only on
    the abstract's one sentence with a value, on data-collection cost."""
    from logos_contract.artifacts.hypothesis import EvidenceCard

    card = EvidenceCard(
        card_id="card-kz",
        title="Logistic Regression in Rare Events Data",
        findings="For all ranges of subsampling, the Bayesian estimate has a lower RMSE than "
        "logit; virtually the same pattern appears for prior correction as for weighting.",
    )
    atoms = card_atoms([card], [_source("10.1093/x", "card-kz", KING_ZENG)])
    quotes = [a.quote for a in atoms if a.quoted]
    assert quotes[0] == (
        "We recommend corrections that outperform existing methods and change the estimates of "
        "absolute and relative risks by as much as some estimated effects reported in the "
        "literature."
    )
    # the sentence with a value stays, after it, as before
    assert quotes[1:] == [q for q in quotes[1:] if "99%" in q] and len(quotes) == 2


def test_a_paper_kept_twice_is_known_by_its_title_and_says_what_it_found():
    """Joint paper of 25 December 2026: the card that said what van den Goorbergh et al. found had
    no DOI, so the paper cited them for their design and never for their result."""
    from logos_contract.artifacts.hypothesis import EvidenceCard

    abstract = (
        "Models were developed under 4 methods: no correction, undersampling, oversampling, and "
        "SMOTE. The use of SMOTE yielded poorly calibrated models: the probability to belong to "
        "the minority class was strongly overestimated. These corrections did not result in "
        "better discrimination or higher areas under the curve. Copyright © 2022 The Publisher."
    )
    source = _source("10.1/harm", "card-b", abstract).model_copy(
        update={"title": "The harm of corrections: a simulation", "year": 2022}
    )
    twin = EvidenceCard(
        card_id="card-a",
        title="The Harm of Corrections - A Simulation",
        findings="All corrections led to poor calibration, with strong overestimation of the "
        "probability of the minority class, but did not result in better discrimination.",
    )
    quotes = [a.quote for a in card_atoms([twin], [source]) if a.quoted]
    assert any("strongly overestimated" in q for q in quotes)
    assert any("better discrimination" in q for q in quotes)  # the card's second result
    assert not any("Copyright" in q for q in quotes)
    # another DOI is another paper, whatever its title
    other = twin.model_copy(update={"doi": "10.1/other"})
    assert card_atoms([other], [source]) == []


def test_a_table_fragment_is_no_result_and_this_study_shows_its_small_values():
    """I16: Machado et al.'s "result" was "RF -0.01 0.01 0.02 -0.04adult XGB …", and this
    study's row read "+0.000" and "−0.000 to 0.000" for a difference of 0.00034."""
    from types import SimpleNamespace

    from logos_writing.cards import _plain, _signed, is_prose

    assert not is_prose("RF -0.01 0.01 0.02 -0.04adult\nXGB -0.02 0.01 0.02 -0.26")
    assert is_prose("Enrolment variables alone")

    def row(value, low, high):
        return SimpleNamespace(comparison_id="A1", analysis_id="A1", role="primary",
                               estimate=value, ci_low=low, ci_high=high)  # fmt: skip

    def locked(margin):
        rule = SimpleNamespace(min_effect=margin)
        analysis = SimpleNamespace(analysis_id="A1", decision=rule)
        return SimpleNamespace(analyses=lambda: [analysis])

    pkg = locked(None)
    c = row(0.00034, 0.00015, 0.00052)
    assert _signed(c.estimate, c, pkg) == "+0.00034"
    assert f"{_plain(c.ci_low, c, pkg)} to {_plain(c.ci_high, c, pkg)}" == "0.00015 to 0.00052"
    big = row(-0.0251, -0.0276, -0.0226)
    assert _signed(big.estimate, big, pkg) == "−0.025"
    # a value read against a margin of 0.002 is told one decimal finer than it
    near = row(0.0022, 0.0010, 0.0034)
    assert _signed(near.estimate, near, locked(0.002)) == "+0.0022"
