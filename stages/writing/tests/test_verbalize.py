from logos_contract.artifacts import ExperimentResultPackage

from logos_writing.evidence import build_evidence
from logos_writing.exhibits import shown
from logos_writing.journal import PROFILES
from logos_writing.paper import Frame, Sentence, typed_numbers
from logos_writing.tokens import render
from logos_writing.verbalize import code_sections, core_problems, data_section

from .support.data import erp_bytes, erp_silent_bytes, erp_with

EVIDENCE = build_evidence(ExperimentResultPackage.model_validate_json(erp_bytes()))
SECTIONS = code_sections(EVIDENCE, [], {})


def _text(section_id: str) -> str:
    sec = SECTIONS[section_id]
    return render(" ".join(p.text for p in sec.paragraphs), EVIDENCE.ledger, {}, lambda k: "")


def test_methods_states_what_the_package_holds_and_leaves_the_rest_to_the_authors():
    methods = _text("methods")
    assert "LR-E (baseline) is LogisticRegression (L2) on group E, tuned over C ∈ {0.1, 1, 10}" in (
        methods
    )
    assert (
        "Hyperparameters were selected by grid search with five-fold cross-validation on the "
        "training part of each split, by recall at 20% flagged" in methods
    )
    assert "One-hot encoding of the categorical columns was fitted on the training part" in methods
    assert "[[To be completed by the authors: whether" not in methods
    assert "locked on 27 October 2026 at 10:50 UTC, before the first run" in methods
    assert "the verdicts are decided from the runs as first made" in methods
    assert "+0.115 [0.097, 0.134] for A1" in methods
    assert "SHA-256 a37d93bca804…" in methods and "record does not" not in methods.lower()


def _methods_of(erp: bytes) -> str:
    evidence = build_evidence(ExperimentResultPackage.model_validate_json(erp))
    sec = code_sections(evidence, [], {})["methods"]
    return render(" ".join(p.text for p in sec.paragraphs), evidence.ledger, {}, lambda k: "")


def test_a_record_silent_on_tuning_and_preprocessing_leaves_both_to_the_authors():
    methods = _methods_of(erp_silent_bytes())
    # The models carry grids, so tuning happened; how is the authors' to say.
    assert "Hyperparameters were selected by [[To be completed by the authors:" in methods
    # Whether any step learned from the data is unknown: never written as done.
    assert (
        "[[To be completed by the authors: whether any preprocessing step was learned from the "
        "data" in methods
    )
    assert "Each preprocessing step was fitted" not in methods


def test_a_record_that_says_none_is_written_as_none():
    methods = _methods_of(erp_with(preprocessing=[]))
    assert "No preprocessing step was learned from the data" in methods


def test_data_prints_counts_from_the_ledger_with_their_nouns():
    data = _text("data")
    assert "4,424 rows and 37 columns" in data
    assert "2,209 Graduate rows, 1,421 Dropout rows and 794 Enrolled rows" in data
    assert "This left 3,630 records for analysis, with a dropout rate of 39.1%" in data
    assert all(s.origin == "code" for p in SECTIONS["data"].paragraphs for s in p.sentences)


def test_the_code_sentences_meet_the_deviation_obligation():
    keys = " ".join(p.text for p in SECTIONS["methods"].paragraphs)
    assert "{{D1.A1}}" in keys and "{{D1.A1.ci}}" in keys


def test_a_changed_or_moved_code_sentence_is_caught():
    assert core_problems(list(SECTIONS.values()), SECTIONS) == []
    methods = SECTIONS["methods"]
    first = methods.paragraphs[0]
    edited = first.model_copy(
        update={"sentences": [first.sentences[0].model_copy(update={"text": "We predicted."})]}
    )
    broken = methods.model_copy(update={"paragraphs": [edited, *methods.paragraphs[1:]]})
    assert core_problems([SECTIONS["data"], broken], SECTIONS) == [
        "methods: a code-written sentence was changed (methods-1)"
    ]


def test_a_model_cannot_skip_the_checks_by_calling_its_sentence_code():
    frame = Frame(
        evidence=EVIDENCE,
        profile=PROFILES["generic"],
        sources=[],
        labels=set(),
        allowed=typed_numbers(EVIDENCE),
        shown=shown(EVIDENCE),
        core={s.text for sec in SECTIONS.values() for p in sec.paragraphs for s in p.sentences},
    )
    forged = Sentence(text="Recall rose by 0.111 in 12 courses.", origin="code")
    assert frame.sentence_problems("results-1.s1", forged)
    real = SECTIONS["data"].paragraphs[0].sentences[0]
    assert frame.sentence_problems("data-1.s1", real) == []


def test_methods_taken_from_others_are_cited_where_they_are_used_or_left_to_the_authors():
    methods = _text("methods")
    assert (
        "LogisticRegression and HistGradientBoostingClassifier are cited as [[To be completed "
        "by the authors: the publication or software reference of LogisticRegression and "
        "HistGradientBoostingClassifier]]."
    ) in methods
    assert (
        "The paired bootstrap and the percentile interval are cited as [[To be completed by the "
        "authors: the publication of the paired bootstrap and the percentile interval]]."
    ) in methods


def test_the_data_name_the_outcome_classes_and_leave_the_column_names_to_the_authors():
    evidence = build_evidence(ExperimentResultPackage.model_validate_json(erp_bytes()))
    text = " ".join(p.text for p in data_section(evidence, []))
    assert "each row records one of three outcome classes: Graduate, Dropout and Enrolled" in text
    # The two classes left add up to the analysed records; the one with a count of its own is
    # the outcome.
    assert "The outcome analysed is dropout against graduate." in text
    # A count of none prints as words.
    assert "no impossible rows" in render(text, evidence.ledger, {}, lambda k: "")
    assert (
        "[[To be completed by the authors: the names of the columns of each input group]]" in text
    )
