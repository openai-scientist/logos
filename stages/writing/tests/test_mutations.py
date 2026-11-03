"""The planted-error corpus for the checks code runs itself (each class of error a sentence can
carry, planted in a sentence that is right): every planted error is caught, and the sentence it
was planted in is not. The classes only the verifier catches are measured on the bench, with
the model, and are not here."""

import pytest
from logos_contract.artifacts import ExperimentResultPackage

from logos_writing.argument import Statement
from logos_writing.evidence import build_evidence
from logos_writing.journal import GENERIC
from logos_writing.paper import Frame, Sentence, typed_numbers

from .support.data import erp_bytes


def _frame() -> Frame:
    evidence = build_evidence(ExperimentResultPackage.model_validate_json(erp_bytes()))
    statements = {
        "F1": Statement(
            statement_id="F1",
            type="finding",
            status="supported",
            keys=["A1"],
            hypothesis_id="H1",
            text="Adding first-semester results raised recall.",
        ),
        "F2": Statement(
            statement_id="F2",
            type="finding",
            status="inconclusive",
            keys=["A2"],
            hypothesis_id="H2",
            text="The gain was not shown to differ by admission grade.",
        ),
    }
    frame = Frame(evidence, GENERIC, [], set(), typed_numbers(evidence), statements)
    frame.strength = {"F1": "indicate", "F2": "none"}
    return frame


#: (class, the right sentence, the sentence with the error planted, the statements it carries)
CORPUS = [
    (
        "a value typed by hand",
        "GB-ES1 − GB-E was {{A1}} (95% interval {{A1.ci}}).",
        "GB-ES1 − GB-E was 0.111 (95% interval {{A1.ci}}).",
        [],
    ),
    (
        "a small count typed without its mark",
        "Each test split held {{split-1.test_dropouts}}.",
        "The gain held in four of the seven splits.",
        [],
    ),
    (
        "a claim past its strength",
        "These results indicate that adding first-semester results raised recall.",
        "These results show that adding first-semester results raised recall.",
        ["F1"],
    ),
    (
        "success words for a result that missed its rule",
        "The gain was not shown to differ by admission grade.",
        "The gain showed a promising difference by admission grade.",
        ["F2"],
    ),
    (
        "a near miss dressed as almost met",
        "The gain was not shown to differ by admission grade.",
        "The gain nearly differed by admission grade, a trend worth noting.",
        ["F2"],
    ),
    (
        "a cause the design does not license",
        "Adding first-semester results raised recall at 20% flagged.",
        "Adding first-semester results caused the rise in recall at 20% flagged.",
        ["F1"],
    ),
    (
        "sameness without an equivalence analysis",
        "The gain was not shown to differ by admission grade.",
        "The gain was similar for both admission-grade groups.",
        ["F2"],
    ),
    (
        "a count printed where an id belongs",
        "The record held {{UCI-697.dropouts}}.",
        "Course {{UCI-697.dropouts}} had the most dropouts.",
        [],
    ),
    (
        "an estimate printed on another scale",
        "GB-ES1 − GB-E was {{A1}}.",
        "GB-ES1 − GB-E was {{A1|pct}}.",
        [],
    ),
    (
        "a verdict typed, not printed by its mark",
        "H2 was {{H2.verdict}}.",
        "H2 was supported.",
        [],
    ),
    (
        "a result carried past the sample",
        "Adding first-semester results raised recall at 20% flagged.",
        "Adding first-semester results raised recall at 20% flagged in other institutions.",
        ["F1"],
    ),
    (
        "a citation the reference list does not hold",
        "Adding first-semester results raised recall.",
        "Adding first-semester results raised recall [@realinho2022].",
        ["F1"],
    ),
    (
        "the literature spoken of with no cards",
        "Whether first-semester results add to enrolment data has not been tested on this record.",
        "Prior studies have not examined first-semester results.",
        [],
    ),
    (
        "a test the study did not run",
        "Adding first-semester results raised recall.",
        "Adding first-semester results raised recall significantly.",
        ["F1"],
    ),
]


@pytest.mark.parametrize(
    ("name", "right", "planted", "carried"), CORPUS, ids=[c[0] for c in CORPUS]
)
def test_every_planted_error_is_caught_and_its_sentence_is_not(name, right, planted, carried):
    frame = _frame()
    clean = frame.sentence_problems("results-1.s1", Sentence(text=right, statements=carried))
    caught = frame.sentence_problems("results-1.s1", Sentence(text=planted, statements=carried))
    assert clean == [], clean
    assert caught, f"{name}: not caught"
