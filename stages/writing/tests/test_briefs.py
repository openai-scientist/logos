"""What the models are given to read: each thing the record says stands once, a field that holds
nothing is not listed, and a result has one line with its parts."""

import json

from logos_contract.artifacts import ExperimentResultPackage

from logos_writing.evidence import build_evidence
from logos_writing.sources import Source
from logos_writing.steps.common import (
    SAID_ONCE,
    checks_brief,
    ledger_line,
    ledger_lines,
    said_once,
    sources_brief,
    without_empties,
)

from .support.data import erp_bytes

EVIDENCE = build_evidence(ExperimentResultPackage.model_validate(json.loads(erp_bytes())))


def test_a_field_that_holds_nothing_is_not_listed_and_a_list_keeps_its_places():
    record = {"a": None, "b": "", "c": [], "d": {"e": None}, "f": [None, {"g": 0, "h": ""}]}
    assert without_empties(record) == {"f": [None, {"g": 0}]}


def test_a_long_text_stands_where_it_is_first_said_and_by_its_place_elsewhere():
    text, short = "x" * SAID_ONCE, "short"
    record = {"first": {"why": text}, "then": [{"why": text}, {"why": short}, {"why": short}]}
    assert said_once(record) == {
        "first": {"why": text},
        "then": [{"why": "the same as first.why"}, {"why": short}, {"why": short}],
    }


def test_a_check_several_analyses_share_is_given_once_with_the_ids_of_all():
    (one, *_) = EVIDENCE.pkg.results.checks
    twin = one.model_copy(update={"check_id": "again", "analysis_id": "A9"})
    (told,) = checks_brief([one, twin])
    assert told["check_ids"] == [one.check_id, "again"]
    assert told["analysis_ids"] == [one.analysis_id, "A9"]


def test_a_result_has_one_line_with_its_interval_its_ends_and_its_count():
    """COIL run b3be2513: 405 lines and 50,898 characters, each label said four times."""
    lines = ledger_lines(EVIDENCE)
    (line,) = [x for x in lines if x.startswith("A1 = ")]
    assert "; A1.ci = [" in line and "its 95% interval" in line
    assert not [x for x in lines if x.startswith("A1.ci = ")]
    # An end is given only where it prints otherwise than in the interval.
    assert "A1.lo = " not in line
    # The line that gives a key is that of the result it is part of.
    assert ledger_line(EVIDENCE, "A1.ci") == line == ledger_line(EVIDENCE, "A1")
    assert ledger_line(EVIDENCE, "no-such-key") == ""


def test_a_source_names_its_sentences_by_their_places_where_the_call_gives_them():
    source = Source(
        key="k", citation="c", status="verified", note="", title="T",
        abstract="Weighting raised the score. Sampling did not.",
    )  # fmt: skip
    (whole,) = sources_brief([source])
    assert whole["abstract"].startswith("Weighting raised") and "abstract_sentences" not in whole
    (placed,) = sources_brief([source], by_span=True)
    assert "abstract" not in placed
    assert placed["abstract_sentences"] == ["k#abstract.1", "k#abstract.2"]
