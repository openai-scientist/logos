"""Data and Methods from a record of another design than the prediction study: an association
study on a researcher's own file, with an exploration part and a confirmation part and no model
to train. What its record says it has none of is never printed as a value, a count says what it
counts, the record's own identifiers are said in words, and no part is called a training set."""

import gzip
import json
import re
from pathlib import Path

from logos_contract.artifacts import ExperimentResultPackage

from logos_writing.evidence import build_evidence
from logos_writing.tokens import render
from logos_writing.verbalize import HELD, code_sections, identifiers_of

FIXTURE = Path(__file__).parent / "fixtures" / "association_erp.json.gz"
PKG = ExperimentResultPackage.model_validate(json.loads(gzip.decompress(FIXTURE.read_bytes())))
EVIDENCE = build_evidence(PKG)
SECTIONS = code_sections(EVIDENCE, [], {})
SENTENCES = [x.text for s in SECTIONS.values() for p in s.paragraphs for x in p.sentences]
#: Each sentence as the paper prints it, without what it holds as a name (code, placeholders).
PRINTED = [
    render(HELD.sub(lambda m: m[0] if m[0].startswith("{{") else " ", t), EVIDENCE.ledger, {}, str)
    for t in SENTENCES
]
TEXT = " ".join(PRINTED)


def test_the_record_is_of_another_design_than_the_prediction_study():
    data = PKG.provenance.data[0]
    assert data.license.startswith("none:") and data.states["license"] == "none_by_nature"
    assert all(not x.n_train for x in PKG.design.randomization.splits)
    assert any(c.command.startswith("none:") for c in PKG.provenance.code)


def test_what_the_record_says_it_has_none_of_is_never_printed_as_a_value():
    assert "none:" not in TEXT
    opening = PRINTED[0]
    assert opening == "We used *data.csv*."
    assert "The record gives no version, license or citation for it: own unpublished data." in TEXT
    # A command the record says does not exist is not printed as one to run.
    assert not any("`none:" in t for t in SENTENCES)
    assert "The record gives no command for pipeline-source" in TEXT


def test_a_count_says_what_it_counts_and_no_part_is_called_a_training_set():
    assert "2,193 records (confirmation) and 2,231 records (exploration)" in TEXT
    assert "for training" not in TEXT and "for testing" not in TEXT
    assert "The confirmation part (random rows) holds 2,193 records" in TEXT


def test_the_record_s_own_identifiers_are_said_in_words():
    known = identifiers_of(PKG)
    assert {"logistic_regression", "random_rows"} <= known
    assert "logistic regression" in TEXT and "random rows" in TEXT
    assert not re.search(r"\blogistic_regression\b|\brandom_rows\b", TEXT)
    # A column keeps its name whatever it looks like.
    columns = {c for g in PKG.protocol.specification.inputs for c in g.column_names or []}
    assert not known & columns


def test_each_work_the_record_names_by_a_doi_is_looked_up_and_cited_where_it_is_used():
    from logos_writing.sources import Source
    from logos_writing.steps.intake import record_works

    works = record_works(PKG)
    assert [w.split(",")[0] for w in works] == ["Schuirmann", "Lakens"]
    assert all("doi:" in w for w in works)
    # Without the works among the sources, the authors are asked for the reference.
    assert "the publication or software reference of logistic regression" in " ".join(SENTENCES)
    found = [
        Source(key=key, citation=w, note="", status="verified", authors=[name], year=year)
        for key, w, name, year in (
            ("schuirmann1987", works[0], "Schuirmann, D. J.", 1987),
            ("lakens2017", works[1], "Lakens, D.", 2017),
        )
    ]
    text = " ".join(
        x.text
        for s in code_sections(EVIDENCE, found, {}).values()
        for p in s.paragraphs
        for x in p.sentences
    )
    # Both works of the one reference are cited where the analyses that name it are described.
    assert (
        "The logistic regression and the confidence interval were used as published "
        "[@schuirmann1987; @lakens2017]" in text
    )
    # Two of the record's models name no work: for the models the authors are still asked.
    assert sum(t.reference is None for t in PKG.protocol.specification.treatments) == 2
    assert "Logistic regression is cited as [[To be completed by the authors" in text


def test_a_third_record_a_regression_split_by_time_is_written_whole_too():
    from logos_contract.artifacts.experiment_result import check_result_package

    from logos_writing.record_prose import carried_problems

    raw = gzip.decompress((FIXTURE.parent / "regression_erp.json.gz").read_bytes())
    pkg = ExperimentResultPackage.model_validate(json.loads(raw))
    assert check_result_package(pkg) == []
    evidence = build_evidence(pkg)
    sections = code_sections(evidence, [], {})
    printed = " ".join(
        render(
            HELD.sub(lambda m: m[0] if m[0].startswith("{{") else " ", x.text),
            evidence.ledger,
            {},
            str,
        )
        for s in sections.values()
        for p in s.paragraphs
        for x in p.sentences
    )
    assert "none:" not in printed and " the the " not in printed
    assert not re.search(r"\b[a-z]+_[a-z_]+\b", printed)
    assert "Rolling origin over six test months" in printed
    assert "Supplementary Table S3 names the columns of each group." in printed
    for section in sections.values():
        for p in section.paragraphs:
            facts = [x.text for x in p.sentences]
            assert carried_problems(facts, facts) == [], p.paragraph_id
