"""A statement code drafts from the record keeps the rules every statement keeps: its writer may
leave it as given, so a draft that breaks one costs the writer a repair it cannot avoid."""

from __future__ import annotations

import json

import pytest
from logos_contract.artifacts import ExperimentResultPackage

from logos_writing.evidence import build_evidence
from logos_writing.paper import VERDICT_LABEL, bare_verdict, typed_number_problems, typed_numbers
from logos_writing.steps.axis import seed
from logos_writing.style import split_sentences

from .support import data

RECORDS = [
    data.erp_bytes,
    data.erp_within_ceiling_bytes,
    data.f1_leak_bytes,
    data.f2_regression_bytes,
    data.f3_null_bytes,
    data.f4_failed_run_bytes,
    data.f5_minimal_bytes,
]


@pytest.mark.parametrize("record", RECORDS, ids=lambda f: f.__name__)
def test_every_draft_code_writes_keeps_the_verdict_and_number_rules(record):
    pkg = ExperimentResultPackage.model_validate(json.loads(record()))
    evidence = build_evidence(pkg)
    allowed = typed_numbers(evidence)
    for s in seed(evidence, []):
        text = s.text or ""
        assert not bare_verdict(text), (s.statement_id, text)
        assert not any(VERDICT_LABEL.search(x) for x in split_sentences(text)), s.statement_id
        assert typed_number_problems(text, evidence.ledger, allowed) == [], (s.statement_id, text)


def test_a_withheld_claim_is_said_with_its_verdict_in_a_sentence():
    pkg = ExperimentResultPackage.model_validate(json.loads(data.erp_bytes()))
    for o in build_evidence(pkg).obligations:
        if o.kind == "withheld_claim":
            assert " was {{" in o.what and not bare_verdict(o.what)
