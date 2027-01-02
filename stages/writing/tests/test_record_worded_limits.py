"""The paper keeps what the record says of a claim and of a check: a claim the producer withholds
is said beside the verdict of its rule, and a limitation worded from the record keeps the
record's numbers and cites no key the record does not name."""

import json

from logos_contract.artifacts import ExperimentResultPackage

from logos_writing.argument import Statement
from logos_writing.evidence import build_evidence
from logos_writing.paper import typed_numbers
from logos_writing.steps.axis import record_key_problems, seed
from logos_writing.tokens import typed_number_problems

from .support.data import erp_bytes

WITHHELD = {"value": "inconclusive", "codes": ["not_computed"], "reason": "computed once"}
CHECK = {
    "check_id": "A1-vif",
    "analysis_id": "H1-analysis",
    "assumption": "vif above 10",
    "status": "violated",
    "evidence": "value 22.68",
}


def _pkg(assessment=None, check=None, conditions=None) -> ExperimentResultPackage:
    doc = json.loads(erp_bytes())
    doc["results"]["verdicts"] = [
        {
            "hypothesis_id": "H1",
            "verdict": "supported",
            "reason": "the interval lies below the margin",
            "analysis_ids": ["H1-analysis"],
            "comparison_ids": ["A1"],
        }
        | ({"assessment": assessment} if assessment else {})
    ]
    if check is not None:
        doc["results"]["checks"] = [*doc["results"].get("checks", []), check]
    if conditions is not None:
        doc.setdefault("quality", {}).setdefault("assurance", {})["conditions"] = conditions
    return ExperimentResultPackage.model_validate(doc)


def _obligation(evidence, oid):
    return next((o for o in evidence.obligations if o.obligation_id == oid), None)


def test_a_withheld_claim_leaves_the_verdict_open_and_is_a_limitation_of_its_own():
    evidence = build_evidence(_pkg(assessment=WITHHELD))
    # one verdict in the whole paper: "supported" beside a claim left open was read as supported
    assert evidence.ledger["H1.verdict"].value == "left open"
    assert "H1.claim" not in evidence.ledger
    assert next(j for j in evidence.judgements if j.hypothesis_id == "H1").verdict == "open"
    withheld = _obligation(evidence, "claim-H1")
    assert withheld.kind == "withheld_claim" and withheld.section == "limitations"
    assert "{{H1.verdict}}" in withheld.what and "computed once" in withheld.what
    limit = next(s for s in seed(evidence, []) if s.statement_id == "LIM-claim-H1")
    assert limit.type == "limitation" and set(limit.keys) == {"H1.verdict"}


def test_a_claim_the_producer_does_not_withhold_adds_nothing():
    evidence = build_evidence(_pkg(assessment={"value": "supported", "codes": [], "reason": ""}))
    assert _obligation(evidence, "claim-H1") is None
    assert evidence.ledger["H1.verdict"].value == "supported"


def test_a_violated_check_cites_the_number_it_measured_and_no_estimate_of_a_comparison():
    evidence = build_evidence(_pkg(check={**CHECK, "value": 22.68}))
    assert evidence.ledger["A1-vif.value"].value == 22.68
    requires = _obligation(evidence, "check-A1-vif").requires
    # the measured number is a group of its own, before the comparisons the assumption bears on
    assert requires[0] == ["A1-vif.value"]
    limit = next(s for s in seed(evidence, []) if s.statement_id == "LIM-A1-vif")
    assert limit.keys[0] == "A1-vif.value"


def test_a_check_with_no_number_asks_for_no_number_key():
    evidence = build_evidence(_pkg(check=CHECK))
    requires = _obligation(evidence, "check-A1-vif").requires
    assert not any(k.endswith(".value") for group in requires for k in group)


def test_a_limitation_worded_from_the_record_may_cite_no_key_the_record_does_not_name():
    evidence = build_evidence(_pkg(check={**CHECK, "value": 22.68}))
    seeds = {s.statement_id: s for s in seed(evidence, [])}
    wrong = Statement(
        statement_id="LIM-A1-vif",
        type="limitation",
        status="bounded",
        text="The check reports a VIF of {{A1}}.",
    )
    right = wrong.model_copy(update={"text": "The check reports a VIF of {{A1-vif.value}}."})
    assert record_key_problems(wrong, seeds, evidence)
    assert record_key_problems(right, seeds, evidence) == []


def test_the_numbers_of_a_condition_kept_in_the_record_s_words_are_the_record_s():
    said = "the smallest difference those rows detect is 0.56 standard deviations"
    evidence = build_evidence(_pkg(conditions=[said]))
    assert any(o.kind == "condition" and o.what == said for o in evidence.obligations)
    allowed = typed_numbers(evidence)
    assert typed_number_problems(said[:1].upper() + said[1:] + ".", evidence.ledger, allowed) == []
    assert typed_number_problems("The rows detect 0.56 of it.", evidence.ledger, allowed) == [
        "0.56"
    ]


def test_a_hypothesis_the_record_s_words_name_has_its_verdict_printed_by_its_mark():
    """v139, v140: the record's condition says "(H3 deferred)". One rule has every verdict
    printed by its mark and another kept the record's limitation to the keys the record names,
    so the statement was sent back whichever way it was worded. The mark of a hypothesis the
    record's words name is the record's word for its verdict."""
    evidence = build_evidence(_pkg(check={**CHECK, "value": 22.68}))
    seeds = {s.statement_id: s for s in seed(evidence, [])}
    hypothesis = evidence.pkg.protocol.specification.hypotheses[0].hypothesis_id
    limit = seeds["LIM-A1-vif"]
    seeds["LIM-A1-vif"] = limit.model_copy(update={"text": f"{limit.text} ({hypothesis} deferred)"})
    said = limit.model_copy(update={"text": f"{hypothesis} was {{{{{hypothesis}.verdict}}}}."})
    assert record_key_problems(said, seeds, evidence) == []
    # A verdict of a hypothesis the record's words do not name is still no key of the record.
    seeds["LIM-A1-vif"] = limit
    assert record_key_problems(said, seeds, evidence)


def test_the_counts_a_threat_rests_on_are_in_the_ledger_under_the_names_its_reading_cites():
    """v139: "Seven analyses were added after the lock" could only be typed, so the statement
    was sent back and kept its draft. The facts code counts for the bank's signals are ledger
    counts, printed by mark with what they count."""
    from logos_writing.threat_signals import study_facts
    from logos_writing.tokens import render_value

    evidence = build_evidence(_pkg(check=CHECK))
    facts = study_facts(evidence.pkg)
    assert facts and all(f"signals.{name}" in evidence.ledger for name in facts)
    entry = evidence.ledger["signals.confirmatory_tests"]
    assert entry.kind == "count" and entry.value == facts["confirmatory_tests"]
    assert render_value(entry, None).endswith(
        "confirmatory test" if entry.value == 1 else "confirmatory tests"
    )
