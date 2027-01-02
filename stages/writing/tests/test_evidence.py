import json

import pytest
from logos_contract.artifacts import ExperimentResultPackage
from logos_contract.artifacts.experiment_result import Comparison, DecisionRule

from logos_writing.evidence import build_evidence, judge, rationales_of, source_conflicts
from logos_writing.tokens import render_value

from .support.data import erp_above_ceiling_bytes, erp_bytes, erp_within_ceiling_bytes


def _pkg(change=None) -> ExperimentResultPackage:
    doc = json.loads(erp_bytes())
    if change:
        change(doc)
    return ExperimentResultPackage.model_validate(doc)


def _comparison(est: float, lo: float, hi: float) -> Comparison:
    return Comparison.model_validate(
        {
            "comparison_id": "X",
            "analysis_id": "X",
            "role": "primary",
            "label": "x",
            "metric_id": "m",
            "target_treatment_id": "a",
            "control_treatment_id": "b",
            "run_ids": ["r"],
            "excluded": [],
            "estimate": est,
            "ci_low": lo,
            "ci_high": hi,
            "ci_level": 0.95,
            "method": "",
            "per_seed": None,
            "note": None,
        }
    )


def test_the_decision_rule_of_the_package_gives_the_verdicts():
    evidence = build_evidence(_pkg())
    verdicts = {j.hypothesis_id: j.verdict for j in evidence.judgements}
    assert verdicts == {
        "H1": "supported",
        "H2": "not_shown",
        "H4": "not_shown",
        "H3": "deferred",
        "H5": "deferred",
        "H6": "deferred",
    }
    h1 = evidence.judgements[0]
    assert h1.comparison_ids == ["A1"]
    assert "reaches the minimum effect 0.050" in h1.reason
    assert evidence.assumed_rules == []


@pytest.mark.parametrize(
    ("est", "lo", "hi", "rule", "verdict"),
    [
        (0.04, 0.01, 0.07, DecisionRule(direction="greater", min_effect=0.05), "not_shown"),
        (0.06, 0.01, 0.10, DecisionRule(direction="greater", min_effect=0.05), "supported"),
        (-0.05, -0.08, -0.02, DecisionRule(direction="greater"), "contradicted"),
        (-0.05, -0.08, -0.02, DecisionRule(direction="less"), "supported"),
        (0.01, -0.01, 0.03, DecisionRule(direction="greater"), "not_shown"),
    ],
)
def test_judge_applies_direction_null_and_minimum_effect(est, lo, hi, rule, verdict):
    assert judge(_comparison(est, lo, hi), rule)[0] == verdict


def test_an_analysis_without_a_rule_is_judged_by_its_metric_direction_and_noted():
    def no_rule(doc):
        doc["protocol"]["specification"]["analyses"][0]["decision"] = None

    evidence = build_evidence(_pkg(no_rule))
    assert evidence.assumed_rules == ["A1"]
    assert evidence.judgements[0].verdict == "supported"


def test_the_ledger_prints_values_as_the_package_holds_them():
    ledger = build_evidence(_pkg()).ledger
    printed = {
        k: render_value(ledger[k], None)
        for k in ("A1", "A1.ci", "A2", "UCI-697.rows", "H2.verdict", "D1.A1", "runs.planned")
    }
    assert printed == {
        "A1": "+0.111",
        "A1.ci": "[0.092, 0.129]",
        "A2": "−0.031",
        "UCI-697.rows": "4,424 rows",
        "H2.verdict": "not shown",
        "D1.A1": "+0.115",
        "runs.planned": "20 runs",
    }
    assert render_value(ledger["A5"], "pct") == "22.4%"
    assert ledger["D1.A1"].source == "D1" and ledger["A4-171.n"].value == 34


def test_the_label_of_an_n_lowers_a_word_but_keeps_a_record_id_as_it_is():
    ledger = build_evidence(_pkg()).ledger
    assert ledger["mean-LR-E-recall_at_20.n"].label == (
        "denominator of the LR-E, mean over five splits: all splits it is taken over, "
        "not only those it counts"
    )
    assert ledger["mean-GB-ES1-auroc.n"].label == (
        "number of splits the GB-ES1, mean over five splits is taken over"
    )
    assert ledger["A4-171.n"].label.startswith("denominator of the course 171:")


def test_obligations_cover_every_hypothesis_deviation_addition_violation_and_flag():
    obligations = {o.obligation_id: o for o in build_evidence(_pkg()).obligations}
    assert {
        "report-H1",
        "report-H2",
        "report-H4",
        "report-H3",
        "deviation-D1",
        "added-A5",
        "check-independence",
        "check-independence-A3",
        "flag-F-early",
    } <= set(obligations)
    assert obligations["report-H2"].requires == [["H2.verdict"], ["A2"], ["A2.ci", "A2.lo"]]
    assert obligations["report-H2"].section == "results"
    assert obligations["check-independence-A3"].requires == [["A3-course"]]
    assert obligations["report-H3"].section == "methods"


def _within_ceiling() -> ExperimentResultPackage:
    return ExperimentResultPackage.model_validate_json(erp_within_ceiling_bytes())


def test_the_primary_means_print_beside_the_highest_value_the_data_allows():
    ceiling = next(o for o in build_evidence(_within_ceiling()).obligations if o.kind == "ceiling")
    assert ceiling.section == "results" and ceiling.requires[0] == ["ceiling"]
    assert "mean-GB-ES1-recall_at_20" in ceiling.requires[1]


def test_a_ceiling_a_run_passes_bounds_nothing():
    evidence = build_evidence(
        ExperimentResultPackage.model_validate_json(erp_above_ceiling_bytes())
    )
    assert not any(o.kind == "ceiling" for o in evidence.obligations)
    assert not [k for k in evidence.ledger if k.endswith((".of-ceiling", ".room"))]


def test_a_condition_about_a_deviation_is_reported_with_the_deviation_not_again():
    obligations = {o.obligation_id: o for o in build_evidence(_pkg()).obligations}
    conditions = [
        o.what
        for o in obligations.values()
        if o.kind == "condition" and o.obligation_id.startswith("condition-")
    ]
    assert conditions == ["One institution; no external dataset"]
    assert "deviation-D1" in obligations


def test_units_the_exclusion_rule_left_out_bound_the_population_the_results_describe():
    obligations = {o.obligation_id: o for o in build_evidence(_pkg()).obligations}
    excluded = obligations["exclusion"]
    assert excluded.kind == "condition" and excluded.section == "limitations"
    assert "Students still enrolled are excluded" in excluded.what
    assert excluded.what.endswith("not the ones excluded")
    # A file analysed whole excludes nothing, whatever its rule says.
    doc = json.loads(erp_bytes())
    doc["provenance"]["data"][0]["facts"]["analysed"] = doc["provenance"]["data"][0]["rows"]
    whole = build_evidence(ExperimentResultPackage.model_validate(doc))
    assert "exclusion" not in {o.obligation_id for o in whole.obligations}


def test_a_run_value_above_the_stated_ceiling_is_a_source_conflict_for_the_experiment():
    # The package as first built stated 0.5109, which run t18 passes.
    told = source_conflicts(ExperimentResultPackage.model_validate_json(erp_above_ceiling_bytes()))
    assert [c["id"] for c in told] == ["t18.recall_at_20"]
    assert told[0]["severity"] == "critical" and told[0]["owner"] == "experiment"
    assert "0.5141" in told[0]["why"] and "0.5109" in told[0]["why"]
    # Counted as the runs flag (146 of 284 dropouts), the ceiling holds.
    assert source_conflicts(_pkg()) == []


def test_code_computes_how_close_each_treatment_comes_to_the_ceiling():
    ledger = build_evidence(_within_ceiling()).ledger
    share = ledger["mean-GB-ES1-recall_at_20.of-ceiling"]
    assert share.kind == "share" and round(share.value, 3) == 0.986
    assert render_value(ledger["mean-GB-ES1-recall_at_20.room"], None) == "0.007"
    assert render_value(ledger["mean-GB-E-recall_at_20.room"], None) == "0.118"


def test_each_number_a_hypothesis_relies_on_gets_its_rationale():
    from logos_contract.artifacts.hypothesis import HypothesesArtifact

    art = HypothesesArtifact.model_validate(
        {
            "hypotheses": [
                {
                    "id": "H1",
                    "statement": "GB-ES1 beats GB-E.",
                    "prediction": "> 0",
                    "falsify": {
                        "text": "No gain above zero",
                        "zone": [None, 0.0],
                        "unit": "recall",
                    },
                    "quantities": [
                        {
                            "name": "minimum gain",
                            "value": "0.05",
                            "provenance": "chosen",
                            "why": "the smallest gain worth a tutor's time",
                        },
                        {
                            "name": "flag share",
                            "value": "20",
                            "unit": "%",
                            "provenance": "source",
                            "ref": "card-3",
                        },
                    ],
                }
            ]
        }
    )
    told = rationales_of(art)
    assert told == {
        "rationale-H1-1": "H1 uses a minimum gain of 0.05, chosen because the smallest gain worth "
        "a tutor's time.",
        "rationale-H1-2": "H1 uses a flag share of 20%, taken from card-3.",
    }


def test_repeated_random_splits_owe_the_limit_that_their_test_sets_share_units():
    from logos_writing.evidence import split_overlap

    pkg = ExperimentResultPackage.model_validate_json(erp_bytes())
    said = split_overlap(pkg)
    assert said.startswith("Each split draws its test set from the same students")
    assert "intervals of the planned comparisons resample within one split" in said
    assert any(o.obligation_id == "split-overlap" for o in build_evidence(pkg).obligations)
    doc = json.loads(erp_bytes())
    for s in doc["design"]["randomization"]["splits"]:
        s["method"] = "Rolling origin: test on one month, train on every month before it"
    assert split_overlap(ExperimentResultPackage.model_validate(doc)) == ""


def test_a_count_over_the_runs_of_several_splits_says_it_is_a_total_over_their_test_sets():
    ledger = build_evidence(ExperimentResultPackage.model_validate_json(erp_bytes())).ledger
    assert render_value(ledger["A5.n"], None) == "720 flagged dropouts across the 5 test sets"
    # A mean over the splits counts the splits, as before.
    means = [k for k in ledger if k.startswith("mean-") and k.endswith(".n")]
    assert means and all("across" not in render_value(ledger[k], None) for k in means)


def test_the_count_of_a_mean_is_of_what_the_record_says_it_is_taken_over():
    """COIL: the mean over 25 folds had "25 records", and a score taken once had "1 record"."""
    from logos_writing.evidence import noun_of_basis

    assert noun_of_basis("mean over 25 folds", 25) == "folds"
    assert noun_of_basis("mean over 25 folds", 5) == "" == noun_of_basis(None, 5)

    def change(doc):
        doc["results"]["descriptives"][-1]["n"] = 1
        doc["results"]["descriptives"][-2]["basis"] = "mean over 5 folds"

    pkg = _pkg(change)
    ledger = build_evidence(pkg).ledger
    once, folds = (pkg.results.descriptives[n].descriptive_id for n in (-1, -2))
    assert f"{once}.n" not in ledger
    assert "folds" in ledger[f"{folds}.n"].label
