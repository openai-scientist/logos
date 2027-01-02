"""The Writing Bank gives a threat signals: conditions on facts of a study that show the threat
may apply. Code computes each fact from the result package, says which conditions hold, brings a
threat whose signal holds to the reader even when the bank ties it nowhere, and keeps the reader
from setting it aside on a ground that leaves the fact out."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from types import SimpleNamespace

from logos_contract.artifacts import ExperimentResultPackage
from logos_contract.artifacts.experiment_result import DecisionRule

from logos_writing.bank.threats import frame_threats
from logos_writing.evidence import build_ledger
from logos_writing.threat_reading import SecondRead, ThreatRead, read_problems, read_threats
from logos_writing.threat_signals import FACTS, holding, inconclusive, study_facts

from .support.data import erp_bytes

PKG = ExperimentResultPackage.model_validate(json.loads(erp_bytes()))
RELEASE = Path(__file__).parent / "fixtures" / "writing_bank" / "release-2026.11.13.json.gz"
POWER = {
    "id": "vt.low-power",
    "name": "Low power",
    "mechanism": "m.",
    "mitigation": "power analysis.",
    "status": "draft",
    "signals": [
        {"fact": "inconclusive_tests", "atLeast": 1, "means": "An interval holds both."},
    ],
}


def test_the_facts_of_the_dropout_study_are_computed_from_its_package():
    # Five seeds per model, one dataset, three confirmatory tests of which two have an interval
    # that holds both zero and a gain (A2, A3), the independence of students violated twice, one
    # analysis added after the lock, and every compared model tuned on a grid.
    assert study_facts(PKG) == {
        "runs_per_condition": 5,
        "datasets": 1,
        "confirmatory_tests": 3,
        "inconclusive_tests": 2,
        "violated_assumptions": 2,
        "unplanned_analyses": 1,
        "untuned_comparisons": 0,
    }


def test_an_interval_is_inconclusive_when_it_holds_no_effect_and_a_meaningful_one():
    rule = DecisionRule(null_value=0.0, direction="greater", min_effect=0.05)
    assert inconclusive(-0.01, 0.06, rule)
    assert not inconclusive(-0.01, 0.04, rule)  # rules a meaningful gain out
    assert not inconclusive(0.01, 0.2, rule)  # rules no effect out
    less = DecisionRule(null_value=0.0, direction="less", min_effect=None)
    assert inconclusive(-0.2, 0.0, less) and not inconclusive(0.0, 0.2, less)


def test_a_compared_pair_with_one_side_untuned_is_counted():
    spec = PKG.protocol.specification
    untuned = [
        t.model_copy(update={"grid": {}}) if t.treatment_id == "LR-E" else t
        for t in spec.treatments
    ]
    pkg = PKG.model_copy(
        update={
            "protocol": PKG.protocol.model_copy(
                update={"specification": spec.model_copy(update={"treatments": untuned})}
            )
        }
    )
    # LR-E is compared with GB-E in A3.
    assert study_facts(pkg)["untuned_comparisons"] == 1


def test_a_signal_holds_on_its_bound_and_never_on_a_fact_code_does_not_compute():
    facts = {"datasets": 1, "confirmatory_tests": 3}
    one = {"signals": [{"fact": "datasets", "atMost": 1, "means": "One dataset."}]}
    assert holding(one, facts) == [
        {"fact": "datasets", "value": 1, "ref": "signals.datasets", "means": "One dataset."}
    ]
    assert holding({"signals": [{"fact": "datasets", "atMost": 0, "means": "x"}]}, facts) == []
    assert holding({"signals": [{"fact": "unknown", "atLeast": 0, "means": "x"}]}, facts) == []
    assert holding({}, facts) == []


def test_every_fact_the_bank_names_is_one_code_computes():
    release = json.loads(gzip.decompress(RELEASE.read_bytes()))
    named = {s["fact"] for t in release["collections"]["threats"] for s in t.get("signals") or []}
    assert named and named <= set(FACTS)


def test_a_threat_the_bank_ties_nowhere_is_read_when_its_signal_holds():
    frame = SimpleNamespace(collections={"threats": [POWER]}, designs={}, blueprint={})
    assert frame_threats(frame) == []
    (found,) = frame_threats(frame, None, study_facts(PKG))
    assert found["tied_to"] == ["signal:inconclusive_tests"] and found["signals"]


def _reading(applies: str, refs: list[str]) -> ThreatRead:
    return ThreatRead.model_validate(
        {"readings": [{"threat": POWER["id"], "applies": applies, "ground": "g", "refs": refs}]}
    )


def test_a_threat_whose_signal_holds_is_set_aside_only_on_a_ground_that_cites_the_fact():
    facts = study_facts(PKG)
    signs = {POWER["id"]: holding(POWER, facts)}
    record = {"protocol": {"population": "p"}, "signals": facts}
    ledger = build_ledger(PKG)
    told = read_problems(
        _reading("no", ["protocol.population"]), [POWER], set(), record, ledger, None, signs
    )
    assert any("signals.inconclusive_tests = 2" in p for p in told)
    cited = _reading("no", ["signals.inconclusive_tests"])
    assert read_problems(cited, [POWER], set(), record, ledger, None, signs) == []
    # A "yes" or an "unclear" answers the signal without citing it.
    yes = _reading("yes", ["protocol.population"])
    assert read_problems(yes, [POWER], set(), record, ledger, None, signs) == []


def test_the_reader_is_given_the_signals_that_hold_with_the_fact_and_the_table_keeps_them():
    seen = []

    def ask(ctx, name, *, role, system, task, schema, check):
        seen.append(task)
        body = (
            {"readings": [{"threat": POWER["id"], "applies": "unclear"}]}
            if schema is ThreatRead
            else {"verdicts": [{"threat": POWER["id"], "reading": "agree"}]}
        )
        out = schema.model_validate(body)
        assert schema in (ThreatRead, SecondRead)
        return out, check(out, True)

    ctx = SimpleNamespace(settings=SimpleNamespace(verify_model_role="review"))
    evidence = SimpleNamespace(pkg=PKG, ledger=build_ledger(PKG))
    (row,) = read_threats(ask, ctx, [POWER], {"protocol": {}}, evidence)
    (given,) = seen[0]["threats"]
    assert given["signals"][0]["value"] == 2 and seen[0]["facts"]["datasets"] == 1
    assert row["signals"][0]["ref"] == "signals.inconclusive_tests"
