"""A column whose order the researcher confirmed is counted as ordinal levels, in that order; any
other column keeps the measure it was profiled with."""

from __future__ import annotations

from dataclasses import replace

from logos_contract.handoff_dataset import Finding

from logos_dataset.data.pair_fitness import PairFacts, pair_fitness
from logos_dataset.settings import DatasetSettings

LIMITS = DatasetSettings()
BRACKETS = [f"b{i:02d}" for i in range(26)]


def _levels(measure: str, counts: dict[str, int]) -> dict:
    return {
        "type": "string",
        "measure": measure,
        "measure_source": "code",
        "values": [{"value": k, "count": v or None} for k, v in counts.items()],
        "summary": {"n_valid": sum(counts.values()), "n_distinct": len(counts)},
    }


def _scale() -> dict:
    return {
        "type": "numeric",
        "measure": "scale",
        "measure_source": "code",
        "summary": {"n_valid": 1000, "n_distinct": 50},
    }


def _brackets() -> dict[str, int]:
    """Twenty-six ordered pay brackets: the top one is too rare to show a count."""
    return {label: 40 if label != BRACKETS[-1] else 0 for label in BRACKETS}


def _facts(outcome: dict, **changes) -> PairFacts:
    variables = {"x": _scale(), "y": outcome}
    counts = {
        name: [entry["count"] for entry in v["values"]]
        for name, v in variables.items()
        if v.get("values")
    }
    base = PairFacts(
        question_map=[
            {"kind": "exposure", "column": "x", "coverage": "exact", "coverage_by": "researcher"},
            {"kind": "outcome", "column": "y", "coverage": "exact", "coverage_by": "researcher"},
        ],
        variables=variables,
        complete={("x", "y"): 1000},
        level_counts=counts,
        n_rows=1000,
        confirmation_share=1.0,
        findings=[],
        attributes={
            "design": "cross_section",
            "sampling": "census",
            "represents": "yes",
            "confirmed": True,
        },
        repeated=[],
        time_columns=[],
        analysis_unit=None,
        skipped_checks=[],
    )
    return replace(base, **changes)


def _one(facts: PairFacts):
    (found,) = pair_fitness(facts, LIMITS)
    return found


def test_ordered_brackets_with_a_rare_top_level_are_descriptive_until_the_order_is_confirmed():
    outcome = _levels("nominal", _brackets())
    unconfirmed = _one(_facts(outcome))
    assert unconfirmed.claim_ceiling == "descriptive"
    assert "events per parameter" in unconfirmed.sample_strength.reason
    confirmed = _one(_facts(outcome, ordered={"y": BRACKETS}))
    assert confirmed.claim_ceiling == "association"
    assert confirmed.sample_strength.status == "ok"


def test_the_levels_are_counted_in_the_order_the_researcher_gave_not_the_order_shown():
    outcome = _levels("nominal", {"a": 900, "b": 50, "c": 25, "d": 25})
    in_order = _one(_facts(outcome, ordered={"y": ["a", "b", "c", "d"]}))
    middle = _one(_facts(outcome, ordered={"y": ["b", "a", "c", "d"]}))
    # the most balanced cut leaves 100 rows on its smaller side in the first order, 50 in the second
    assert "100.0 events" in in_order.sample_strength.reason
    assert "50.0 events" in middle.sample_strength.reason


def test_an_order_that_does_not_list_exactly_the_levels_of_the_column_is_ignored():
    outcome = _levels("nominal", _brackets())
    for stale in (BRACKETS[:-1], [*BRACKETS, "b26"], BRACKETS[:-1] + ["other"]):
        assert _one(_facts(outcome, ordered={"y": stale})).claim_ceiling == "descriptive", stale


def test_an_order_changes_no_column_that_is_a_number():
    outcome = _levels("nominal", _brackets())
    plain = _one(_facts(outcome))
    ordered = _one(_facts(outcome, ordered={"x": ["a", "b"]}))
    assert ordered.sample_strength == plain.sample_strength
    assert ordered.claim_ceiling == "descriptive"  # y is still read as nominal


def test_a_confirmed_order_does_not_lift_a_ceiling_a_copy_of_the_outcome_holds_down():
    copied = Finding(
        id="near_copy:x+y", check_id="near_copy", category="plausibility", columns=["x", "y"]
    )
    outcome = _levels("nominal", _brackets())
    facts = _facts(outcome, ordered={"y": BRACKETS}, findings=[copied])
    assert _one(facts).claim_ceiling == "descriptive"
