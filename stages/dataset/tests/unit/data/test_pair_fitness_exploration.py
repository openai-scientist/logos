"""A pair whose outcome checks read no row is not judged, which is not the same as clean."""

from __future__ import annotations

from logos_dataset.data.pair_fitness import PairFacts, pair_fitness
from logos_dataset.settings import DatasetSettings

SCALE = {"type": "numeric", "measure": "scale", "summary": {"n_valid": 1000, "n_distinct": 50}}
QUESTION = [
    {"kind": kind, "column": column, "coverage": "exact", "coverage_by": "researcher"}
    for kind, column in (("exposure", "x"), ("outcome", "y"), ("covariate", "z"))
]


def _measurement(skipped: list[dict]):
    facts = PairFacts(
        question_map=QUESTION,
        variables={"x": SCALE, "y": SCALE, "z": SCALE},
        complete={("x", "y"): 1000},
        level_counts={},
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
        skipped_checks=skipped,
    )
    [pair] = pair_fitness(facts, DatasetSettings())
    return pair.measurement


def test_the_leakage_check_that_read_no_row_leaves_the_measurement_unknown():
    assert _measurement([]).status == "ok"  # positive control: the check ran and found nothing
    skipped = [{"check_id": "leakage", "columns": [], "reason": "no_exploration_rows"}]
    measurement = _measurement(skipped)
    assert measurement.status == "unknown"
    assert "no_exploration_rows" in measurement.reason
