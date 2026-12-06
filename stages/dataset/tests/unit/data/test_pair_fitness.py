"""The fitness of a pair: each dimension and each level of the ceiling, on hand-built facts."""

from __future__ import annotations

from dataclasses import replace

import pytest
from logos_contract.handoff_dataset import Finding

from logos_dataset.data.pair_fitness import (
    PairFacts,
    pair_fitness,
)
from logos_dataset.settings import DatasetSettings

LIMITS = DatasetSettings()


def _scale(n_valid: int = 1000, distinct: int = 50) -> dict:
    return {
        "type": "numeric",
        "measure": "scale",
        "summary": {"n_valid": n_valid, "n_distinct": distinct},
    }


def _levels(measure: str, **counts: int) -> dict:
    return {
        "type": "string",
        "measure": measure,
        "values": [{"value": k, "count": v or None} for k, v in counts.items()],
        "summary": {"n_valid": sum(counts.values()), "n_distinct": len(counts)},
    }


def _map(*extra: tuple[str, str, str]) -> list[dict]:
    rows = [("exposure", "x", "exact"), ("outcome", "y", "exact"), ("covariate", "z", "exact")]
    return [
        {"kind": k, "column": c, "coverage": v, "coverage_by": "researcher"}
        for k, c, v in [*rows, *extra]
    ]


def _counted(variables: dict) -> dict:
    """The rows per level a table operation answers for the columns that list levels."""
    return {
        name: [entry["count"] for entry in variable["values"]]
        for name, variable in variables.items()
        if variable.get("values")
    }


def _facts(**changes) -> PairFacts:
    """A pair with nothing wrong: the base every test changes in one place."""
    changes.setdefault("variables", {"x": _scale(), "y": _scale(), "z": _scale()})
    changes.setdefault("level_counts", _counted(changes["variables"]))
    base = PairFacts(
        question_map=_map(),
        variables=changes["variables"],
        complete={("x", "y"): 1000},
        level_counts=changes["level_counts"],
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
        read_clear=[{"columns": ["g"], "counts": {"n_units": 40, "n_rows": 200}}],
        groupings=["g"],
    )
    return replace(base, **changes)


@pytest.mark.parametrize(
    ("check_id", "dimension", "columns", "reason"),
    [
        ("positivity", "positivity", ["x", "z"], "too_few_rows"),
        ("positivity", "positivity", [], "too_few_rows"),
        ("cluster_icc", "cluster", ["x"], "too_few_rows"),
        ("cluster_icc", "cluster", [], "too_few_rows"),
        ("floor_ceiling", "measurement", ["y"], "check_failed"),
        ("floor_ceiling", "measurement", [], "check_failed"),
        ("shapes", "measurement", [], "check_failed"),
        ("leakage", "measurement", ["y", "x"], "many_levels"),
        ("value_completeness", "missing", ["x"], "check_failed"),
        ("missing_model", "missing", ["x", "z"], "too_few_rows"),
        ("little_mcar", "missing", ["x", "y"], "not_estimable"),
        ("little_mcar", "missing", [], "check_failed"),
    ],
    ids=lambda v: v if isinstance(v, str) else "-".join(v) or "whole",
)
def test_a_skipped_check_leaves_every_dimension_that_reads_it_unknown(
    check_id, dimension, columns, reason
):
    ran = _one(_facts())
    assert getattr(ran, dimension).status == "ok" and ran.claim_ceiling == "association"
    skipped = [{"check_id": check_id, "columns": columns, "reason": reason}]
    pair = _one(_facts(skipped_checks=skipped))
    assert getattr(pair, dimension).status == "unknown"
    assert reason in getattr(pair, dimension).reason and check_id in getattr(pair, dimension).reason
    assert pair.claim_ceiling == "association"


@pytest.mark.parametrize(
    ("changes", "status", "reason"),
    [
        ({}, "ok", ""),  # positive control: a group was read and nothing resembled
        ({"groupings": []}, "unknown", "no grouping of rows is stated"),
        ({"read_clear": []}, "unknown", "g was not read as a group of rows (not_read)"),
        (
            {
                "read_clear": [],
                "skipped_checks": [
                    {"check_id": "cluster_icc", "columns": ["g"], "reason": "too_few_rows_per_unit"}
                ],
            },
            "unknown",
            "g was not read as a group of rows (too_few_rows_per_unit)",
        ),
        (
            {  # the analysis unit covers the stated group that was not read
                "read_clear": [],
                "groupings": ["u"],
                "repeated": [{"column": "u", "n_units": 50, "n_rows": 1000}],
                "analysis_unit": "u",
            },
            "ok",
            "",
        ),
    ],
    ids=["read clear", "none stated", "none read", "not checkable", "covered"],
)
def test_the_cluster_dimension_is_ok_only_when_a_stated_group_was_read(changes, status, reason):
    pair = _one(_facts(**changes))
    assert pair.cluster.status == status and reason in pair.cluster.reason


@pytest.mark.parametrize("dimension", ["positivity", "cluster", "measurement", "missing"])
def test_a_screening_that_has_not_run_leaves_every_dimension_it_feeds_unknown(dimension):
    pair = _one(_facts(skipped_checks=None))
    assert getattr(pair, dimension).status == "unknown"
    assert "has not run" in getattr(pair, dimension).reason
    assert pair.claim_ceiling == "association"


def _one(facts: PairFacts, limits: DatasetSettings = LIMITS):
    found = pair_fitness(facts, limits)
    assert len(found) == 1
    return found[0]


def test_a_pair_with_nothing_wrong_is_an_association_and_its_time_order_stays_unknown():
    pair = _one(_facts())
    assert pair.claim_ceiling == "association"
    assert pair.timing.status == "unknown"
    for dimension in ("measurement", "sample_strength", "missing", "positivity"):
        assert getattr(pair, dimension).status == "ok", dimension
    assert pair.cluster.status == "ok" and pair.generalisation.status == "ok"


def test_rows_per_parameter_in_the_confirming_part_decide_the_strength_of_a_number():
    # 1000 complete rows, 2 parameters: 500 per parameter on the whole table
    assert _one(_facts()).sample_strength.status == "ok"
    thin = _facts(complete={("x", "y"): 30}, n_rows=30, variables=_vars(y=_scale(30)))
    assert _one(thin).sample_strength.status == "ok"  # 15 per parameter
    half = replace(thin, confirmation_share=0.5)  # 7.5 per parameter
    pair = _one(half)
    assert pair.sample_strength.status == "limited" and pair.claim_ceiling == "association"


def _vars(**changes) -> dict:
    return {"x": _scale(), "y": _scale(), "z": _scale(), **changes}


@pytest.mark.parametrize(
    "changes",
    [
        {"variables": _vars(y=_levels("nominal", no=992, yes=8))},  # 4 events per parameter
        {"variables": _vars(y=_scale(8)), "complete": {("x", "y"): 8}, "n_rows": 8},
        {"variables": _vars(y=_scale(distinct=1))},
        {"variables": _vars(x=_scale(distinct=1))},
        {"variables": _vars(x=_levels("nominal", only=995, other=0))},
    ],
    ids=["rare_events", "few_rows", "constant_outcome", "constant_exposure", "one_level_with_rows"],
)
def test_a_pair_that_cannot_show_an_association_stays_descriptive(changes):
    assert _one(_facts(**changes)).claim_ceiling == "descriptive"


def test_a_count_code_could_not_make_is_carried_as_unknown_and_lowers_no_ceiling():
    uncounted = _one(replace(_facts(), complete={}))
    assert uncounted.sample_strength.status == "unknown"
    assert uncounted.claim_ceiling == "association"
    counted = _one(_facts(variables=_vars(y=_scale(8)), complete={("x", "y"): 8}, n_rows=8))
    assert counted.sample_strength.status == "limited" and counted.claim_ceiling == "descriptive"


def test_an_unconfirmed_statement_about_the_sample_gives_no_ok():
    stated = {"design": "cross_section", "sampling": "census", "represents": "yes"}
    pair = _one(_facts(attributes=stated))
    assert pair.generalisation.status == "unknown" and "confirmed" in pair.generalisation.reason
    assert _one(_facts()).generalisation.status == "ok"  # positive control: the researcher did


def test_a_small_count_is_not_written_in_a_reason():
    variables = _vars(y=_levels("nominal", no=997, yes=3))
    strength = _one(_facts(variables=variables)).sample_strength.reason
    assert "under 2.5 events" in strength and "1.5" not in strength
    assert "fewer than 5 of 1000" in _one(_facts(complete={("x", "y"): 997})).missing.reason


def _finding(check_id: str, columns: list[str], statistic: str, value: float = 0.3) -> Finding:
    return Finding(
        id=f"{check_id}:{columns}:{statistic}",
        check_id=check_id,
        category="plausibility",
        columns=columns,
        statistic={"name": statistic, "value": value},
    )


@pytest.mark.parametrize(
    ("findings", "reasons"),
    [
        # both ends of a scale on one column are two findings and one reason
        (
            [
                _finding("floor_ceiling", ["y"], "floor_share"),
                _finding("floor_ceiling", ["y"], "ceiling_share"),
            ],
            ["check floor_ceiling reports a problem with y"],
        ),
        # control: another check or another column is its own reason
        (
            [
                _finding("floor_ceiling", ["y"], "floor_share"),
                _finding("floor_ceiling", ["x"], "floor_share"),
                _finding("leakage", ["y", "x"], "share"),
            ],
            [
                "check floor_ceiling reports a problem with y",
                "check floor_ceiling reports a problem with x",
                "check leakage reports a problem with y, x",
            ],
        ),
        # a pile under floor_ceiling_share and the zeros an outcome is reported with are no defect
        ([_finding("floor_ceiling", ["y"], "floor_share", 0.05)], []),
        ([_finding("floor_ceiling", ["y"], "zero_share")], []),
        (
            [_finding("floor_ceiling", ["y"], "ceiling_share", 0.15)],
            ["check floor_ceiling reports a problem with y"],
        ),
    ],
    ids=["both_ends", "distinct", "small_pile", "zeros", "at_the_share"],
)
def test_a_measurement_problem_is_one_reason_per_check_and_columns(findings, reasons):
    measurement = _one(_facts(findings=findings)).measurement
    assert (measurement.status == "limited") is bool(reasons)
    if reasons:
        assert measurement.reason.split("; ") == reasons
