from logos_contract.handoff import Fitness, SplitKind

from logos_dataset.data.fitness import fitness, limit_records
from logos_dataset.data.split import SplitDecision

OK = SplitDecision(kind=SplitKind.three_way, fractions={}, sizes={}, required_n=786, reason="ok")
FEW = SplitDecision(
    kind=SplitKind.none,
    fractions={},
    sizes={},
    required_n=786,
    reason="too few",
    code="too_few_rows",
)


#: What the researcher confirmed about the source, so that no statement adds a limit.
SETTLED = {"sampling": "census", "represents": "yes", "confirmed": True}


def qmap(by="researcher", **coverage):
    return [
        {
            "kind": kind,
            "coverage": coverage.get(kind, "exact"),
            "column": kind[0],
            "coverage_by": by,
        }
        for kind in ("exposure", "outcome", "covariate")
    ]


def _with_population(by="researcher", coverage="exact"):
    who = {"kind": "population", "coverage": coverage, "column": "p", "coverage_by": by}
    return [*qmap(), who]


def test_a_population_nobody_confirmed_a_confirmed_one_and_a_gap_give_three_answers():
    wrong = fitness(_with_population(by="agent"), SETTLED, [], OK)
    right = fitness(_with_population(by="researcher"), SETTLED, [], OK)
    missing = fitness(_with_population(by=None, coverage="gap"), SETTLED, [], OK)
    assert wrong[0] == Fitness.fit_with_limits and wrong[2] == ["population_unconfirmed"]
    assert right == (Fitness.fit, [], [])  # control: the same population, confirmed
    assert missing[0] == Fitness.fit_with_limits and missing[2] == ["population_gap"]
    assert len({tuple(x[2]) for x in (wrong, right, missing)}) == 3


def test_not_fit_on_exposure_gap_or_nothing_to_show_and_a_small_table_is_a_limit():
    verdict, _, rules = fitness(qmap(exposure="gap"), SETTLED, [], OK)
    assert verdict == Fitness.not_fit and rules == ["exposure_or_outcome_gap"]
    verdict, reasons, rules = fitness(qmap(), SETTLED, [], FEW)
    assert verdict == Fitness.fit_with_limits and rules == ["too_few_rows"]
    assert reasons == ["too few"]
    none = FEW.model_copy(update={"code": "too_few_to_show", "reason": "nothing"})
    verdict, reasons, rules = fitness(qmap(), SETTLED, [], none)
    assert verdict == Fitness.not_fit and rules == ["too_few_to_show"] and reasons == ["nothing"]


def _groups(**measured):
    return [{"columns": [c], "measurement": m} for c, m in measured.items()]


def test_self_report_limits_only_the_question_columns_whose_group_says_so():
    table = {**SETTLED, "measurement": "self_report"}
    rows = [
        (table, ["self_report"], "table"),  # control: no groups, the table-level word stands
        (
            {**table, "measurement_groups": _groups(e="self_report", o="administrative")},
            ["self_report"],
            "e",
        ),
        (
            {**table, "measurement_groups": _groups(e="administrative", o="administrative")},
            [],
            None,
        ),
    ]
    for attributes, expected, subject in rows:
        _, reasons, rules = fitness(qmap(), attributes, [], OK)
        assert rules == expected
        records = limit_records(rules, reasons, qmap(), attributes)
        assert [r.subject for r in records] == ([subject] if subject else [])
        assert all(r.kind == "measurement" and r.text in reasons for r in records)


def test_an_unconfirmed_statement_keeps_a_limit_and_never_gives_fit():
    stated = {"measurement": "instrument", "sampling": "probability", "represents": "yes"}
    verdict, reasons, rules = fitness(qmap(), stated, [], OK)
    assert verdict == Fitness.fit_with_limits
    assert rules == ["sampling_unconfirmed", "measurement_unconfirmed", "attributes_unconfirmed"]
    assert "not confirmed" in reasons[-1] and "a statement that would lift a limit" in reasons[-1]
    assert fitness(qmap(), {**stated, "confirmed": True}, [], OK) == (Fitness.fit, [], [])
