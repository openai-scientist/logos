"""The check that tells a rival explanation apart is run by code, with the plan's one change."""

from __future__ import annotations

from types import SimpleNamespace as N

from logos_execution import forks
from logos_execution.decide import Decision
from logos_execution.forks import contradicts, plan_of, variants

GROUPS = {"a": [{"column": "arm", "op": "==", "value": "a"}],
          "b": [{"column": "arm", "op": "==", "value": "b"}], "a_label": "A"}  # fmt: skip


def _protocol(**checks):
    forks = [N(id=k, name=k, change=k, kept=True, check=c) for k, c in checks.items()]
    return N(forks=forks, data=N(limitations=[], outcome="y", outcome_kind="continuous"),
             features=[], question_type="compare_groups", adjust_for=["age"])  # fmt: skip


def test_a_rival_check_is_the_plan_with_its_one_change():
    only = {"column": "town", "op": "==", "value": "big"}
    p = _protocol(r1={"adjust_for": "income"}, r2={"restrict": only}, r3=None)
    adjusted, restricted, control = variants(p)
    plan = {"groups": GROUPS, "adjust_for": ["age"]}
    assert (adjusted.kind, adjusted.reads) == ("run", ["income"])
    assert plan_of(p, adjusted, plan)["adjust_for"] == ["age", "income"]
    assert restricted.reads == ["town"]
    held = plan_of(p, restricted, plan)["groups"]
    assert held["a"] == [*GROUPS["a"], only] and held["b"] == [*GROUPS["b"], only]
    assert held["a_label"] == "A" and plan["groups"] is GROUPS
    assert control.kind == "agent"


def test_the_comparison_before_adjustment_is_run_beside_the_adjusted_one():
    p = _protocol(unadjusted=None)
    (crude,) = variants(p)
    assert crude.kind == "run"
    # a method written for the columns held equal has nothing to hold here
    plan = plan_of(p, crude, {"groups": GROUPS, "adjust_for": ["age"], "own_estimator": {}})
    assert plan["adjust_for"] == [] and "own_estimator" not in plan


def test_another_way_the_design_wrote_is_run_in_the_place_of_the_main_one():
    p = _protocol(**{"own:matched": None})
    main, other = (N(id=i, kind="estimator", code=i, columns=[], beside=b)
                   for i, b in (("main", False), ("matched", True)))  # fmt: skip
    p.decisions = N(own_methods=[main, other])
    (matched,) = variants(p)
    assert matched.kind == "run"
    plan = plan_of(p, matched, {"own_estimator": {"id": "main"}})
    assert plan["own_estimator"]["id"] == "matched"


def test_the_rows_that_miss_nothing_are_run_beside_the_filled_ones():
    p = _protocol(missing_handling_alternatives=None)
    p.missing = N(primary="fill_covariates", rows=[N(share=0.4)])
    (whole,) = variants(p)
    assert whole.kind == "run"
    assert plan_of(p, whole, {"adjust_for": ["age"], "fill_covariates": True}) == {
        "adjust_for": ["age"], "fork": "missing_handling_alternatives"}  # fmt: skip


def test_a_plan_whose_blanks_nobody_counted_is_run_on_its_full_rows_too():
    from logos_design.science import missing_plan
    from logos_design.standard import load

    p = _protocol(missing_handling_alternatives=None)
    p.missing = missing_plan(p, None, {"age": "adjust"}, None, load())
    (whole,) = variants(p)
    assert whole.kind == "run"
    assert "impute" not in plan_of(p, whole, {"adjust_for": ["age"], "impute": 20})


def test_fewer_rows_that_settle_nothing_differ_and_only_their_interval_contradicts(monkeypatch):
    """Rows left out widen the interval: only one that excludes the main result speaks against."""

    def read(low, high, check):
        got = Decision(key="k", conclusion="inconclusive", text="Open", interval=(low, high),
                       estimate=(low + high) / 2, alpha=0.05)  # fmt: skip
        monkeypatch.setattr(forks, "decide", lambda *a, **k: [got])
        monkeypatch.setattr(forks, "Claimed", lambda **k: None)
        p = _protocol(r1=check)
        p.analysis = N(rule=N(sesoi=1, higher_is_better=True, groups=False))
        p.question = N(hypothesis=None, question_type="compare_groups")

        def result(at):
            return N(items=[N(key="k", label="k", evidence=N(estimate=at, tested=True))],
                     not_computed=[])  # fmt: skip

        (one,) = forks.read_forks(
            p, design="d", member="H1", part="sealed", main=result(2.0), alpha=0.05,
            main_conclusions={"k": "better_meaningful"}, runs={"r1": result(got.estimate)},
        )  # fmt: skip
        assert one.holds is False and one.why is None
        return contradicts(one.fork, one.holds, "inconclusive", (low, high), one.main, 2.0)

    only = {"restrict": {"column": "town", "op": "==", "value": "big"}}
    assert not read(-1, 4, only) and read(-3, 1, only)
    assert not read(-1, 4, {"adjust_for": "income"})


def test_a_limit_and_the_unclear_columns_are_run_by_code_in_a_comparison():
    p = _protocol(**{"limit:one": None, "limit:all": None, "with_unclear_variables": None})
    p.adjust_for = ["age", "site"]
    p.data.limitations = [N(id="one", columns=["site"]), N(id="all", columns=["age", "site"])]
    p.decisions = N(variables=[], compared=[])
    p.roles = {"age": "confounder", "dose": "unclear"}  # as locked, never worked out again
    one, every, unclear = variants(p)
    plan = {"adjust_for": ["age", "site"], "features": []}
    assert one.kind == "run" and plan_of(p, one, plan)["adjust_for"] == ["age"]
    assert every.kind == "same"  # with nothing left to hold equal it is the comparison before it
    assert plan_of(p, unclear, plan)["adjust_for"] == ["age", "site", "dose"]


def test_the_models_are_run_with_the_columns_whose_timing_is_open_and_without_them():
    p = _protocol(with_open_timing={"features": ["balance"]},
                  without_open_timing={"without": ["age"]})  # fmt: skip
    p.question_type, p.features = "predict", ["age", "job"]
    more, less = variants(p)
    plan = {"features": ["age", "job"], "adjust_for": []}
    assert (more.kind, more.reads) == ("run", ["balance"])
    assert plan_of(p, more, plan)["features"] == ["age", "job", "balance"]
    assert less.kind == "run" and plan_of(p, less, plan)["features"] == ["job"]
