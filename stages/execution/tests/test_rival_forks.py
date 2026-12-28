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
