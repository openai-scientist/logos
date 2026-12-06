"""The approach-search ledger turns runner states into stable, inspectable records."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from logos_contract.jobs import (
    BundleDiagnostics,
    BundleError,
    BundleEstimate,
    BundleResult,
    JobResult,
)

from logos_execution import search
from logos_execution.settings import ExecutionSettings


class Store:
    def __init__(self, **values):
        self.values = values

    def get(self, name):
        return self.values.get(name)

    def put(self, name, value, *_args, **_kwargs):
        self.values[name] = value


class Context:
    def __init__(self):
        self.events = []

    def emit(self, *args, **kwargs):
        self.events.append((args, kwargs))


def _job(status="done", **kwargs):
    return JobResult(status=status, runner_version="runner", **kwargs)


def _estimate(value=1.0):
    return BundleEstimate(
        value=value,
        ci_low=value - 0.2,
        ci_high=value + 0.2,
        ci90_low=value - 0.15,
        ci90_high=value + 0.15,
        n_used=100,
        p_value=0.02,
    )


def test_the_search_ledger_reads_nodes_and_stops_only_once():
    ws = Store(search={"nodes": [{"node_id": "one", "hypothesis_id": "a"}], "commits": []})
    ctx = Context()

    assert search.nodes_of(ws, "a") == [{"node_id": "one", "hypothesis_id": "a"}]
    assert search.node_of(ws, "one")["node_id"] == "one"
    assert search.dropped(ws) is None
    search.drop(ctx, ws, "a long enough reason")
    search.drop(ctx, ws, "ignored")

    assert ws.get("search")["dropped"]["reason"] == "a long enough reason"
    assert len(ctx.events) == 1


def test_the_search_guard_turns_unexpected_failures_into_a_refusal_and_keeps_explicit_refusals():
    ws = Store(search={"nodes": [], "commits": []})
    ctx = Context()

    assert search.guarded(ctx, ws, lambda: {"ok": True}) == {"ok": True}
    with pytest.raises(search.Refused, match="search stopped"):
        search.guarded(ctx, ws, lambda: (_ for _ in ()).throw(ValueError("bad")))
    with pytest.raises(search.Refused, match="original"):
        search.guarded(ctx, ws, lambda: (_ for _ in ()).throw(search.Refused("original")))
    assert "ValueError" in ws.get("search")["dropped"]["reason"]


def test_the_search_identifies_left_out_entries_only_from_the_structured_refusal():
    assert search.left_out_ids(
        SimpleNamespace(code="ENTRIES_LEFT_OUT", detail={"missing_entry_ids": ["a", 4, "b"]})
    ) == ["a", "b"]
    assert (
        search.left_out_ids(SimpleNamespace(code="OTHER", detail={"missing_entry_ids": ["a"]}))
        == []
    )


@pytest.mark.parametrize(
    ("node", "eligible"),
    [
        ({"status": search.ERROR}, False),
        ({"status": search.SCORED, "diagnostics": {"converged": False}}, False),
        (
            {
                "status": search.SCORED,
                "diagnostics": {
                    "converged": True,
                    "fold_failures": 0,
                    "outcome_cv_loss": 1.0,
                    "overlap_outside_share": 0.05,
                    "smd_max": 0.2,
                },
            },
            True,
        ),
        (
            {
                "status": search.SCORED,
                "diagnostics": {
                    "converged": True,
                    "fold_failures": 0,
                    "outcome_cv_loss": 1.0,
                    "overlap_outside_share": None,
                    "not_applicable": {"overlap_outside_share": "no_exposure"},
                    "smd_max": 0.2,
                },
            },
            True,
        ),
        (
            {
                "status": search.SCORED,
                "diagnostics": {
                    "converged": True,
                    "fold_failures": 0,
                    "outcome_cv_loss": 1.0,
                    "overlap_outside_share": None,
                    "smd_max": 0.2,
                },
            },
            False,
        ),
        (  # a three-level text exposure has no overlap or balance: the measure does not apply
            {
                "status": search.SCORED,
                "diagnostics": {
                    "converged": True,
                    "fold_failures": 0,
                    "outcome_cv_loss": 1.0,
                    "overlap_outside_share": None,
                    "smd_max": None,
                    "status": {"overlap_outside_share": "not_computed", "smd_max": "not_computed"},
                    "status_reason": {
                        "overlap_outside_share": "exposure_levels",
                        "smd_max": "exposure_levels",
                    },
                },
            },
            True,
        ),
        (  # control: a measure that could apply and was not computed still never passes
            {
                "status": search.SCORED,
                "diagnostics": {
                    "converged": True,
                    "fold_failures": 0,
                    "outcome_cv_loss": 1.0,
                    "overlap_outside_share": None,
                    "smd_max": 0.2,
                    "status": {"overlap_outside_share": "not_computed", "smd_max": "computed"},
                    "status_reason": {"overlap_outside_share": "no_fold_scored"},
                },
            },
            False,
        ),
    ],
)
def test_the_search_eligibility_requires_a_computed_fit_inside_each_applicable_bound(
    node, eligible
):
    assert search.eligible(node, ExecutionSettings()) is eligible


def test_the_search_picks_the_earliest_node_within_the_loss_tolerance():
    pool = [{"index": 4, "loss": 1.01}, {"index": 2, "loss": 1.0}, {"index": 1, "loss": 1.005}]
    chosen = search.first_within_tolerance(pool, lambda node: node["loss"], ExecutionSettings())

    assert chosen["index"] == 1
    assert search.sha256_of("same") == search.sha256_of("same")
    assert search.sha256_of("same") != search.sha256_of("different")
    assert search._first(["value", "other"]) == "value"
    assert search._first([]) is None
    assert search._first(4) == "4"


def test_the_search_classifies_busy_small_successful_and_failed_jobs():
    settings = ExecutionSettings(search_min_rows=50)
    busy = search.classify(
        _job(status="not_computed", not_computed="sandbox_unavailable"), settings
    )
    small = search.classify(
        _job(
            bundle=BundleResult(
                n_rows=49, diagnostics=BundleDiagnostics(converged=True, fold_failures=0, folds=5)
            )
        ),
        settings,
    )
    good = search.classify(
        _job(
            bundle=BundleResult(
                n_rows=60,
                derived_empty={"derived": 2},
                diagnostics=BundleDiagnostics(
                    converged=True,
                    fold_failures=0,
                    folds=5,
                    outcome_cv_loss=1.2,
                ),
            )
        ),
        settings,
    )
    error = search.classify(
        _job(
            bundle=BundleResult(
                n_rows=60,
                error=BundleError(type="ValueError", phase="analyze", line=3),
            )
        ),
        settings,
    )

    assert busy == {"status": search.BUSY}
    assert small == {"status": search.TOO_FEW, "n_rows": 49}
    assert good["status"] == search.SCORED and good["derived_empty"] == {"derived": 2}
    assert error["status"] == search.ERROR and error["error"]["type"] == "ValueError"


def test_the_search_classifies_exploration_estimates_and_closes_missing_results():
    estimate = search.classify_estimate(
        _job(bundle=BundleResult(n_rows=70, estimate=_estimate(), support="stated_by_code"))
    )
    failed = search.classify_estimate(
        _job(status="not_computed", not_computed="missing_variable", missing_columns=["x"])
    )
    assert estimate["status"] == search.SCORED and estimate["estimate"]["value"] == 1.0
    assert failed == {
        "status": search.NOT_COMPUTED,
        "reason": "missing_variable",
        "missing": ["x"],
    }
    assert search.cause_facts({"rule": "small_cell", "column": "group", "min_cell": 5}) == (
        " [rule small_cell, column `group`, fewer than 5 rows]"
    )
    assert search.cause_facts(None) == ""


def test_the_search_summarises_second_paths_and_gaps():
    assert search.second_computation_of({"confirm": {"status": "held"}})[0] == search.COMPUTED_ONCE
    assert (
        search.second_computation_of({"confirm": {"status": "held"}, "second": {}})[0]
        == search.AWAITING
    )
    assert (
        search.second_computation_of(
            {"confirm": {"status": "held"}, "second": {"second_path": {"status": "equal"}}}
        )[0]
        == search.AGREED
    )
    assert (
        search.second_computation_of(
            {
                "confirm": {"status": "held"},
                "second": {"second_path": {"status": "different", "reason": "changed"}},
            }
        )[0]
        == search.COMPUTED_ONCE
    )
    assert search._s5_words(search.COMPUTATIONS_DIFFER, {"reason": "changed"}).startswith(
        "computations differ"
    )
    assert search._s5_words(search.AGREED, None).startswith("agreed")
    assert search._s5_words(search.AWAITING, None).startswith("second computation committed")
    assert search._fmt(None) == "none" and search._fmt(1.23456) == "1.235"
    assert search.is_search_entry("commit:one") and search.is_search_entry("confirm:one")
    assert not search.is_search_entry("H1-main")


def test_the_search_reads_chosen_code_and_builds_public_gaps():
    plan = SimpleNamespace(
        hypotheses=[
            {
                "id": "hypothesis",
                "program": {"outcome": ["y"]},
                "chosen_analyses": [
                    {
                        "approach": "code",
                        "analysis_id": "analysis",
                        "node_id": "node",
                        "line": "a line",
                        "method": {"code": "code", "columns": ["extra"], "imports": ["numpy"]},
                    },
                    {"approach": "registry", "analysis_id": "ignored", "node_id": "ignored"},
                ],
            }
        ]
    )
    chosen = search.chosen_code(plan)
    ws = Store(
        search={
            "nodes": [
                {"node_id": "busy", "status": search.BUSY},
                {"node_id": "failed", "status": search.SCORED},
            ],
            "commits": [
                {"node_id": "failed", "confirm": {"status": "failed", "failure": "timeout"}}
            ],
            "dropped": {"reason": "stopped"},
        }
    )
    assert chosen[0]["node_id"] == "analysis" and chosen[0]["extra_columns"] == ["extra"]
    gaps = search.gaps(ws)
    assert "search did not complete" in gaps[0]
    assert "sandbox busy" in gaps[1]
    completed = Store(
        search={
            "nodes": [],
            "commits": [
                {"node_id": "failed", "confirm": {"status": "failed", "failure": "timeout"}}
            ],
        }
    )
    assert "timeout" in search.gaps(completed)[0]
    assert search.available(Store(blind_end=True))
    assert search.available(Store(search={"dropped": {"reason": "stop"}}))
    assert search.available(Store()) == "the run holds no snapshot"
