"""The blind investigation before the unseal: blind checks on the confirmation rows, findings that
code classifies, an amendment the researcher approves, a report closed with a hash before any
result is opened, and a budget that ends the investigation without holding the run back."""

from __future__ import annotations

import copy
import hashlib
import json

import numpy as np
import pytest
from logos_contract import AnalysisPlan
from logos_contract.actions import FLOORS, ActionGroup, Level
from logos_runner.firewall import check as runner_check
from logos_runner.table import table as runner_table
from logos_tables import firewall as table_firewall
from logos_tables.blind_review import OUTCOME_JOINT
from logos_tables.firewall import JOINT_READ, blind_call
from logos_tables.harmonise import numbers_of
from logos_tables.relations import Rows

from logos_execution import engine, investigation
from logos_execution.data.tables import part_rows
from logos_execution.tools.investigation import AMEND, INVESTIGATE, RECORD_FINDING
from logos_execution.workspace import plan_of
from tests.support import world

#: Keys that carry a result of the confirmatory analysis.
ESTIMATE_KEYS = {"value", "ci_low", "ci_high", "p_value", "estimate", "coefficient"}
TREE = [
    {
        "signal": "sparse_level",
        "status": "registered",
        "rule": "merge",
        "threshold": 10,
        "branch": "merge_sparse_levels",
    },
    {
        "signal": "missing_data",
        "status": "deferred",
        "rule": "impute",
        "threshold": 0.2,
        "branch": "multiple_imputation",
        "reason": "the plan keeps complete cases",
    },
]
CHECKS = {
    "marginals": {},
    "balance": {},
    "positivity": {},
    "sparsity": {},
    "missing_by": {},
    "collinearity": {"columns": ["age", "site"]},
}


@pytest.fixture(scope="module")
def w(tmp_path_factory):
    return world.build(tmp_path_factory.mktemp("investigation"), if_then=TREE)


@pytest.fixture
def sealed(w):
    return world.prepared(w)


def investigate(ctx, ws, check="marginals", hid="H1", **more):
    return world.call(ctx, ws, "investigate", hypothesis_id=hid, check=check, **more)


def finding(ctx, ws, refers_to, observation="The arms overlap poorly.", check_id="C1"):
    return world.call(
        ctx,
        ws,
        "record_finding",
        hypothesis_id="H1",
        check_id=check_id,
        refers_to=refers_to,
        observation=observation,
    )


def group_gaps(frame) -> set[float]:
    """The gap of each sealed outcome between the exposure groups on the confirmation rows, at
    four decimals: a joint statistic of an outcome with the exposure."""
    gaps = set()
    for outcome in ("y", "z", "w"):
        means = frame.groupby("group")[outcome].mean()
        gaps.add(round(abs(float(means["b"] - means["a"])), 4))
    return gaps


def numbers(node):
    if isinstance(node, dict):
        return [n for v in node.values() for n in numbers(v)]
    if isinstance(node, list):
        return [n for v in node for n in numbers(v)]
    if isinstance(node, int | float) and not isinstance(node, bool):
        return [float(node)]
    return []


def test_every_blind_check_answers_on_the_confirmation_rows_with_no_estimate(w, sealed):
    ctx, ws = sealed
    confirmation = w.frame[part_rows(w.labels, "confirmation")]
    gaps = group_gaps(confirmation)
    for check, more in CHECKS.items():
        entry = investigate(ctx, ws, check, **more)
        assert "error" not in entry["answer"], (check, entry["answer"])
        assert not set(world.keys(entry)) & ESTIMATE_KEYS, check
        assert not {round(n, 4) for n in numbers(entry["answer"])} & gaps, check
    # the outcome is read alone, pooled over both arms
    marginals = investigation.report(ws)["checks"][0]["answer"]["marginals"]
    assert marginals["y"]["n"] == int(confirmation["y"].notna().sum())
    # the check lists what a finding may name
    assert {"positivity", "measurement:y", "rung:sparse_level"} <= {
        *entry["conditions"],
        *entry["rungs"],
    }


def test_the_matcher_finds_the_gap_where_an_answer_reads_the_outcome_by_group(w):
    """Positive control of the matcher above: a table of the outcome by group holds the gap."""
    confirmation = w.frame[part_rows(w.labels, "confirmation")]
    means = confirmation.groupby("group")["y"].mean()
    by_group = {"a": float(means["a"]), "gap": float(means["b"] - means["a"])}
    assert {round(n, 4) for n in numbers(by_group)} & group_gaps(confirmation)


def test_a_check_that_would_read_an_outcome_jointly_is_refused_by_the_seal(sealed):
    ctx, ws = sealed
    entry = investigate(ctx, ws, "reliability", items=["age", "z"])
    assert entry["answer"] == {"error": OUTCOME_JOINT}
    entry = investigate(ctx, ws, "balance", columns=["age", "y"])
    assert entry["answer"] == {"error": OUTCOME_JOINT}


def test_a_finding_on_a_registered_rung_is_within_the_plan(sealed):
    ctx, ws = sealed
    investigate(ctx, ws, "sparsity")
    found = finding(ctx, ws, "rung:sparse_level", "A level of site is thin.")
    assert found["class"] == investigation.WITHIN_PLAN
    assert found["rule_ran"]  # what the locked rule did on the dry runs
    assert investigation.gaps(ws) == []


def test_any_other_finding_is_a_limitation_and_becomes_a_gap(sealed):
    ctx, ws = sealed
    investigate(ctx, ws, "positivity")
    first = finding(ctx, ws, "positivity")
    deferred = finding(ctx, ws, "rung:missing_data", "The outcome misses more in one arm.")
    assert first["class"] == deferred["class"] == investigation.LIMITATION
    assert "deferred" in deferred["detail"]
    gaps = investigation.gaps(ws)
    assert len(gaps) == 2 and "The arms overlap poorly." in gaps[0]
    assert set(engine._gaps(ws)) >= set(gaps)


def test_an_approved_amendment_is_a_change_record_made_before_the_unseal(sealed):
    ctx, ws = sealed
    investigate(ctx, ws, "positivity")
    finding(ctx, ws, "positivity")
    amended = world.call(
        ctx,
        ws,
        "propose_amendment",
        finding_id="F1",
        change="trim_to_overlap",
        column="age",
        reason="Trim the rows outside the overlap.",
    )
    assert amended["class"] == investigation.AMENDMENT
    record = amended["change_record"]
    assert record["label"] == investigation.BEFORE_UNSEAL and record["refers_to"] == "positivity"
    assert record in ws.get("deviations")
    assert investigation.gaps(ws) == []  # an amendment is no longer an open limitation
    # the researcher approves it at every preset; the checks and findings need no approval
    assert AMEND.group is ActionGroup.pinned and FLOORS[ActionGroup.pinned] is Level.must_ask
    assert INVESTIGATE.group is RECORD_FINDING.group is ActionGroup.read_compute


@pytest.mark.parametrize(
    ("refers_to", "observation", "reason"),
    [
        ("dag", "The arms overlap poorly.", "neither a condition"),
        ("positivity", "Only 3 rows of arm b are old.", "number"),
        ("positivity", "  ", "say what the check shows"),
    ],
)
def test_a_finding_that_breaks_a_rule_is_refused(sealed, refers_to, observation, reason):
    ctx, ws = sealed
    investigate(ctx, ws, "positivity")
    refused = finding(ctx, ws, refers_to, observation)
    assert reason in refused["error"]
    assert finding(ctx, ws, "positivity", check_id="C9")["error"].startswith("C9 is not a check")
    assert investigation.report(ws)["findings"] == []


def test_a_finding_within_the_plan_is_not_amended(sealed):
    ctx, ws = sealed
    investigate(ctx, ws, "sparsity")
    finding(ctx, ws, "rung:sparse_level", "A level of site is thin.")
    refused = world.call(
        ctx,
        ws,
        "propose_amendment",
        finding_id="F1",
        change="drop_covariate",
        column="age",
        reason="Merge it.",
    )
    assert "only a limitation is amended" in refused["error"]


def test_the_unseal_closes_the_report_with_a_hash_before_any_result(sealed, monkeypatch):
    ctx, ws = sealed
    investigate(ctx, ws, "balance")
    finding(ctx, ws, "positivity", check_id="C1")
    closed_when_asked = []
    opening = ctx.unseal_blocking

    def unseal(request):
        closed_when_asked.append(investigation.closed(ws))
        return opening(request)

    monkeypatch.setattr(ctx, "unseal_blocking", unseal)
    assert world.call(ctx, ws, "request_unseal")["ok"]
    assert closed_when_asked == [True]  # the report was closed before the results opened
    shut = investigation.report(ws)
    body = {"checks": shut["checks"], "findings": shut["findings"]}
    digest = hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode())
    assert shut["closed"]["sha256"] == digest.hexdigest()
    assert shut["closed"]["ended_by"] == "unseal"
    assert not set(world.keys(shut)) & ESTIMATE_KEYS
    # after the unseal the investigation takes no more work
    assert "before the unseal" in investigate(ctx, ws)["error"]


def test_a_spent_budget_refuses_new_checks_and_keeps_the_findings_open_until_the_unseal(w):
    ctx, ws = world.prepared(w, settings={"investigation_max_checks": 1})
    assert "answer" in investigate(ctx, ws)
    refused = investigate(ctx, ws, "balance")
    assert "are spent" in refused["error"] and "request_unseal" in refused["error"]
    assert not investigation.closed(ws)
    # a finding for the check that ran is still recorded, and so is its amendment
    assert finding(ctx, ws, "positivity")["ok"]
    amended = world.call(
        ctx,
        ws,
        "propose_amendment",
        finding_id="F1",
        change="drop_covariate",
        column="age",
        reason="Age does not belong in the adjustment.",
    )
    assert amended["class"] == investigation.AMENDMENT
    opened = world.call(ctx, ws, "request_unseal")
    assert opened["ok"] and opened["verdicts"]
    shut = investigation.report(ws)
    assert shut["closed"]["ended_by"] == "unseal" and len(shut["findings"]) == 1


def test_a_run_that_ended_before_the_unseal_investigates_nothing_and_keeps_its_minimal_results(w):
    ctx, ws = world.prepared(world.tampered(w))
    assert ws.get("blind_end")
    assert "ended before the unseal" in investigate(ctx, ws)["error"]
    assert ws.get("table_one")  # the groups described for the writing stage


# -- the seal covers every column an outcome is computed from ----------------------------------


def derived(w):
    """The plan of the world with each outcome computed from other columns, in every program: the
    log of ``y`` for H1, the mean of a scale of the items ``z`` and ``age`` for H2."""
    changes = {
        "y": {
            "outcome": ["log_y"],
            "transforms": [{"kind": "log", "variables": ["y"], "into": "log_y"}],
        },
        "z": {
            "outcome": ["score"],
            "transforms": [{"kind": "scale_mean", "variables": ["z", "age"], "into": "score"}],
        },
    }

    def walk(node):
        if isinstance(node, dict):
            if "experiment_id" in node and node.get("outcome") in (["y"], ["z"]):
                node |= changes[node["outcome"][0]]
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    body = copy.deepcopy(w.plan)
    walk(body)
    return AnalysisPlan.model_validate(body)


def smd(frame, column):
    arms = frame.groupby("group")[column]
    means, spreads = arms.mean(), arms.var(ddof=1)
    return abs(float(means["b"] - means["a"])) / float(np.sqrt((spreads["a"] + spreads["b"]) / 2))


def test_the_seal_covers_every_column_an_outcome_is_computed_from(w):
    plan = derived(w)
    sealed_columns = investigation.sealed_outcomes(plan)
    assert {"log_y", "y", "score", "z", "age", "w"} <= set(sealed_columns)
    rows = w.frame[part_rows(w.labels, "confirmation")]
    args = {"exposure": "group", "covariates": ["site", "y"], "min_cell": 5}
    closed = blind_call(rows, "balance", {**args, "outcomes": sealed_columns}, sealed_columns)
    assert closed == {"error": OUTCOME_JOINT}
    # positive control: sealing only the derived name lets the balance of its source out
    named = blind_call(rows, "balance", {**args, "outcomes": ["log_y"]}, ["log_y"])
    assert named["balance"]["covariates"]["y"]["smd"] == pytest.approx(smd(rows, "y"), abs=0.02)


def test_the_guard_shuffles_the_source_of_a_derived_outcome(w, monkeypatch):
    plan = derived(w)
    sealed_columns = investigation.sealed_outcomes(plan)
    rows = w.frame[part_rows(w.labels, "confirmation")]
    means = rows.groupby("group")["y"].mean()
    gap = abs(float(means["b"] - means["a"]))

    def group_gap(frame, _args):
        found = frame.groupby("group")["y"].mean()
        return {"marginals": {"y": {"mean": abs(float(found["b"] - found["a"]))}}}

    monkeypatch.setitem(table_firewall.OPS, "marginals", group_gap)
    args = {"columns": ["age"], "min_cell": 5}
    withheld = blind_call(rows, "marginals", {**args, "outcomes": sealed_columns}, sealed_columns)
    assert withheld == {"error": JOINT_READ}
    # positive control: a guard that shuffles only the derived name lets the gap out
    leaked = blind_call(rows, "marginals", {**args, "outcomes": ["log_y"]}, ["log_y"])
    assert leaked["marginals"]["y"]["mean"] == pytest.approx(gap)


def test_a_finding_names_a_check_of_its_own_hypothesis(sealed):
    ctx, ws = sealed
    investigate(ctx, ws, "positivity", hid="H1")
    refused = world.call(
        ctx,
        ws,
        "record_finding",
        hypothesis_id="H2",
        check_id="C1",
        refers_to="positivity",
        observation="The arms overlap poorly.",
    )
    assert "C1 is a check of H1" in refused["error"]
    assert investigation.report(ws)["findings"] == []


# -- a table held on the researcher's machine is read through the runner -----------------------


def runner_ctx(w, ctx, monkeypatch):
    """``ctx`` with a runner that answers table jobs over the world's file, through the runner's
    own firewall; the requests it got."""
    sent = []

    def run_job_blocking(request, *, timeout_seconds, fresh=False):
        sent.append(request)
        result, columns = runner_table(request, w.folder / "so.csv")
        return runner_check(result, request, columns)

    monkeypatch.setattr(ctx, "run_job_blocking", run_job_blocking, raising=False)
    ctx.params = {"dataset": {"dataset_version_id": "00000000-0000-0000-0000-000000000001"}}
    return sent


def test_a_check_of_a_local_table_runs_on_the_runner_under_the_seal(w, monkeypatch):
    ctx, ws = world.prepared(w, with_primary=False)
    sent = runner_ctx(w, ctx, monkeypatch)
    entry = investigation.run_check(ctx, ws, "H1", "marginals")
    (request,) = sent
    assert request.kind == "table" and not request.table.unsealed
    assert request.table.blind_outcomes == investigation.sealed_outcomes(plan_of(ws))
    assert request.table.calls[0].args["rows"]["parts"] == ["confirmation"]
    confirmation = w.frame[part_rows(w.labels, "confirmation")]
    assert entry["answer"]["marginals"]["y"]["n"] == int(confirmation["y"].notna().sum())
    assert "rows" not in entry["args"] and "outcomes" not in entry["args"]


def test_the_runner_guard_withholds_a_joint_read_of_a_local_table(w, monkeypatch):
    ctx, ws = world.prepared(w, with_primary=False)
    runner_ctx(w, ctx, monkeypatch)
    rows = w.frame[part_rows(w.labels, "confirmation")]
    means = rows.groupby("group")["y"].mean()

    def group_gap(frame, args):
        kept = table_firewall._part_rows(frame, Rows.model_validate(args["rows"]))
        y = numbers_of(kept["y"])
        found = y.groupby(kept["group"]).mean()
        return {"marginals": {"y": {"mean": abs(float(found["b"] - found["a"]))}}}

    monkeypatch.setitem(table_firewall.OPS, "marginals", group_gap)
    assert investigation.run_check(ctx, ws, "H1", "marginals")["answer"] == {"error": JOINT_READ}
    # positive control: with the guard off the runner lets the gap out
    monkeypatch.setattr(table_firewall, "reads_outcome_jointly", lambda *_: False)
    leaked = investigation.run_check(ctx, ws, "H1", "marginals")["answer"]
    assert leaked["marginals"]["y"]["mean"] == pytest.approx(abs(means["b"] - means["a"]))
