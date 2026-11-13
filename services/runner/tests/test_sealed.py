"""A table job made while the results of a locked analysis are sealed: on the confirmation rows only
outcome-blind checks answer, the guard withholds an answer that reads the outcome with another
column, and the runner's firewall refuses any other answer that would leave."""

from __future__ import annotations

from typing import Any

import pandas as pd
import pytest
from logos_contract import JobRequest
from logos_contract.jobs import TableAsk, TableCall
from logos_tables import firewall as table_firewall
from logos_tables.firewall import JOINT_READ, NOT_BLIND
from logos_tables.harmonise import numbers_of
from logos_tables.tiers import REFUSED_BEFORE_UNSEAL

from logos_runner.firewall import FirewallError, check
from logos_runner.table import table
from tests.helpers import FILENAME, TRUE_EFFECT, survey, write_csv

VERSION = "00000000-0000-0000-0000-000000000001"
BLIND = {"outcomes": ["y"], "min_cell": 5}
MARGINALS = TableCall(op="marginals", args={"columns": ["y", "group"], **BLIND})


def request(sha256: str, *calls: TableCall, **more: Any) -> JobRequest:
    ask = TableAsk(filename=FILENAME, calls=list(calls), blind_outcomes=["y"], **more)
    return JobRequest(kind="table", dataset_version_id=VERSION, snapshot_sha256=sha256, table=ask)


@pytest.fixture
def written(tmp_path):
    return write_csv(survey(), tmp_path)


def test_only_an_outcome_blind_check_answers_and_the_answers_pass_the_firewall(written):
    path, sha256 = written
    hashed, leakage = TableCall(op="hash"), TableCall(op="leakage", args={"outcome": "y"})
    job = request(sha256, MARGINALS, hashed, leakage)
    result, names = table(job, path)
    assert "marginals" in result.table[0]
    assert result.table[1:] == [{"error": NOT_BLIND}] * 2
    assert check(result, job, names) == result
    # unsealed, the same calls answer
    opened, _ = table(request(sha256, hashed, unsealed=True), path)
    assert "hash" in opened.table[0]


def group_gap(frame: pd.DataFrame, _args: dict[str, Any]) -> dict[str, Any]:
    """An operation that claims to be blind and answers the gap of the outcome between the groups:
    the joint statistic the seal must keep in."""
    y = numbers_of(frame["y"])
    y = y.where(y > -90)
    means = y.groupby(frame["group"]).mean()
    return {"marginals": {"y": {"mean": abs(float(means["b"] - means["a"]))}}}


def test_the_guard_withholds_a_joint_statistic_and_lets_it_out_only_when_off(written, monkeypatch):
    path, sha256 = written
    monkeypatch.setitem(table_firewall.OPS, "marginals", group_gap)
    job = request(sha256, MARGINALS)
    result, names = table(job, path)
    assert result.table == [{"error": JOINT_READ}]
    assert check(result, job, names) == result
    # positive control: with the guard off the gap leaves, and it is the effect in the data
    monkeypatch.setattr(table_firewall, "reads_outcome_jointly", lambda *_: False)
    leaked, _ = table(job, path)
    assert leaked.table[0]["marginals"]["y"]["mean"] == pytest.approx(TRUE_EFFECT, abs=1.0)


def test_the_firewall_refuses_an_answer_the_seal_should_have_refused(written):
    path, sha256 = written
    hashed = TableCall(op="hash")
    job = request(sha256, hashed)
    opened = request(sha256, hashed, unsealed=True)
    result, names = table(opened, path)
    assert "hash" in result.table[0]
    with pytest.raises(FirewallError):
        check(result, job, names)
    # positive control: the same answer passes once the results are unsealed
    assert check(result, opened, names) == result


def test_a_job_with_a_call_the_tier_refuses_while_sealed_still_answers(written):
    path, sha256 = written
    args = {"columns": [], "related": ["y", "group"], "min_cell": 5, "max_levels": 5}
    joint = TableCall(op="relations", args=args)
    job = request(sha256, MARGINALS, joint, outcome="y", exposure="group")
    result, names = table(job, path)
    assert result.table[1] == {"error": REFUSED_BEFORE_UNSEAL}
    assert check(result, job, names) == result  # the refusal does not fail the job
    assert "marginals" in result.table[0]
