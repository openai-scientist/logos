"""The operation ``screening`` asked as a table job: what a runner computes for a file it holds."""

import numpy as np
import pandas as pd
import pytest
from logos_contract.jobs import TableAsk, TableCall
from pydantic import ValidationError

from logos_tables.firewall import answer_screened
from logos_tables.tiers import REFUSED_BEFORE_UNSEAL, InfoTier, refused_before_unseal, tier_of
from tests.screening_args import build


def _call(**more) -> TableCall:
    return TableCall(op="screening", args=build(numeric=["x", "y"], **more))


def _frame() -> pd.DataFrame:
    rng = np.random.default_rng(3)
    x = rng.normal(size=200)
    x[:30] = np.nan
    return pd.DataFrame({"x": x, "y": rng.normal(size=200)})


def test_a_job_names_the_operation_and_the_contract_refuses_any_other():
    assert _call().op == "screening"
    with pytest.raises(ValidationError):
        TableCall(op="screening_of_everything", args={})


def test_a_job_answers_with_findings_that_pass_the_firewall():
    ask = TableAsk(filename="t.csv", calls=[_call()], unsealed=True)
    (answer,) = answer_screened(_frame(), ask)
    found = {f["check_id"]: f for f in answer["screening"]["findings"]}
    assert found["value_completeness"]["columns"] == ["x"]
    assert found["value_completeness"]["counts"] == {"n_missing": 30, "n_rows": 200}


def test_a_declared_outcome_is_read_alone_and_an_undeclared_one_with_every_column():
    assert tier_of(_call(outcomes=["y"]), outcome="y", exposure="x") == InfoTier.I2
    assert tier_of(_call(), outcome="y", exposure="x") == InfoTier.I4
    assert tier_of(_call()) == InfoTier.I1


def test_before_unseal_a_job_that_does_not_declare_the_outcome_is_refused():
    open_ask = TableAsk(filename="t.csv", calls=[_call(outcomes=["y"])], outcome="y", exposure="x")
    silent = TableAsk(filename="t.csv", calls=[_call()], outcome="y", exposure="x")
    assert refused_before_unseal(open_ask) == [False]
    assert refused_before_unseal(silent) == [True]
    assert answer_screened(_frame(), silent) == [{"error": REFUSED_BEFORE_UNSEAL}]
