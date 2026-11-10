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


def _coded_income() -> pd.DataFrame:
    rng = np.random.default_rng(4)
    income = rng.normal(40_000, 8_000, 300)
    income[:90] = 99_999.0
    return pd.DataFrame({"income": income, "y": rng.normal(size=300)})


def _found(frame: pd.DataFrame, **more) -> dict:
    (answer,) = answer_screened(
        frame,
        TableAsk(
            filename="t.csv",
            calls=[TableCall(op="screening", args=build(numeric=["income", "y"], **more))],
            unsealed=True,
        ),
    )
    return {f["check_id"]: f for f in answer["screening"]["findings"]}


def test_a_declared_missing_code_is_a_missing_cell_and_no_value_at_the_end_of_the_scale():
    assert "floor_ceiling" in _found(_coded_income())  # positive control: read as a value
    found = _found(_coded_income(), missing_codes={"income": ["99999"]})
    assert found["value_completeness"]["counts"] == {"n_missing": 90, "n_rows": 300}
    assert "floor_ceiling" not in found


def test_a_declared_code_written_as_text_is_found_however_the_number_is_spelled():
    frame = _coded_income().astype({"income": object})
    frame.loc[:29, "income"] = "99999.0"
    frame.loc[30:89, "income"] = " 99999"
    found = _found(frame, missing_codes={"income": ["99999"]})
    assert found["value_completeness"]["counts"] == {"n_missing": 90, "n_rows": 300}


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
