"""The core catches each fault a plan can carry, and lets a sound design of every question type
through, its dry run included."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from logos_design import fill
from logos_design.runfn import source
from tests.seeded_designs import PROCESS, clean_plans, plan_faults, tables
from tests.test_dry_run import _run

TABLE = {"compare_groups": "gpa", "describe": "gpa", "cluster": "gpa", "forecast": "sales"}


@pytest.mark.parametrize("case", plan_faults(), ids=lambda c: c.name)
def test_a_plan_with_a_fault_is_blocked(case):
    assert set(case.build()) == {case.expect}


@pytest.mark.parametrize("design", clean_plans(), ids=lambda d: d[0])
def test_a_sound_design_of_every_question_type_goes_through(design, tmp_path):
    kind, question, data, decisions = design
    filled = fill(question, data, decisions)
    assert {p.code for p in filled.problems if p.blocking} <= PROCESS
    if kind == "explore":  # nothing to run
        return
    protocol = filled.protocol
    untuned = protocol.validation.model_copy(update={"tuning": "none"})
    protocol = protocol.model_copy(update={"validation": untuned})
    dry, _ = _run(tmp_path, protocol, tables()[TABLE.get(kind, "bank")], source(protocol))
    assert dry.status == "passed", [p.message for p in dry.problems]
    assert not [i.code for i in dry.leakage if i.status == "fail"]


def test_a_forecast_reads_only_what_is_known_when_it_is_made(tmp_path, monkeypatch):
    """Three days ahead: yesterday's sales are not known yet. The horizon was asked for and never
    reached the run, so every forecast was scored as one of the next day."""
    from logos_design.check import plan, sandbox_files

    (_, question, data, decisions) = next(x for x in clean_plans() if x[0] == "forecast")
    ahead = decisions.model_copy(update={"horizon": 3})
    monkeypatch.chdir(tmp_path)
    (tmp_path / "plan.json").write_text(json.dumps(plan(fill(question, data, ahead).protocol)))
    pd.DataFrame({"sales": np.arange(20.0), "day": np.arange(20), "price": 1.0, "promo": 0}
                 ).to_parquet("table.parquet")  # fmt: skip
    found: dict = {"__name__": "harness"}
    body = sandbox_files()["harness.py"].decode().rsplit("\nmain()", 1)[0]
    exec(compile(body, "harness.py", "exec"), found)  # noqa: S102 - the platform's own file
    lags = found["features"]()[["lag_1", "lag_2", "lag_3"]]
    assert lags.iloc[10].tolist() == [7.0, 6.0, 5.0]
    # nor does it learn from the two days before the forecast, whose sales it could not know
    for scheme, more in (("rolling_origin", {}), ("sealed_part", {"train_rows": 15})):
        found["PLAN"].update({"scheme": scheme, "limit_splits": None, **more})
        for *_, train, test in found["splits"](None):
            assert train.max() == test.min() - 3 and len(train) == test.min() - 2
    # rows out of time order: the folds a model is tuned on follow the order it is given its rows in
    found["TABLE"] = found["TABLE"].sample(frac=1, random_state=1).reset_index(drop=True)
    found["PLAN"].update({"scheme": "rolling_origin", "horizon": 1})
    for *_, train, _ in found["splits"](None):
        assert found["TABLE"]["day"].iloc[train].is_monotonic_increasing


def test_many_shops_followed_over_the_same_days_can_be_forecast(tmp_path):
    """Every shop starts on the same day: whole shops in time order is a split nothing can pass."""
    from logos_design.model import ColumnFact, HandedRule
    from tests.test_dry_run import _run

    (_, question, data, decisions) = next(x for x in clean_plans() if x[0] == "forecast")
    data = data.model_copy(update={
        "columns": [*data.columns, ColumnFact(name="shop")],
        "constraints": [*data.constraints, HandedRule(kind="split_by_group", columns=["shop"])],
    })  # fmt: skip
    p = fill(question, data, decisions).protocol
    assert (p.validation.scheme, p.validation.group_by) == ("rolling_origin", ["shop"])
    rng, day = np.random.default_rng(0), np.tile(np.arange(20), 15)
    table = pd.DataFrame({"sales": rng.normal(100, 9, 300), "day": day, "price": rng.random(300),
                          "promo": 0, "shop": np.repeat(np.arange(15), 20)})  # fmt: skip
    dry, _ = _run(tmp_path, p, table, source(p))
    status = {i.code: i.status for i in dry.leakage}
    assert (dry.status, status["L3.1"], status["L3.2"]) == ("passed", "pass", "pass"), [
        x.message for x in dry.problems]  # fmt: skip
