"""The first checks of a Workspace opened on an outcome, with no seal decided and no outcome named
in the request (what starting a Run asks): the outcome is neither read nor taken for a feature."""

import io

import numpy as np
import pandas as pd
from logos_data.objects import Finding, Look

from management.workspace.data import service
from management.workspace.data.store import WorkspaceRecord


def _table() -> bytes:
    rng = np.random.default_rng(6)
    x = rng.normal(size=400).round(4)
    frame = pd.DataFrame({"x": x, "z": rng.normal(size=400).round(4)})
    frame["after"] = (frame["x"] * 2 + rng.normal(0, 0.1, 400)).round(4)
    frame["y"] = (frame["after"] * 3).round(4)
    return pd.concat([frame, frame.iloc[:6]]).to_csv(index=False).encode()


def test_the_outcome_waits_for_the_seal_and_is_no_feature_before_it():
    record = WorkspaceRecord([], {})
    record.outcome, record.purpose = "y", "predict_or_test"
    service.run_checks(
        record, _table(), "t.csv", "v1", outcome=None, positive=None, allow_unsealed=True
    )
    assert not list(record.items(Look))
    told = [f for f in record.items(Finding) if f.kind not in ("clear", "skipped")]
    assert told and not [f for f in told if "y" in f.columns]

    service.seal(record, "random", 0.2, [])
    looks = list(record.items(Look))
    assert looks and all(look.seal != "unsealed" for look in looks)
    copies = {tuple(f.columns) for f in record.items(Finding) if f.kind == "exact_duplicates"}
    assert len(copies) == 1


def test_settling_the_outcome_role_reads_no_row_before_the_seal():
    """Bench run 1221-175708-f7f0: the role of the outcome was settled 15 seconds before the seal,
    and four checks read it on every row, the rows the brief kept unseen among them."""
    record = WorkspaceRecord([], {}, opened_from="v1")
    service.run_checks(
        record, _table(), "t.csv", "v1", outcome=None, positive=None, allow_unsealed=True
    )
    cleaning = service.cleaning(record)
    cleaning.declare_outcome("y")
    service.rerun_after_roles(record, {}, force=True)
    assert not list(record.items(Look))

    service.seal(record, "tail_by_order", 0.2, [])
    looks = list(record.items(Look))
    seal = service.cleaning(record).seal
    assert {look.check for look in looks} >= {"outcome_profile", "outcome_relation"}
    assert {look.rows_digest for look in looks} == {seal.exploration_digest}


def test_without_a_holdout_the_outcome_is_read_on_every_row_once_that_is_decided():
    record = WorkspaceRecord([], {}, opened_from="v1")
    service.run_checks(record, _table(), "t.csv", "v1", outcome=None, positive=None)
    service.cleaning(record).declare_outcome("y")
    service.rerun_after_roles(record, {}, force=True)
    service.seal(record, "none", 0.0, [])
    looks = list(record.items(Look))
    assert looks and {look.rows_read for look in looks} == {406}


def test_the_impossible_values_of_the_outcome_are_told_before_any_average():
    from logos_dataset.worklist import outcome_range, worklist

    table = pd.read_csv(io.BytesIO(_table()))
    rng = np.random.default_rng(3)
    table["price"] = rng.uniform(300, 18000, len(table)).round(0)
    table.loc[table.index[::25], "price"] = -99900.0
    table.loc[table.index[1::50], "price"] *= 100  # typed in cents
    record = WorkspaceRecord([], {}, opened_from="v1")
    data = table.to_csv(index=False).encode()
    service.run_checks(record, data, "t.csv", "v1", outcome=None, positive=None)
    service.cleaning(record).declare_outcome("price")
    service.rerun_after_roles(record, {}, force=True)
    # nothing of it is known before the seal decides which rows may be read
    assert outcome_range(service.cleaning(record)) is None

    service.seal(record, "tail_by_order", 0.2, [])
    cleaning = service.cleaning(record)
    told = outcome_range(cleaning)
    held = table["price"].iloc[: int(len(table) * 0.8)]
    assert set(told) == {"column", "min", "max", "n_doubtful"}  # no mean, nothing by group
    assert told["min"] == -99900 and told["max"] == held.max()
    assert told["n_doubtful"] == int((held < 0).sum()) > 0
    # told until a step takes each away: a live study read both at the diagnosis and moved on
    emptied = {"kind": "to_missing", "columns": ["price"], "state": "approved", "findings": []}
    for phase in ("diagnose", "treat", "handoff"):
        todo = " ".join(item["text"] for item in worklist(cleaning, phase, []))
        assert "from -99900 to" in todo and "propose convert_units" in todo
        todo = " ".join(item["text"] for item in worklist(cleaning, phase, [emptied]))
        assert "from -99900 to" not in todo and "propose convert_units" in todo
    # and the step it names is one the record takes, for the researcher to approve
    # with the profile of the outcome as its evidence: a unit shows only in the values themselves
    seen = next(f.id for f in cleaning.findings() if f.kind == "outcome_profile")
    step = cleaning.propose("convert_units", ["price"], {"factor": 0.01, "above": 25000},
                            reason="cents", by="agent", evidence=[seen],
                            outcome_free_evidence=True)  # fmt: skip
    assert step.step_class == "outcome" and step.state == "proposed" and step.evidence == [seen]
    # what is handed to the code of the next stages holds the outcome after its steps: a live
    # study corrected its prices and Question analysed the ones as typed
    cleaning.approve(step.id, "ana", "right whatever the outcome shows")
    record.steps = [s.model_dump(mode="json") for s in cleaning.steps()]
    given = service.exploration_rows(record, ["x"], 1)
    price = pd.read_parquet(io.BytesIO(given["table"]))["price"]
    assert price.max() < 25000 < held.max()
