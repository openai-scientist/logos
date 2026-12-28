"""The first checks of a Workspace opened on an outcome, with no seal decided and no outcome named
in the request (what starting a Run asks): the outcome is neither read nor taken for a feature."""

import io
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import pandas as pd
import pytest
from logos_agent import Refused
from logos_data.objects import Finding, Look

from management.workspace.data import service, tools
from management.workspace.data.store import WorkspaceRecord
from management.workspace.exposure import OPEN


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
    assert set(told) == {"column", "min", "q1", "median", "q3", "max"}  # nothing by group
    assert told["min"] == -99900 and told["max"] == held.max()
    # its range is said at the diagnosis, with no verdict and no step chosen by code
    assert "from -99900 to" in worklist(cleaning, "diagnose", [])[0]["text"]
    # a conversion is one the record takes, for the researcher to approve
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


def _strengths() -> pd.DataFrame:
    """An outcome of numbers that a word in six cells made text, each number held by one row."""
    rng = np.random.default_rng(4)
    table = pd.DataFrame({"cement": rng.normal(300, 90, 500).round(1)})
    table["strength"] = [f"{x:.2f}" for x in rng.permutation(np.linspace(1000, 9000, 500))]
    table.loc[[3, 50, 120, 300, 420, 480], "strength"] = "?"
    return table


@pytest.mark.parametrize("scope", [OPEN, "strict"])
@pytest.mark.asyncio
async def test_no_value_of_the_sealed_rows_is_in_a_reply_of_the_seal_tool(scope, monkeypatch):
    table = _strengths()
    record = WorkspaceRecord([], {}, opened_from="v1")
    data = table.to_csv(index=False).encode()
    service.run_checks(record, data, "t.csv", "v1", outcome=None, positive=None)
    service.cleaning(record).declare_outcome("strength")

    async def run(_state, _workspace, work, _actor):
        return work(record)

    monkeypatch.setattr(tools, "jobs_of", lambda _state: SimpleNamespace(run=run))
    context = SimpleNamespace(app_state=None, workspace_id=uuid4(), study_id=uuid4(),
                              user_id=uuid4(), role="assistant", model="m", kind="data",
                              scope=scope)  # fmt: skip
    seal = next(t for t in tools.data_toolkit(context) if t.name == "data_seal").fn
    said = [str(await seal("random", 0.3))]
    with pytest.raises(Refused) as again:
        await seal("random", 0.2)
    said.append(again.value.reason)
    said += [x.text for x in service.cleaning(record).limitations()]

    work = service.cleaning(record)
    aside = table.drop(index=work.exploration(work.frame).index)["strength"]
    assert len(aside) == 150 and not [v for v in aside if v != "?" and v in " ".join(said)]
    assert work.seal.strata is None  # numbers beside a few words are no classes


def test_the_words_that_made_the_outcome_text_are_told_and_none_of_its_numbers():
    table = _strengths()
    table.loc[table.index[table["strength"] != "?"][0], "strength"] = "about 60"
    record = WorkspaceRecord([], {}, opened_from="v1")
    data = table.to_csv(index=False).encode()
    service.run_checks(record, data, "t.csv", "v1", outcome=None, positive=None)
    service.cleaning(record).declare_outcome("strength")

    def outcome() -> dict:
        return next(c for c in service.columns_view(record, 20, 0)["columns"] if c.get("outcome"))

    told = outcome()["words_among_its_numbers"]
    assert told["words"] == [{"value": "?", "n": 6}] and told["of_rows"] == 500
    assert told["cells_with_a_digit_that_are_no_number"] == 1 and "about" not in str(outcome())
    service.seal(record, "tail_by_order", 0.2, [])
    held = int((table["strength"].iloc[:400] == "?").sum())
    assert held == 4 and outcome()["words_among_its_numbers"]["words"][0]["n"] == held
    # the words of an outcome of classes are its distribution: not told
    table["strength"] = np.where(np.arange(500) % 3 == 0, "yes", "no")
    classes = WorkspaceRecord([], {}, opened_from="v1")
    data = table.to_csv(index=False).encode()
    service.run_checks(classes, data, "t.csv", "v1", outcome=None, positive=None)
    service.cleaning(classes).declare_outcome("strength")
    shown = service.columns_view(classes, 20, 0)["columns"]
    assert "yes" not in str(next(c for c in shown if c.get("outcome")))
    # a wide table is read in parts, and a part names no more of the outcome than the whole
    part = service.columns_view(classes, 20, 2, ["strength"])
    assert [c["name"] for c in part["columns"]] == ["strength"] and "yes" not in str(part)
    with pytest.raises(service.CleaningError, match="no column nope"):
        service.columns_view(classes, 20, 2, ["nope"])
