"""Knowledge out of the code: a 0 or an end code keeps every reading open, thresholds are the
Workspace's own ``Params`` with a bound on the integrity rules, the unit of observation and the
missing mechanism carry their readings, and the context of the data and its valid ranges rest on
evidence of the record."""

import numpy as np
import pandas as pd
import pytest

from logos_data.objects import NO_REASON, DataContext, NumberWarning, ParamsChange
from logos_data.params import INTEGRITY, ParamsRefused, change_params, params_of
from logos_data.record import MemoryRecord
from logos_dataset.cleaning import Cleaning
from logos_dataset.context import (
    UNKNOWN,
    ContextRefused,
    context_of,
    correct_context,
    settle_context,
)
from logos_dataset.dictionary import add_document
from logos_dataset.runs import add_run
from logos_dataset.study import check
from tests.bank_like import checked_once


def _coded(tmp_path, n=400, seed=5):
    rng = np.random.default_rng(seed)
    visits = rng.integers(1, 30, n).astype(float)
    visits[:20] = 999  # a code or a real count: the table does not say
    glucose = rng.normal(100, 12, n).round(1)
    glucose[20:28] = 0  # a rare 0 below every other value
    frame = pd.DataFrame({"visits": visits, "glucose": glucose, "x": rng.normal(size=n)})
    path = tmp_path / "coded.csv"
    frame.to_csv(path, index=False)
    return check(path, MemoryRecord())


def test_an_end_code_keeps_both_readings_and_a_zero_is_no_finding(tmp_path):
    checked = _coded(tmp_path)
    code = next(f for f in checked.findings if f.kind == "end_code" and f.columns == ["visits"])
    assert code.status == "unknown"
    readings = code.statistics["readings"]
    assert len(readings) >= 2
    assert any("real" in r for r in readings)  # a real value is always one of them
    assert any("code" in r for r in readings)
    assert code.statistics["skill"] == "codes-and-zeros"
    assert code.statistics["value"] == 999 and code.counts["n_rows"] == 20
    codes = [f.columns for f in checked.findings if f.kind in ("end_code", "zero_inflation")]
    assert codes == [["visits"]]  # the card of glucose counts its zeros


def test_a_change_of_params_is_recorded_and_keeps_the_integrity_bounds():
    record = MemoryRecord()
    with pytest.raises(ParamsRefused, match="integrity rule"):
        change_params(record, "min_cell", 4, "smaller cells", "user-1")
    with pytest.raises(ParamsRefused, match="integrity rule"):
        change_params(record, "document_row_share", 0.6, "looser", "user-1")
    with pytest.raises(ParamsRefused, match="no threshold"):
        change_params(record, "nothing", 1, "why", "user-1")
    assert INTEGRITY["min_cell"] == ("min", 5)
    made = change_params(record, "min_cell", 10, "a small study: wider cells", "user-1")
    assert (made.field, made.old, made.new, made.by, made.number) == (
        "min_cell", 5, 10, "user-1", 1,
    )  # fmt: skip
    stricter = change_params(record, "document_row_share", 0.4, "wide rows", "user-1")
    assert stricter.number == 2
    assert params_of(record).min_cell == 10 and params_of(record).document_row_share == 0.4
    # a threshold of a check that is gone, changed in an older record, is read and left
    record.append(made.model_copy(update={"field": "missing_model_alpha", "new": 0.001}))
    assert params_of(record).min_cell == 10
    assert [c.field for c in record.items(ParamsChange)][:2] == ["min_cell", "document_row_share"]


def _version(record):
    from logos_data.objects import DatasetVersion

    return next(iter(record.items(DatasetVersion)))


@pytest.fixture
def worked(tmp_path):
    rng = np.random.default_rng(2)
    frame = pd.DataFrame({"age": rng.integers(18, 90, 200), "calls": rng.integers(0, 9, 200)})
    frame.loc[:2, "age"] = 140
    path = tmp_path / "clients.csv"
    frame.to_csv(path, index=False)
    record = checked_once(path)
    return record, Cleaning(record, _version(record))


def test_a_context_needs_evidence_of_the_record(worked):
    record, _ = worked
    with pytest.raises(ContextRefused, match="evidence"):
        settle_context(record, domain="clients", evidence=[], certainty="settled", by="agent:a")
    with pytest.raises(ContextRefused, match="no column"):
        settle_context(
            record, domain="bank clients", evidence=[{"ref": "column:salary"}],
            certainty="settled", by="agent:a",
        )  # fmt: skip
    with pytest.raises(ContextRefused, match="no object"):
        settle_context(
            record, domain="bank clients", evidence=[{"ref": "finding-nothing"}],
            certainty="settled", by="agent:a",
        )  # fmt: skip
    doc = add_document(record, "openml:1 description", "Clients of a bank called by phone.", "x")
    with pytest.raises(ContextRefused, match="quote"):
        settle_context(
            record, domain="bank clients",
            evidence=[{"ref": doc.sha256, "quote": "clients of an insurer"}],
            certainty="settled", by="agent:a",
        )  # fmt: skip
    dated = settle_context(
        record, domain="bank clients called in 1987",
        evidence=[{"ref": doc.sha256, "quote": "called by phone"}],
        certainty="settled", by="agent:a",
    )  # fmt: skip
    assert [(w.about, w.numbers) for w in record.items(NumberWarning)] == [(dated.id, ["1987"])]
    weighed = settle_context(
        record, domain="bank clients", evidence=[{"ref": "column:age"}],
        certainty="settled", by="agent:a", alternatives=[{"reading": "insurance"}],
    )  # fmt: skip
    assert weighed.alternatives == [{"reading": "insurance", "why_not": NO_REASON}]


def test_a_number_a_topic_concludes_with_and_nothing_it_cites_gives_is_warned_about(worked):
    record, _ = worked
    doc = add_document(record, "about", "Collected in 1994 by phone.", "x")
    topic = {"topic": "provenance", "confidence": "low",
             "evidence": [{"ref": doc.sha256, "quote": "Collected in 1994"}]}  # fmt: skip
    base = {"domain": "bank clients", "evidence": [{"ref": "column:age"}],
            "certainty": "settled", "by": "agent:a"}  # fmt: skip
    settle_context(record, **base, understanding=[{**topic, "conclusion": "collected in 1994"}])
    assert not list(record.items(NumberWarning))
    made = settle_context(record, **base, understanding=[
        {**topic, "conclusion": "17 branches took part", "unknowns": ["the other 23"],
         "implication": "holds for 17 branches"}])  # fmt: skip
    assert [(w.about, w.numbers) for w in record.items(NumberWarning)] == [(made.id, ["17", "23"])]


def test_the_agent_settles_without_an_answer_and_a_correction_is_a_new_version(worked):
    record, _ = worked
    first = settle_context(
        record,
        domain="clients of a bank called by phone",
        evidence=[{"ref": "column:age"}, {"ref": "column:calls"}],
        certainty="uncertain",  # the researcher could not say; settled all the same
        by="agent:assistant",
        alternatives=[{"reading": "a survey", "why_not": "calls counts contacts, not answers"}],
        datasheet={"unit_of_observation": "one client"},
        unknowns=[{"what": "who collected the calls", "implication": "the sampling is unknown"}],
    )
    assert first.certainty == "uncertain" and first.by == "agent:assistant"
    # read from the columns alone: inferred, and its history unknown without evidence
    assert first.domain_source == "inferred" and first.history == "unknown"
    assert first.datasheet["unit_of_observation"] == "one client"
    assert first.datasheet["creator"] == UNKNOWN
    with pytest.raises(ContextRefused, match="settles the context again"):
        correct_context(record, by="agent:assistant", reason="I changed my mind")
    fixed = correct_context(
        record, by="user-1", reason="It is our own CRM export.", datasheet={"creator": "our bank"}
    )
    assert fixed.based_on == [first.id] and fixed.certainty == "settled"
    assert fixed.domain == first.domain and fixed.datasheet["creator"] == "our bank"
    assert fixed.datasheet["unit_of_observation"] == "one client"
    assert context_of(record).id == fixed.id
    assert len(list(record.items(DataContext))) == 2


def _run(record, version_id, output):
    return add_run(
        record,
        command="python3 -c '...'",
        image="logos-data-sandbox:test",
        status="ok",
        version_id=version_id,
        tables={},
        output=output,
    )


def test_raw_rests_on_what_a_document_says_and_never_on_the_absence_of_traces(worked):
    record, _ = worked
    base = {
        "domain": "clients of a bank called by phone", "certainty": "settled",
        "evidence": [{"ref": "column:age"}], "by": "agent:assistant",
    }  # fmt: skip
    assert settle_context(record, **{**base, "certainty": "uncertain"}).unknowns == []
    # no trace of processing in the columns says nothing of what was done before
    with pytest.raises(ContextRefused, match="not what was done to it"):
        settle_context(record, **base, history="raw", history_evidence=[{"ref": "column:age"}])
    with pytest.raises(ContextRefused, match="raw needs evidence"):
        settle_context(record, **base, history="raw")
    with pytest.raises(ContextRefused, match="cleaned needs what shows it"):
        settle_context(record, **base, history="cleaned")
    said = "The file is the export of the call centre as recorded, nothing removed."
    doc = add_document(record, "readme", said, "upload")
    item = {"ref": doc.sha256, "quote": "as recorded, nothing removed"}
    raw = settle_context(record, **{**base, "evidence": [item]}, history="raw",
                         history_evidence=[item])  # fmt: skip
    assert raw.history == "raw" and raw.domain_source == "documented"
    cleaned = settle_context(
        record, **base, history="cleaned",
        prior_processing=[{"operation": "rows with a missing age were removed",
                           "evidence": [{"ref": "column:age"}]}],
    )  # fmt: skip
    assert cleaned.history == "cleaned" and cleaned.prior_processing[0]["evidence"]
