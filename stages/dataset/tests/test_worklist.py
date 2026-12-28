"""The work of each phase is read from the record: what is left, on which objects, with which
tool. Classifying a finding moves it from the diagnosis to the treatment; a step proposed for it
moves it to the researcher's decision."""

import numpy as np
import pandas as pd

from logos_data.objects import DatasetVersion, Pattern, Run
from logos_data.record import MemoryRecord
from logos_dataset import worklist
from logos_dataset.cards import finding_card
from logos_dataset.cleaning import Cleaning
from logos_dataset.study import check
from tests.bank_like import bank_like, checked_bank


def _fresh(tmp_path) -> Cleaning:
    record, version = checked_bank(tmp_path, bank_like(n=400))
    return Cleaning(record, version)


def test_diagnosis_lists_each_unclassified_finding_with_its_readings_and_skill(tmp_path):
    cleaning = _fresh(tmp_path)
    items = worklist.worklist(cleaning, "diagnose", [])
    assert "findings unclassified" in items[0]["text"]
    pdays = [i for i in items if "end_code on pdays" in i["text"]]
    assert pdays and "Skill codes-and-zeros" in pdays[0]["text"]
    assert pdays[0]["tool"] == "data_classify_findings" and pdays[0]["findings"]
    assert "999" not in str([i["text"] for i in items])  # names and ids, never a value of a row


def test_an_error_needs_a_step_and_a_proposed_step_waits_for_the_researcher(tmp_path):
    cleaning = _fresh(tmp_path)
    found = next(f for f in cleaning.findings() if f.kind == "end_code")
    # a classification is a new version of the finding, with its own id
    code = cleaning.classify(found.id, "error", "the codebook says 999 is never contacted", "a")
    treat = worklist.worklist(cleaning, "treat", [])
    (need,) = [i for i in treat if code.id in i.get("findings", [])]
    assert need["tool"].startswith("data_findings")
    step = {"id": "s1", "kind": "to_missing", "columns": ["pdays"], "findings": [code.id],
            "state": "proposed"}  # fmt: skip
    items = worklist.worklist(cleaning, "treat", [step])
    assert not [i for i in items if code.id in i.get("findings", [])]
    assert [i for i in items if i.get("step") == "s1"][0]["tool"] == "data_decide"


def test_exploration_offers_the_methods_the_columns_allow_and_never_the_outcome(tmp_path):
    cleaning = _fresh(tmp_path)
    items = worklist.worklist(cleaning, "explore", [])
    tools = " ".join(str(i["tool"]) for i in items)
    texts = " ".join(i["text"] for i in items)
    assert "data_look_at_outcome" in tools and "try to break it" in texts
    # with an outcome, the structure of the features is work only where the question asks it
    assert "rules (" in texts and "Only where the research question asks it" in texts
    assert all("y" not in (i.get("columns") or []) for i in items)


def test_with_no_outcome_the_aim_is_asked_with_options_not_forced(tmp_path):
    path = tmp_path / "people.csv"
    bank_like(n=200).drop(columns=["y"]).to_csv(path, index=False)
    record = MemoryRecord()
    check(path, record, allow_unsealed=True)
    cleaning = Cleaning(record, next(iter(record.items(DatasetVersion))))
    asked = [i for i in worklist.worklist(cleaning, "understand", []) if "aim" in i["text"]]
    assert asked and "no outcome yet" in asked[0]["text"]
    cleaning.declare_no_outcome()
    assert not [i for i in worklist.worklist(cleaning, "understand", []) if "aim" in i["text"]]
    explore = worklist.worklist(cleaning, "explore", [])
    assert not [i for i in explore if "subgroups" in str(i["tool"])]


def test_a_finding_that_cannot_be_known_is_not_asked_again(tmp_path):
    cleaning = _fresh(tmp_path)
    (code,) = [f for f in cleaning.findings() if f.kind == "end_code"]
    settled = cleaning.classify(code.id, "unknown", "no source says what 999 is", "agent:a")
    for phase in ("diagnose", "treat", "handoff"):
        items = worklist.worklist(cleaning, phase, [])
        assert not [i for i in items if settled.id in i.get("findings", [])]
        assert not [i for i in items if "stay unknown" in i["text"]]


def test_a_first_look_at_the_raw_rows_does_not_stand_for_the_wide_look_at_the_cleaned(tmp_path):
    """A live run wrote the raw gap of its groups down before any cleaning; exploration then no
    longer asked for the other directions, and handed one pattern on."""
    cleaning = _fresh(tmp_path)

    def asked(table: str) -> bool:
        run = Run(
            command="python3 look.py", tables={table: "0" * 64}, image="sandbox",
            execution_status="succeeded", output_status="shown",
            output={"gap": 1}, reads_outcome=True, sequence=1, based_on=[cleaning.version.id],
        )  # fmt: skip
        cleaning.record.append(run)
        cleaning.record.append(Pattern(
            description="gap", run=run.id, columns=["age"], size=3, reads_outcome=True,
            after_outcome=True, runs=1, looks=1, proposed_by="agent",
        ))  # fmt: skip
        items = worklist.worklist(cleaning, "explore", [{"id": "s1", "state": "approved"}])
        return any("the other directions" in i["text"] for i in items)

    assert asked("exploration.csv")
    assert not asked("clean_exploration.csv")


def test_findings_of_one_kind_are_one_line_of_work_and_the_likely_errors_come_first(tmp_path):
    n = 600
    rng = np.random.default_rng(3)
    piled = {f"p{i:02}": np.minimum(rng.normal(size=n).round(3), 0.5) for i in range(20)}
    coded = rng.integers(20, 60, n).astype(float)
    coded[rng.choice(n, 24, replace=False)] = -999
    record, version = checked_bank(
        tmp_path, pd.DataFrame({**piled, "z_age": coded, "y": rng.choice(["yes", "no"], n)})
    )
    cleaning = Cleaning(record, version)
    items = worklist.worklist(cleaning, "diagnose", [])
    texts = [i["text"] for i in items]
    code = next(n for n, t in enumerate(texts) if "end_code on z_age" in t)
    (pile,) = [n for n, t in enumerate(texts) if t.startswith("floor_ceiling on ")]
    assert code < pile and len(items[pile]["findings"]) >= 20
    assert "more" in texts[pile]  # the columns the line does not name are counted
    found = next(f for f in cleaning.findings() if f.kind == "end_code")
    assert finding_card(found)["attention"] == "first"
