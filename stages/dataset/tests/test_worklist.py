"""The work of each phase is read from the record: what is left, on which objects, with which
tool. Classifying a finding moves it from the diagnosis to the treatment; a step proposed for it
moves it to the researcher's decision."""

from logos_dataset import worklist
from logos_dataset.cleaning import Cleaning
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


def test_exploration_offers_the_methods_the_columns_allow_and_never_the_outcome(tmp_path):
    cleaning = _fresh(tmp_path)
    items = worklist.worklist(cleaning, "explore", [])
    tools = " ".join(str(i["tool"]) for i in items)
    texts = " ".join(i["text"] for i in items)
    assert "data_look_at_outcome" in tools and "try to break it" in texts
    # with an outcome, the structure of the features is work only where the question asks it
    assert "rules (" in texts and "Only where the research question asks it" in texts
    assert all("y" not in (i.get("columns") or []) for i in items)
