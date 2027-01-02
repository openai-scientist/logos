"""What a value stands for is a source's or a person's to say: a step that empties one, or reads it
as another, waits for the researcher until words that name the value are cited."""

import pandas as pd
import pytest
from logos_data.objects import Finding
from logos_dataset import handoff, told
from logos_dataset.dictionary import add_document, propose_meaning
from logos_dataset.recheck import breaks
from logos_dataset.steps import code_runner

from management.workspace.data import service
from management.workspace.data.store import WorkspaceRecord

TEXT = "ward: where the patient lay in the dry months. dose: tablets a day, -1 when not measured."


def _opened():
    table = pd.DataFrame({
        "dose": [-1, *range(2, 31)] * 10, "ward": ["NA", "a.", *["a", "b", "y"] * 2, "a", "b"] * 30,
        "y": range(300),
    })  # fmt: skip
    record = WorkspaceRecord([], {}, opened_from="v1")
    record.outcome, record.purpose = "y", "predict_or_test"
    service.run_checks(
        record, table.to_csv(index=False).encode(), "t.csv", "v1", outcome="y", positive=None,
        allow_unsealed=True,
    )  # fmt: skip
    work = service.cleaning(record)
    document = add_document(work.record, "about.txt", TEXT, "upload")
    return record, work, document


@pytest.mark.parametrize(
    ("column", "values", "cites", "waits"),
    [
        ("dose", [-1], "measured", True),
        ("ward", ["NA"], "measured", True),
        ("dose", [-1], "document", False),
        ("dose", [-1], "dose: tablets a day, -1 when not measured.", False),
        ("dose", [-1], "dose: tablets a day", True),  # says what the column is, not the value
        ("dose", [-1, 7], "document", True),  # names one of the two
        ("ward", {"y": "a"}, "where the patient lay in the dry months", True),  # no word "y"
        ("ward", {"NA": "a"}, "measured", True),  # a check that ran says nothing of a value
        ("ward", {"NA": None}, "variants", True),
        ("ward", {"a.": "a"}, "variants", False),  # two spellings of one label, as the check says
        ("ward", {"y": "a"}, "variants", True),
        ("dose", [1], "dose: tablets a day, -1 when not measured.", True),  # -1 is no 1
        ("dose", [-1], "another", True),  # what is written of another column
    ],
)
def test_a_value_nobody_named_is_given_a_meaning_by_the_researcher(column, values, cites, waits):
    record, work, document = _opened()
    if cites == "measured":  # any measurement of the record
        cited = next(f.id for f in work.record.items(Finding) if f.check == "exact_duplicates")
    elif cites == "document":
        cited = document.sha256
    elif cites == "variants":
        cited = next(f.id for f in work.record.items(Finding) if f.kind == "label_variant")
    else:
        about = column
        if cites == "another":
            about, cites = "ward", TEXT
        propose_meaning(work, column=about, meaning="m", role="measure", by="agent:data",
                        document_sha256=document.sha256, quote=cites)  # fmt: skip
        cited = f"column:{about}"
    kind, params = "to_missing", {"values": values, "reason": "not_measured"}
    if isinstance(values, dict):
        kind, params = "map_values", {"mapping": values}
    step = work.propose(kind, [column], params, reason="r", by="agent", evidence=[cited])
    assert service.researcher_approves(record, step.id) is waits


@pytest.mark.parametrize(
    ("line", "cites", "waits"),
    [
        ('df["dose"] = df["dose"].mask(df["dose"] == -1)', "a.", True),
        ('df["dose"] = df["dose"].mask(df["dose"] == -1)', "-1 when not measured", False),
        ('df["ward"] = df["ward"].replace("y", "a")', "the dry months", True),
        ('df["dose"] = df["dose"] * 10', "tablets a day", False),  # no value picked out
    ],
)
def test_code_that_empties_or_renames_a_value_waits_as_the_same_step_does(line, cites, waits):
    record, work, document = _opened()
    if cites == "a.":
        cited = next(f.id for f in work.record.items(Finding) if f.kind == "label_variant")
    else:
        propose_meaning(work, column="ward" if "ward" in line else "dose", meaning="m",
                        role="measure", by="agent:data", document_sha256=document.sha256,
                        quote=cites)  # fmt: skip
        cited = "column:ward" if "ward" in line else "column:dose"
    code = f"def step(df):\n    {line}\n    return df\n"

    def here(table, code, parts):  # stands in for the sandbox
        space = {}
        exec(code, space)
        return [space["step"](t.copy()) for t in (table, *(table.iloc[p] for p in parts))]

    with code_runner(here):
        step = work.propose_code(code, reason="r", by="agent", evidence=[cited])
    assert service.researcher_approves(record, step.id) is waits


def _rule(column, **said):
    return {"column": column, "low": None, "high": None, "written": None, "follows": None,
            "missing": [], "spellings": [], "said_wrong": "",
            "why": "what it measures"} | said  # fmt: skip


def _ranges(record, column):
    return {
        (f.statistics.get("low"), f.statistics.get("high"), f.statistics["range_source"]["kind"])
        for f in service.cleaning(record).findings()
        if f.check == "agent:valid_range" and f.columns == [column] and f.source != "rejected"
    }


def test_the_contract_never_takes_the_place_of_what_a_person_said():
    record, _, _ = _opened()
    service.hold(record, _rule("y", low=0, high=300), "agent:assistant")
    said = {"kind": "reasoning", "said": "they say 0 to 100"}
    service.add_range(record, column="y", low=0, high=100, reason="they say 0 to 100", source=said,
                      evidence=[])  # fmt: skip
    for high in (200, 100):  # written again otherwise, and then just as they said
        service.hold(record, _rule("y", low=0, high=high), "agent:assistant")
        assert _ranges(record, "y") == {(0, 100, "reasoning"), (0, high, "contract")}
        assert told.outcome_bounds(service.cleaning(record)).statistics["high"] == 100


def test_a_rule_taken_back_goes_and_one_judged_stays():
    record, work, _ = _opened()
    service.hold(record, _rule("dose", high=20), "agent:assistant")
    service.hold(record, _rule("dose"), "agent:assistant")
    assert not _ranges(record, "dose")
    service.hold(record, _rule("dose", high=25), "agent:assistant")
    (made,) = [
        f for f in work.findings() if f.check == "agent:valid_range" and f.source != "rejected"
    ]
    work.classify(made.id, "signal", "they say such doses are given", "researcher")
    service.hold(record, _rule("dose", high=28), "agent:assistant")
    assert _ranges(record, "dose") == {(None, 25, "contract")}


def test_what_they_say_is_wrong_is_handed_on_though_no_row_can_be_named():
    """Run 0102-071923-7a3b: "one of our scales shows pounds, nobody wrote down who" reached the
    contract and no limitation of the version that was passed on."""
    record, work, _ = _opened()
    words = "some were weighed in pounds, nobody wrote down who"
    for _ in range(2):  # the contract written again says it once
        service.hold(record, _rule("dose", said_wrong=words), "agent:assistant")
    handed = handoff.findings_open(work, work.head())
    (doubt,) = [x for x in handed if words in x["text"]]
    assert doubt["columns"] == ["dose"]


def test_a_range_the_contract_reasoned_out_is_no_evidence_for_a_change():
    record, work, _ = _opened()
    service.hold(record, _rule("dose", low=0, high=20), "agent:assistant")
    (made,) = [f for f in work.findings() if f.check == "agent:valid_range"]
    step = work.propose("clip", ["dose"], {"low": 0, "high": 20}, reason="r", by="agent",
                        evidence=[made.id])  # fmt: skip
    assert service.researcher_approves(record, step.id)


def test_a_code_with_gaps_is_written_as_the_file_has_it():
    table = pd.DataFrame({"zip": [10003.0, None, 10004.0, 7.0]})
    assert breaks(table, "zip", {"written": r"\d{5}"})["written"].tolist() == [
        False, False, False, True]  # fmt: skip
