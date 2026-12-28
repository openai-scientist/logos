"""What the data calls for is decided, with why, or says it waits."""

import pytest

from logos_data.objects import DocumentExtract, Look
from logos_dataset.cleaning import CleaningError
from logos_dataset.context import add_range_check
from logos_dataset.decisions import CLASS_METRIC, decisions, settle_metric
from logos_dataset.handoff import answer_timing, handoff, schema_errors
from logos_dataset.multiverse import treatment_options
from logos_dataset.runs import add_run
from logos_dataset.verify import verify
from tests.bank_like import bank_like
from tests.test_phase_contract import _states, _study


def _owed(cleaning, key: str) -> list[dict]:
    return [d for d in decisions(cleaning) if d["key"] == key]


def test_columns_that_change_along_the_file_owe_nothing_and_a_declared_time_is_told(tmp_path):
    from logos_dataset.dictionary import declare_time_order, propose_meaning
    from logos_dataset.handoff import readiness
    from logos_dataset.seal import SEAL_MIXES_PERIODS

    cleaning = _study(tmp_path, bank_like(n=400), outcome="y", seal="random:0.2")
    # what an older study wrote on the drift alone: a file sorted by price drifts too
    cleaning.add_limitation(SEAL_MIXES_PERIODS, "rows that change along the file")

    def mixed() -> tuple[list[str], bool]:
        said = [x.text for x in cleaning.limitations() if x.kind == SEAL_MIXES_PERIODS]
        levels = readiness(cleaning, cleaning.head())["levels"]
        (fits,) = [c["holds"] for x in levels for c in x["conditions"]
                   if c["name"] == "seal_fits_time_order"]  # fmt: skip
        return said, fits

    assert any(f.kind == "drift" for f in cleaning.findings())
    assert mixed() == ([], True)
    propose_meaning(cleaning, column="euribor3m", meaning="the day", role="time", by="ana")
    (text,), fits = mixed()
    assert "euribor3m" in text and fits  # a date on a row is told, and lowers nothing
    declare_time_order(cleaning, "the codebook: rows are ordered by date", "ana", [])
    (text,), fits = mixed()
    assert "resemble each other" in text and not fits
    grouped = _study(tmp_path, bank_like(n=400), outcome="y", seal="by_group:0.2:job")
    declare_time_order(grouped, "the codebook: rows are ordered by date", "ana", [])
    cleaning = grouped
    (text,), fits = mixed()
    assert "resemble each other" in text and fits


def test_a_code_waits_until_a_step_takes_that_value_or_someone_keeps_it(tmp_path):
    cleaning = _study(tmp_path, bank_like(n=400), outcome="y")

    def open_on(column: str) -> bool:
        return any(
            d["state"] == "open" for d in _owed(cleaning, "code") if d["columns"] == [column]
        )

    # a step on the column that takes another value out decides nothing about 999
    for value, reason in ((-7, "invalid"), (999, "not_applicable")):
        assert open_on("pdays")
        step = cleaning.propose("to_missing", ["pdays"], {"values": [value], "reason": reason},
                                reason="the codebook", by="agent:a")  # fmt: skip
        cleaning.approve(step.id, "ana", "the codebook")
    assert not open_on("pdays")
    (pdays,) = [d for d in _owed(cleaning, "code") if d["columns"] == ["pdays"]]
    assert pdays["how"] == "to_missing as not_applicable"
    word = next(f for f in cleaning.findings() if f.kind == "missing_word" and f.columns == ["job"])
    cleaning.keep_as_is(word.id, "a group of its own", "ana")
    assert not open_on("job")


def test_repeated_rows_and_a_class_outcome_wait_for_a_decision(tmp_path):
    cleaning = _study(tmp_path, bank_like(n=400), outcome="y")
    (repeats,) = _owed(cleaning, "duplicates")
    assert repeats["state"] == "open"
    kept = cleaning.keep_as_is(repeats["findings"][0], "two clients may be alike", "ana")
    assert _owed(cleaning, "duplicates")[0]["how"] == "kept as it is"
    assert kept.columns == []  # repeated rows limit the table, not the first column compared

    assert _states(cleaning, "explore")["metric_settled"] == "unknown"
    made = settle_metric(cleaning, "PR-AUC", "the share of yes", "yes is rare", "agent:a")
    assert made.kind == CLASS_METRIC and "yes, is" in made.text
    assert _states(cleaning, "explore")["metric_settled"] == "pass"
    made = settle_metric(cleaning, "balanced accuracy", "the majority", "both classes count", "a")
    assert [x.id for x in cleaning.limitations() if x.kind == CLASS_METRIC] == [made.id]


def test_a_column_a_document_times_waits_for_its_answer_and_the_handoff_lists_it_all(tmp_path):
    cleaning = _study(tmp_path, bank_like(n=400), outcome="y")
    assert _states(cleaning, "understand")["timing_read"] == "na"
    cleaning.record.append(DocumentExtract(
        kind="timing", columns=["duration"], content="known after the call", document="0" * 64,
        quote="the duration is not known before a call is performed", by="agent:a",
        based_on=[cleaning.version.id]))  # fmt: skip
    assert _states(cleaning, "understand")["timing_read"] == "unknown"
    answer_timing(cleaning, "duration", False, "the codebook says so", "agent:a")
    assert _states(cleaning, "understand")["timing_read"] == "pass"
    document = handoff(cleaning, gated=False)
    assert not schema_errors(document)
    said = {(d["key"], d["state"]) for d in document["decisions"]}
    assert ("timing", "decided") in said and ("code", "open") in said


def test_words_for_one_reason_go_in_one_step_and_a_value_mapped_to_itself_stays(tmp_path):
    table = bank_like(n=400)
    table["job"] = table["job"].mask(table.index % 40 == 3, "N/A")
    cleaning = _study(tmp_path, table, outcome="y")
    (job,) = [d for d in _owed(cleaning, "code") if d["columns"] == ["job"]]
    (shown,) = [
        o for o in treatment_options(cleaning, job["findings"])[job["findings"][0]]
        if o["option"] == "to_missing"
    ]  # fmt: skip
    assert len(shown["step"]["params"]["values"]) == 2

    def decided() -> bool:
        return [d for d in _owed(cleaning, "code") if d["columns"] == ["job"]][0][
            "state"
        ] == "decided"

    def approve(kind: str, params: dict) -> None:
        step = cleaning.propose(kind, ["job"], params, reason="r", by="agent:a",
                                findings=job["findings"])  # fmt: skip
        cleaning.approve(step.id, "ana", "r")

    approve("map_values", {"mapping": {"unknown": "unknown", "N/A": "N/A"}})
    assert not decided()
    approve("to_missing", shown["step"]["params"])  # the option shown can be proposed as it is
    assert decided()


def test_a_step_on_a_column_named_the_outcome_later_can_be_withdrawn(tmp_path):
    cleaning = _study(tmp_path, bank_like(n=400))
    step = cleaning.propose("to_missing", ["y"], {"values": ["no"], "reason": "unknown"},
                            reason="r", by="agent:a")  # fmt: skip
    cleaning.approve(step.id, "ana", "r")
    version = cleaning.head()
    cleaning.declare_outcome("y")
    broken = verify(cleaning, version)
    held = {c["name"]: c for c in broken.conditions}
    assert not held["rebuild"]["holds"] and held["steps"]["failing"][0]["step"] == step.id
    cleaning.reject(step.id, "agent:a", "it changes the outcome")
    held = {c["name"]: c["holds"] for c in verify(cleaning, cleaning.head()).conditions}
    assert held["rebuild"] and held["steps"]


def test_an_approved_step_another_needs_is_withdrawn_after_it(tmp_path):
    cleaning = _study(tmp_path, bank_like(n=400), outcome="y")
    made = []
    for kind, columns, params in (
        ("to_missing", ["pdays"], {"values": [999], "reason": "not_applicable"}),
        ("map_values", ["pdays__not_applicable"], {"mapping": {"True": "never"}}),
    ):
        step = cleaning.propose(kind, columns, params, reason="r", by="agent:a")
        assert cleaning.approve(step.id, "ana", "r").step.state == "approved"
        made.append(step.id)
    with pytest.raises(CleaningError, match=made[1]):
        cleaning.reject(made[0], "ana", "r")
    for step_id in reversed(made):
        cleaning.reject(step_id, "ana", "r")
    assert cleaning.recipe() == []


def test_a_pile_at_an_end_that_is_a_code_is_decided_with_that_code():
    from logos_data.objects import Finding
    from logos_dataset.decisions import same_code

    def found(kind, column, **counts):
        return Finding(check=kind, check_version="1", kind=kind, columns=[column],
                       counts=counts, statistics={}, based_on=["v"])  # fmt: skip

    pile = found("floor_ceiling", "bp", n_at_end=20, n_rows=600)
    code = found("end_code", "bp", n_rows=20)
    assert same_code(pile, [found("end_code", "bp", n_rows=19), code]) is code
    # another column, or a pile of other rows than the code's, is its own fact
    assert same_code(pile, [found("end_code", "f2", n_rows=20)]) is None
    assert same_code(found("floor_ceiling", "bp", n_at_end=90, n_rows=600), [code]) is None


def test_the_platform_refuses_a_step_that_changes_nothing_and_names_what_did(tmp_path):
    from logos_dataset.steps import StepRefused

    cleaning = _study(tmp_path, bank_like(n=400), outcome="y")
    flag = cleaning.propose("flag_value", ["pdays"], {"value": 999, "flag": "never"},
                            reason="r", by="agent:a")  # fmt: skip
    cleaning.approve(flag.id, "ana", "the codebook")
    # the flag already emptied 999: the same code made missing again changes no cell
    with pytest.raises(StepRefused, match=f"flag_value .*{flag.id}"):
        cleaning.propose("to_missing", ["pdays"], {"values": [999], "reason": "not_applicable"},
                         reason="r", by="agent:a", changes_something=True)  # fmt: skip
    # a cell is read without its edge spaces: so is the key of a mapping
    job = cleaning.frame["job"].dropna().astype(str).iloc[0]
    mapped = cleaning.propose("map_values", ["job"], {"mapping": {f"{job} ": "x"}},
                              reason="r", by="agent:a", changes_something=True)  # fmt: skip
    assert mapped.params["mapping"] == {job: "x"}
    assert cleaning.effect(mapped.id)["cells_changed"] > 0
    with pytest.raises(StepRefused, match="mapped twice"):
        cleaning.propose("map_values", ["job"], {"mapping": {job: "x", f" {job}": "y"}},
                         reason="r", by="agent:a")  # fmt: skip


def test_the_positive_class_is_declared_without_a_look_and_reaches_the_handoff(tmp_path):
    cleaning = _study(tmp_path, bank_like(n=400))
    with pytest.raises(CleaningError, match="declare the outcome first"):
        cleaning.declare_positive("yes")
    cleaning.declare_outcome("y")
    from logos_data.objects import Look

    looks = len(list(cleaning.record.items(Look)))
    cleaning.declare_positive("yes")
    assert len(list(cleaning.record.items(Look))) == looks  # their word, no read of cells
    assert handoff(cleaning)["positive_class"] == "yes"

@pytest.mark.parametrize("said_after", [False, True])
def test_the_positive_class_keeps_its_meaning_through_a_change_of_codes(tmp_path, said_after):
    frame = bank_like(n=400)
    frame["y"] = frame["y"].map({"no": "1", "yes": "2"})  # 1: no, 2: subscribed
    cleaning = _study(tmp_path, frame, outcome="y")

    if not said_after:
        cleaning.declare_positive("2")
    step = cleaning.propose("map_values", ["y"], {"mapping": {"1": "0", "2": "1"}},
                            reason="the codebook", by="agent:a")  # fmt: skip
    cleaning.approve(step.id, "ana", "the codebook")
    if said_after:
        cleaning.declare_positive("1")  # as the table writes it now
    assert handoff(cleaning)["positive_class"] == "1"
    assert cleaning.positive_raw() == "2"  # as the uploaded table writes it, which the suite reads


def test_what_rests_on_the_outcome_says_it_read_it(tmp_path):
    cleaning = _study(tmp_path, bank_like(n=400).assign(y=range(400)), outcome="y")
    run = add_run(cleaning.record, command="python3 a.py", image="test", status="ok",
                  version_id=cleaning.version.id, tables={}, output={"n": 3},
                  reads_outcome=True)  # fmt: skip
    found = cleaning.add_finding(name="odd", kind="odd", columns=["job"], evidence_id=run.id)
    assert cleaning.reads_outcome(found.id)
    looks = cleaning.record.count(Look)
    own = {"kind": "reasoning", "said": "no more than 50"}
    ranged = add_range_check(cleaning, column="y", low=0, high=50, source=own,
                             evidence=[run.id], reason="Above the range.")  # fmt: skip
    assert ranged.reads_outcome and cleaning.record.count(Look) == looks + 1
