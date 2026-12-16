"""Phases 5 and 7 on tables with known truths: the preview counts what a step changes on the
exploration rows, two reasonable answers to one finding are two versions that compare in four
answers, every act is in the study record based on what it came from, a clean version is rebuilt
in a new process, and verify gives its label with the limitations counted."""

import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from logos_data.objects import (
    CleanVersion,
    Constraint,
    DatasetVersion,
    Finding,
    Step,
    Verification,
)
from logos_data.record import MemoryRecord
from logos_dataset.cleaning import Cleaning, CleaningError
from logos_dataset.coverage import unchecked
from logos_dataset.layers import frame_sha256
from logos_dataset.study import check
from logos_dataset.verify import INFORMATIONAL, verify
from tests.bank_like import bank_like, checked_bank

LABEL = re.compile(
    r"^Clean v(\d+) by checks (\S+), (\d+) limitations left; changed: \d+ rows dropped, "
    r"\d+ cells changed, \d+ columns dropped by \d+ steps$"
)


def _finding(cleaning, kind, column):
    return next(f.id for f in cleaning.findings() if f.kind == kind and f.columns[0] == column)


def _sample_steps(cleaning):
    """The steps of the spike's journey on Bank: unknown and 999 to missing, copies dropped."""
    for kind, columns, params, finding in (
        (
            "to_missing",
            ["job", "education"],
            {"values": ["unknown"], "reason": "not_applicable"},
            ("missing_word", "job"),
        ),
        (
            "to_missing",
            ["pdays"],
            {"values": [999], "reason": "not_applicable"},
            ("end_code", "pdays"),
        ),
        ("drop_duplicates", None, None, ("exact_duplicates", "age")),
    ):
        step = cleaning.propose(
            kind,
            columns,
            params,
            reason=f"{kind} for {finding[0]}",
            by="ana",
            findings=[_finding(cleaning, *finding)],
        )
        assert cleaning.approve(step.id, "binh", "checked the codebook").step.state == "approved"


def test_the_preview_counts_rows_cells_and_findings_on_the_exploration_rows(tmp_path):
    n = 500
    rng = np.random.default_rng(1)
    city = rng.choice(["hanoi", "hue", "danang"], n).astype(object)
    planted = np.arange(0, n, 25)  # 20 rows, the last of them in the sealed tail
    city[planted] = "unknown"
    frame = pd.DataFrame(
        {
            "city": city,
            "a": rng.uniform(0, 10, n).round(3),
            "b": rng.uniform(0, 5, n).round(3),
            "y": rng.choice(["no", "yes"], n),
        }
    )
    path = tmp_path / "t.csv"
    frame.to_csv(path, index=False)
    record = MemoryRecord()
    check(path, record, outcome="y", seal_text="tail_by_order:0.2")
    cleaning = Cleaning(record, next(iter(record.items(DatasetVersion))))
    explored = n - int(round(n * 0.2))

    step = cleaning.propose(
        "to_missing",
        ["city"],
        {"values": ["unknown"], "reason": "not_applicable"},
        reason="r",
        by="ana",
    )
    seen = cleaning.preview(step.id)
    in_part = int((planted < explored).sum())
    assert seen["part"] == "exploration"
    assert (seen["rows_before"], seen["rows_after"], seen["rows_dropped"]) == (
        explored,
        explored,
        0,
    )
    assert (seen["rows_changed"], seen["cells_changed"], seen["cells_to_missing"]) == (
        in_part,
        in_part,
        in_part,
    )
    assert seen["cells_by_column"] == {"city": in_part}
    assert not seen["outcome_touched"]
    gone = {(f["check"], f["kind"], tuple(f["columns"])) for f in seen["findings"]["gone"]}
    assert gone == {("missing_words", "missing_word", ("city",))}
    assert seen["findings"]["new"] == []
    assert seen["distributions"]["city"]["before"]["missing"] == 0
    assert seen["distributions"]["city"]["after"]["missing"] == in_part
    # the approval card measures it again on the same rows: kept, not measured twice
    measured = []
    cleaning._preview = lambda s: measured.append(s) or {}  # type: ignore[method-assign]
    assert cleaning.preview(step.id)["cells_by_column"] == {"city": in_part} and not measured
    del cleaning._preview

    units = cleaning.propose("convert_units", ["a"], {"factor": 1000}, reason="r", by="ana")
    seen = cleaning.preview(units.id)
    assert (seen["rows_changed"], seen["cells_changed"]) == (explored, explored)
    new = {(f["check"], f["kind"], tuple(f["columns"])) for f in seen["findings"]["new"]}
    assert new == {("scale_spread", "scale_spread", ("a", "b"))}
    after = seen["distributions"]["a"]["after"]
    before = seen["distributions"]["a"]["before"]
    assert after["mean"] == pytest.approx(before["mean"] * 1000, rel=1e-6)
    # no row leaves: only counts and summaries
    assert "rows" not in seen and all(isinstance(v, int) for v in seen["cells_by_column"].values())


def test_two_answers_to_999_are_two_versions_that_compare_in_four_answers(tmp_path):
    record, version = checked_bank(tmp_path)
    cleaning = Cleaning(record, version)
    nines = _finding(cleaning, "end_code", "pdays")
    unknown = cleaning.propose(
        "to_missing",
        ["job"],
        {"values": ["unknown"], "reason": "not_applicable"},
        reason="unknown is missing",
        by="ana",
    )
    cleaning.approve(unknown.id, "binh")
    shared = cleaning.step_dicts()
    missing = cleaning.propose(
        "to_missing",
        ["pdays"],
        {"values": [999], "reason": "not_applicable"},
        reason="999 is a missing number of days",
        by="ana",
        findings=[nines],
    )
    cleaning.approve(missing.id, "binh", "the codebook says unknown")
    a = cleaning.head()
    # the other answer: a revision with the shared step and the flag instead
    other = Cleaning(record, version, steps=shared)
    flagged = other.propose(
        "flag_value",
        ["pdays"],
        {"value": 999, "flag": "never_contacted"},
        reason="999 means the client was never contacted",
        by="ana",
        findings=[nines],
    )
    other.approve(flagged.id, "chi", "the bank's note says never contacted")
    b = other.head()
    assert a.id != b.id and a.recipe_sha256 != b.recipe_sha256
    assert [e["kind"] for e in b.recipe] == ["to_missing", "flag_value"]  # shared first

    # read where both answers are known (the Working Revision keeps the steps taken out)
    both = Cleaning(record, version, steps=[*cleaning.step_dicts(), other.step_dicts()[-1]])
    answer = both.compare(a.id, b.id)
    assert answer["steps"] == {
        "a": ['to_missing(pdays; {"reason": "not_applicable", "values": [999]})'],
        "b": ['flag_value(pdays; {"flag": "never_contacted", "value": 999})'],
    }
    assert answer["impact"]["columns_added"] == ["never_contacted"]
    assert answer["impact"]["cells_changed"] == 0  # both make 999 missing in pdays
    assert {w["reason"] for w in answer["why"]} == {
        "999 is a missing number of days",
        "999 means the client was never contacted",
    }
    assert all(w["findings"][0]["id"] == nines for w in answer["why"])
    assert {(w["side"], w["reviewer"]) for w in answer["who"]} == {("a", "binh"), ("b", "chi")}
    text = answer["text"]
    assert len(text) == 4
    assert [line.split(":")[0] for line in text] == [
        "Steps that differ",
        "Effect",
        "Why",
        "Who approved",
    ]
    assert "never_contacted" in text[1]
    assert "approved by chi" in text[3] and "approved by binh" in text[3]


def test_every_step_is_kept_by_the_working_revision_with_what_it_came_from(tmp_path):
    record, version = checked_bank(tmp_path)
    cleaning = Cleaning(record, version)
    _sample_steps(cleaning)
    cleaning.propose("fill_mean", ["pdays"], reason="r", by="ana")  # learns: in the fold
    no = cleaning.propose("clip", ["duration"], {"upper": 3000}, reason="r", by="ana")
    cleaning.reject(no.id, "binh", "no reason to cap")
    cleaning.propose("clip", ["campaign"], {"upper": 30}, reason="r", by="ana")  # waits

    # the core stores no step: the steps it computed go to the Working Revision
    assert not any(isinstance(i, Step) for i in record.items())
    steps = cleaning.steps()
    by_id = {s.id: s for s in steps}
    assert len(by_id) == len(steps)  # a review changes the step in its place
    for s in steps:
        if s.state not in ("proposed", "in_fold"):
            assert s.reviewer == "binh"
    assert {s.state for s in steps} == {"proposed", "approved", "rejected", "in_fold"}
    assert any(s.state == "rejected" and s.review_reason == "no reason to cap" for s in steps)
    (learn,) = [c for c in record.items(Constraint) if c.kind == "learn_in_fold"]
    assert by_id[learn.based_on[0]].kind == "fill_mean"
    versions = list(record.items(CleanVersion))
    head = cleaning.head()
    assert all(by_id[e["step"]].state == "approved" for e in head.recipe)
    assert [e["step"] for e in head.recipe] == [s.id for s in steps if s.state == "approved"]
    assert all(v.dataset_version == version.id for v in versions)
    # the steps as the Working Revision keeps them read back the same
    again = Cleaning(record, version, steps=cleaning.step_dicts())
    assert again.steps() == steps and again.head().id == head.id


def test_findings_are_classified_or_rejected_with_evidence_and_stay_readable(tmp_path):
    record, version = checked_bank(tmp_path)
    cleaning = Cleaning(record, version)
    zeros = _finding(cleaning, "zero_inflation", "previous")
    with pytest.raises(CleaningError, match="no evidence"):
        cleaning.reject_finding(zeros, "evidence-missing", "zeros are real", "agent")
    evidence = cleaning.add_evidence(
        "(df.previous == 0).eq(df.pdays == 999).mean()", {"agreement": 1.0}, "agent"
    )
    rejected = cleaning.reject_finding(zeros, evidence.id, "0 means no earlier contact", "agent")
    assert rejected.source == "rejected" and evidence.id in rejected.based_on
    assert zeros in rejected.based_on
    original = next(f for f in record.items(Finding) if f.id == zeros)
    assert original.source == "library"  # still readable as it was
    assert rejected in cleaning.findings()
    signal = cleaning.classify(_finding(cleaning, "drift", "euribor3m"), "signal", "time", "ana")
    assert signal.status == "signal" and signal.version == 2
    added = cleaning.add_finding(
        name="post_call", kind="post_event", columns=["duration"], evidence_id=evidence.id
    )
    assert added.source == "agent" and evidence.id in added.based_on


def test_a_clean_version_is_rebuilt_in_a_new_process_and_a_changed_byte_is_reported(tmp_path):
    record, version = checked_bank(tmp_path)
    cleaning = Cleaning(record, version)
    _sample_steps(cleaning)
    head = cleaning.head()
    assert frame_sha256(cleaning.tier2(head)) == head.tier2_sha256
    result = verify(cleaning, head)
    rebuild = next(c for c in result.conditions if c["name"] == "rebuild")
    assert rebuild["holds"] and rebuild["rebuilt_sha256"] == head.tier2_sha256

    recipe = [dict(e, params=dict(e["params"])) for e in head.recipe]
    recipe[1]["params"] = {"values": [998], "reason": "not_applicable"}  # one byte: 999 becomes 998
    tampered = head.model_copy(update={"recipe": recipe})
    result = verify(cleaning, tampered)
    rebuild = next(c for c in result.conditions if c["name"] == "rebuild")
    assert not rebuild["holds"] and not rebuild["recipe_matches"]
    assert rebuild["rebuilt_sha256"] != head.tier2_sha256
    assert not result.clean and "rebuild" in result.label and result.label.startswith("Not clean")


def _limits_and_label(cleaning, head):
    result = verify(cleaning, head)
    match = LABEL.match(result.label)
    assert match, result.label
    return result, match


def test_verify_on_bank_gives_its_label_with_unknown_findings_and_unchecked_kinds(tmp_path):
    record, version = checked_bank(tmp_path)
    cleaning = Cleaning(record, version)
    _sample_steps(cleaning)
    head = cleaning.head()
    fixed = {
        f for e in head.recipe for s in cleaning.steps() if s.id == e["step"] for f in s.findings
    }
    open_findings = [
        f
        for f in cleaning.findings()
        if f.kind not in ("clear", "skipped", *INFORMATIONAL) and f.id not in fixed
    ]
    kept, left = open_findings[:-2], open_findings[-2:]
    for f in kept:
        cleaning.classify(f.id, "signal", "kept and flagged", "ana")
    result, match = _limits_and_label(cleaning, head)
    gaps = unchecked(cleaning.coverage())
    assert result.clean
    assert match.group(1) == str(head.number) and match.group(2) == "1.1"
    assert int(match.group(3)) == len(left) + len(gaps)
    assert {x["id"] for x in result.limitations if x["kind"] == "finding"} == {f.id for f in left}
    assert result in list(record.items(Verification))
    for name in ("findings", "steps", "rebuild", "rerun"):  # coverage gaps are limitations
        assert next(c for c in result.conditions if c["name"] == name)["holds"], name


def test_an_error_no_step_fixes_keeps_the_version_unclean(tmp_path):
    record, version = checked_bank(tmp_path)
    cleaning = Cleaning(record, version)
    cleaning.classify(_finding(cleaning, "missing_word", "job"), "error", "a code", "ana")
    result = verify(cleaning, cleaning.head())
    assert not result.clean and "findings" in result.label


def test_a_step_that_learns_from_the_data_stays_out_of_the_clean_version(tmp_path):
    record, version = checked_bank(tmp_path)
    cleaning = Cleaning(record, version)
    _sample_steps(cleaning)
    fill = cleaning.propose("fill_mean", ["pdays"], reason="fill the gaps", by="ana")
    assert fill.state == "in_fold"
    head = cleaning.head()
    assert "fill_mean" not in [e["kind"] for e in head.recipe]
    first = verify(cleaning, head)
    (rerun,) = [c for c in first.conditions if c["name"] == "rerun"]
    for new in rerun["new_unhandled"]:
        cleaning.classify(new["id"], "signal", "a consequence of the recipe, kept", "ana")
    result = verify(cleaning, head)
    assert result.clean, result.label
    assert LABEL.match(result.label) and "learns from the data" not in result.label
    (steps,) = [c for c in result.conditions if c["name"] == "steps"]
    assert steps["holds"] and "learning" not in steps


@pytest.mark.slow
@pytest.mark.skipif(not os.environ.get("LOGOS_BANK_CSV"), reason="set LOGOS_BANK_CSV to bank.csv")
def test_verify_on_the_real_bank_file(tmp_path):
    source = Path(os.environ["LOGOS_BANK_CSV"])
    record, version = checked_bank(tmp_path, pd.read_csv(source), name="bank-additional-full.csv")
    cleaning = Cleaning(record, version)
    for kind, columns, params in (
        (
            "to_missing",
            ["job", "marital", "education", "default", "housing", "loan"],
            {"values": ["unknown"], "reason": "not_applicable"},
        ),
        ("to_missing", ["pdays"], {"values": [999], "reason": "not_applicable"}),
        ("drop_duplicates", None, None),
    ):
        step = cleaning.propose(kind, columns, params, reason="journey", by="ana")
        cleaning.approve(step.id, "binh")
    first = verify(cleaning, cleaning.head())
    # layer 2 shows what layer 1 hid (pdays drifts once 999 is gone): each new finding is read
    # and classified, then the version is verified again
    (rerun,) = [c for c in first.conditions if c["name"] == "rerun"]
    for new in rerun["new_unhandled"]:
        cleaning.classify(new["id"], "signal", "a consequence of the recipe, kept", "ana")
    _limits_and_label(cleaning, cleaning.head())


def test_the_bank_like_table_holds_its_truths():
    frame = bank_like()
    assert (frame["pdays"] == 999).mean() > 0.8 and (frame["job"] == "unknown").sum() >= 20


def test_a_step_that_claims_a_finding_it_leaves_in_place_does_not_fix_it(tmp_path):
    record, version = checked_bank(tmp_path)
    cleaning = Cleaning(record, version)
    nines = _finding(cleaning, "end_code", "pdays")
    step = cleaning.propose(
        "normalize_text", ["pdays"], reason="claims the 999", by="ana", findings=[nines]
    )
    cleaning.approve(step.id, "binh")
    result = verify(cleaning, cleaning.head())
    # 999 is still in layer 2: the claim of the step fixes nothing, and the rerun sees it
    assert not result.clean and not result.label.startswith("Clean"), result.label
    (treated,) = [c for c in result.conditions if c["name"] == "findings"]
    assert treated["fixed"] == 0
    (rerun,) = [c for c in result.conditions if c["name"] == "rerun"]
    assert not rerun["holds"]
    assert any(
        x["kind"] == "end_code" and x["columns"] == ["pdays"] for x in rerun["new_unhandled"]
    )


def test_a_learning_step_no_one_approves_into_layer_2(tmp_path):
    record, version = checked_bank(tmp_path)
    cleaning = Cleaning(record, version)
    nines = cleaning.propose(
        "to_missing", ["pdays"], {"values": [999], "reason": "not_applicable"}, reason="r", by="ana"
    )
    cleaning.approve(nines.id, "binh")
    fill = cleaning.propose("fill_mean", ["pdays"], reason="fill the gaps", by="agent:assistant")
    for reviewer in ("agent:assistant", "binh"):
        with pytest.raises(CleaningError, match="in_fold"):
            cleaning.approve(fill.id, reviewer, "approve it")
    assert fill.id not in [e["step"] for e in cleaning.head().recipe]
    result = verify(cleaning, cleaning.head())
    (steps,) = [c for c in result.conditions if c["name"] == "steps"]
    assert steps["holds"] and steps["failing"] == []


@pytest.mark.parametrize("source", ["wrong_labels", "agent"])
def test_a_finding_the_rerun_cannot_see_is_not_fixed_by_a_step_that_claims_it(tmp_path, source):
    record, version = checked_bank(tmp_path)
    cleaning = Cleaning(record, version)
    if source == "wrong_labels":
        claimed = cleaning.find_label_issues().finding
    else:
        evidence = cleaning.add_evidence("df.duration.max()", {"max": 1}, "agent")
        claimed = cleaning.add_finding(
            name="post_call", kind="post_event", columns=["duration"], evidence_id=evidence.id
        )
    step = cleaning.propose(
        "normalize_text", ["job"], reason="claims it", by="ana", findings=[claimed.id]
    )
    # proposed after the label check read the outcome: its review says why
    cleaning.approve(step.id, "binh", "the text is normalised whatever the labels say")
    result = verify(cleaning, cleaning.head())
    (treated,) = [c for c in result.conditions if c["name"] == "findings"]
    assert treated["fixed"] == 0
    assert treated["not_rechecked"] == [claimed.id] and not treated["holds"]
    (limit,) = [x for x in result.limitations if x.get("id") == claimed.id]
    assert limit["note"] == "not checked again"
    assert not result.clean and not result.label.startswith("Clean"), result.label


def test_a_check_that_says_nothing_once_its_finding_is_answered_fixed_it(tmp_path):
    """These checks name only the columns they find something on: the rerun's silence on a column a
    step changed for the finding is its answer."""
    rng = np.random.default_rng(4)
    frame = pd.DataFrame({"dose": rng.normal(50, 5, 400).round(2), "x": rng.normal(size=400)})
    frame.loc[[3, 90, 200], "dose"] = -9999.0
    path = tmp_path / "doses.csv"
    frame.to_csv(path, index=False)
    record = MemoryRecord()
    check(path, record)
    (version,) = record.items(DatasetVersion)
    cleaning = Cleaning(record, version)
    far = _finding(cleaning, "extreme_values", "dose")
    step = cleaning.propose(
        "to_missing", ["dose"], {"values": [-9999], "reason": "unknown"},
        reason="the codebook says -9999 is not recorded", by="ana", findings=[far],
    )  # fmt: skip
    cleaning.approve(step.id, "binh")
    result = verify(cleaning, cleaning.head())
    (treated,) = [c for c in result.conditions if c["name"] == "findings"]
    assert far in treated["fixed_ids"] and treated["not_rechecked"] == []


@pytest.mark.parametrize("kind", ["text_case", "label_variant"])
def test_an_agent_finding_its_own_step_treats_on_its_column_counts_as_treated(tmp_path, kind):
    record, version = checked_bank(tmp_path)
    cleaning = Cleaning(record, version)
    evidence = cleaning.add_evidence("df.job.str.strip().nunique()", {"levels": 4}, "agent")
    spelled = cleaning.add_finding(
        name="job spellings", kind=kind, columns=["job"], evidence_id=evidence.id
    )
    step = cleaning.propose(
        "normalize_text", ["job"], {"case": "lower"}, reason="spellings", by="ana",
        findings=[spelled.id],
    )  # fmt: skip
    cleaning.approve(step.id, "binh")
    result = verify(cleaning, cleaning.head())
    (treated,) = [c for c in result.conditions if c["name"] == "findings"]
    assert spelled.id in treated["fixed_ids"] and spelled.id not in treated["not_rechecked"]
    if kind == "label_variant":  # a kind with a count is counted again, whoever found it
        assert treated["rechecked"][spelled.id] == 0
    else:  # no check of the library to run again: its step is the treatment
        assert spelled.id in treated["treated_by_step"]


def test_a_finding_cited_as_evidence_stays_a_finding_of_its_own(tmp_path):
    record, version = checked_bank(tmp_path)
    cleaning = Cleaning(record, version)
    sentinel = _finding(cleaning, "zero_inflation", "previous")
    added = cleaning.add_finding(
        name="no_contact", kind="sentinel", columns=["previous"], evidence_id=sentinel
    )
    shown = {f.id for f in cleaning.findings()}
    assert {sentinel, added.id} <= shown
    classified = cleaning.classify(sentinel, "signal", "0 means no earlier contact", "ana")
    shown = {f.id for f in cleaning.findings()}
    assert classified.id in shown and added.id in shown and sentinel not in shown
    assert cleaning.finding(sentinel).id == classified.id
    assert cleaning.finding(added.id).id == added.id


def test_a_step_on_a_text_column_does_not_fit_the_outlier_detectors_again(tmp_path):
    """MCD and the isolation forest read the numeric columns only: a preview of a step on a text
    column reads them for the table before and after from one fit."""
    from logos_dataset.facts import FACTS

    n = 400
    rng = np.random.default_rng(3)
    city = rng.choice(["hanoi", "hue", "unknown"], n).astype(object)
    frame = pd.DataFrame({"city": city, "a": rng.normal(size=n), "b": rng.normal(size=n),
                          "c": rng.normal(size=n), "y": rng.choice(["no", "yes"], n)})  # fmt: skip
    path = tmp_path / "t.csv"
    frame.to_csv(path, index=False)
    record = MemoryRecord()
    check(path, record, outcome="y", seal_text="tail_by_order:0.2")
    cleaning = Cleaning(record, next(iter(record.items(DatasetVersion))))
    step = cleaning.propose(
        "to_missing", ["city"], {"values": ["unknown"], "reason": "unknown"}, reason="r", by="a"
    )
    FACTS.clear()
    cleaning.preview(step.id)
    assert FACTS.computed.get("mcd") == 1 and FACTS.computed.get("isolation_forest") == 1
