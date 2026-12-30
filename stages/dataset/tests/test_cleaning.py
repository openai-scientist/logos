"""Phases 5 and 7 on tables with known truths: the preview counts what a step changes on the
exploration rows, two reasonable answers to one finding are two versions that compare in four
answers, every act is in the study record based on what it came from, a clean version is rebuilt
in a new process, and verify gives its label with the limitations counted."""

import re

import numpy as np
import pandas as pd
import pytest

from logos_data.objects import (
    DatasetVersion,
    Verification,
)
from logos_data.params import SUITE_VERSION
from logos_data.record import MemoryRecord
from logos_dataset.cleaning import Cleaning
from logos_dataset.coverage import unchecked
from logos_dataset.layers import frame_sha256
from logos_dataset.study import check
from logos_dataset.verify import INFORMATIONAL, verify
from tests.bank_like import checked_bank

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


def test_the_preview_counts_rows_cells_and_findings_on_the_exploration_rows(tmp_path, monkeypatch):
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
    # where the emptied code sits is read without running the checks
    with monkeypatch.context() as m:
        m.setattr("logos_dataset.suite.run", None)
        where = cleaning.code_rows(step.id)
    seen = cleaning.preview(step.id)
    assert where == seen["code_rows"]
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
    assert seen["findings"]["new"] == []
    after = seen["distributions"]["a"]["after"]
    before = seen["distributions"]["a"]["before"]
    assert after["mean"] == pytest.approx(before["mean"] * 1000, rel=1e-6)
    # no row leaves: only counts and summaries
    assert "rows" not in seen and all(isinstance(v, int) for v in seen["cells_by_column"].values())


@pytest.mark.as_in_production
def test_a_clean_version_is_rebuilt_in_a_new_process(tmp_path):
    record, version = checked_bank(tmp_path)
    cleaning = Cleaning(record, version)
    _sample_steps(cleaning)
    head = cleaning.head()
    assert frame_sha256(cleaning.tier2(head)) == head.tier2_sha256
    result = verify(cleaning, head)
    rebuild = next(c for c in result.conditions if c["name"] == "rebuild")
    assert rebuild["holds"] and rebuild["rebuilt_sha256"] == head.tier2_sha256


def test_a_recipe_changed_by_one_byte_is_reported(tmp_path):
    record, version = checked_bank(tmp_path)
    cleaning = Cleaning(record, version)
    _sample_steps(cleaning)
    head = cleaning.head()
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
    # the step on "unknown" answers its finding in education too
    open_findings = [f for f in open_findings if f.columns != ["education"]]
    kept, left = open_findings[:-2], open_findings[-2:]
    for f in kept:
        cleaning.classify(f.id, "signal", "kept and flagged", "ana")
    result, match = _limits_and_label(cleaning, head)
    gaps = unchecked(cleaning.coverage())
    assert result.clean
    assert match.group(1) == str(head.number) and match.group(2) == SUITE_VERSION
    assert int(match.group(3)) == len(left) + len(gaps)
    assert {x["id"] for x in result.limitations if x["kind"] == "finding"} == {f.id for f in left}
    assert result in list(record.items(Verification))
    for name in ("findings", "steps", "rebuild", "rerun"):  # coverage gaps are limitations
        assert next(c for c in result.conditions if c["name"] == name)["holds"], name


def test_a_finding_no_check_confirms_closes_once_it_is_kept_with_its_reason(tmp_path):
    # a live study sorted its rows by time and said that answered two gaps: keeping the gaps as a
    # limitation, three times, never closed the verification
    record, version = checked_bank(tmp_path)
    cleaning = Cleaning(record, version)
    seen = cleaning.add_finding(
        name="order", kind="order", columns=["age"],
        evidence_id=_finding(cleaning, "end_code", "pdays"),
    )  # fmt: skip
    step = cleaning.propose(
        "normalize_text", ["job"], reason="claims it", by="ana", findings=[seen.id]
    )
    cleaning.approve(step.id, "binh")

    def treated():
        result = verify(cleaning, cleaning.head())
        return next(c for c in result.conditions if c["name"] == "findings")

    assert treated()["not_rechecked"] == [seen.id]
    # keeping what it cites decides nothing about it
    cleaning.keep_as_is(_finding(cleaning, "end_code", "pdays"), "a real code", "ana")
    assert treated()["not_rechecked"] == [seen.id]
    cleaning.keep_as_is(seen.id, "the order cannot be known", "ana")
    result = verify(cleaning, cleaning.head())
    assert treated()["not_rechecked"] == []
    # closed, and whoever takes the table is told that nothing confirmed it
    (told,) = [x for x in result.limitations if x.get("id") == seen.id]
    assert told["note"] == "not checked again"
    # judged again after that, the old word no longer closes it
    again = cleaning.classify(seen.id, "error", "the source says it is wrong", "ana")
    assert treated()["not_rechecked"] == [again.id]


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
