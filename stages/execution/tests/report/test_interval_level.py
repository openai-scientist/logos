"""Every confidence interval of the student report and the results file is printed with its level,
and a verdict decided at another level than the intervals says so."""

from __future__ import annotations

import re

import pytest
from logos_analysis.registry.core import CI_LEVEL

from logos_execution.report.judge import judge
from logos_execution.report.render import results_md, verdict_level_note
from logos_execution.report.student import student_report_md
from tests.report import scenario
from tests.report import support as s

NUMBER = r"-?\d[\d.]*(?:e[-+]?\d+)?"
#: A pair of numbers in brackets: the way every interval of a report is written.
INTERVAL = re.compile(rf"\[\s*{NUMBER},\s*{NUMBER}\s*\]")
#: The level of an interval: before it (``95% CI [a, b]``) or after it (``[a, b] (95% CI)``).
LEVEL_BEFORE = re.compile(r"\d+% (?:CI|interval) $")
LEVEL_AFTER = re.compile(r"^ \(\d+% CI\)")
LEVEL_TEXT = re.compile(r" \(\d+% CI\)|\d+% CI (?=\[)")


def unlabelled(text: str) -> list[str]:
    """The lines that print an interval with no level. A table row takes its level from the header
    of its table; any other line carries it beside the interval."""
    found = []
    header = ""
    for line in text.splitlines():
        if line.startswith("|"):
            if not header:
                header = line
            if INTERVAL.search(line) and not re.search(r"\d+% (?:CI|interval)", header):
                found.append(line)
            continue
        header = ""
        for match in INTERVAL.finditer(line):
            before, after = line[: match.start()], line[match.end() :]
            if not (LEVEL_BEFORE.search(before) or LEVEL_AFTER.match(after)):
                found.append(line)
                break
    return found


def rendered():
    bundle, parts = scenario.bundle()
    results = results_md(bundle, parts["plan"], s.snapshot().split, s.lock())
    student = student_report_md(bundle, parts["plan"], [])
    return results, student


def test_every_interval_of_the_results_file_and_the_student_report_has_its_level():
    results, student = rendered()
    assert INTERVAL.search(results) and INTERVAL.search(student)
    assert unlabelled(results) == []
    assert unlabelled(student) == []
    assert f"{CI_LEVEL:.0%} interval" in student and f"{CI_LEVEL:.0%} interval" in results


def test_an_interval_printed_without_its_level_is_caught():
    results, student = rendered()
    for text in (results, student):
        assert unlabelled(text) == []
        bare = re.sub(r"\d+% (?:CI|interval)", "interval", LEVEL_TEXT.sub("", text))
        assert unlabelled(bare), "a report whose levels are all removed must be caught"
    # a line that prints its interval with no level, in a text and beside one that has it
    assert unlabelled("The estimate is 0.8 with interval [0.6, 1].") != []
    assert unlabelled("The estimate is 0.8 with interval [0.6, 1] (95% CI).") == []
    # a table whose header names no level leaves its rows unlabelled
    table = "\n".join(
        ["| Program | Estimate | Interval |", "| --- | --- | --- |", "| H1-main | 0.8 | [0.6, 1] |"]
    )
    assert unlabelled(table) == ["| H1-main | 0.8 | [0.6, 1] |"]


def holm_family():
    """The fixture's family of three, with a second hypothesis whose p value is below alpha before
    the Holm adjustment and above it after."""
    parts = scenario.parts()
    results = {
        **parts["results"],
        "H2-main": s.result("H2-main", "H2", s.estimate(0.1, 0.06, 0.14, 0.03)),
        "H3-main": s.result("H3-main", "H3", s.estimate(0.9, 0.6, 1.2, 0.04)),
    }
    mains = judge(parts["plan"], results)
    ids = {v["experiment_id"] for v in mains}
    verdicts = [*mains, *[v for v in parts["verdicts"] if v["experiment_id"] not in ids]]
    bundle, _ = scenario.bundle(verdicts=verdicts, results=results)
    return bundle, parts["plan"], {v["hypothesis_id"]: v for v in mains}


def test_a_verdict_in_a_family_of_three_reads_the_adjusted_p_and_says_so():
    bundle, plan, verdicts = holm_family()
    h2 = verdicts["H2"]
    # the p value alone is under alpha; the Holm adjustment over the family puts it above
    assert h2["p"] == pytest.approx(0.03) and h2["p_adjusted"] == pytest.approx(0.06)
    assert h2["p"] < h2["alpha"] <= h2["p_adjusted"]
    assert h2["verdict"] != "supported"
    assert h2["reason"].startswith("Holm across the family of 3 hypotheses")
    note = verdict_level_note(h2)
    assert note is not None
    assert "alpha 0.05" in note and "0.06" in note and "0.03" in note
    results = results_md(bundle, plan, s.snapshot().split, s.lock())
    assert f"- Verdict level: {note}" in results
    student = student_report_md(bundle, plan, [])
    assert note in student


def test_a_verdict_at_the_level_of_the_intervals_with_no_adjustment_says_nothing_more():
    plain = {"alpha": 0.05, "p": 0.01, "p_adjusted": 0.01}
    assert verdict_level_note(plain) is None
    assert verdict_level_note({**plain, "alpha": 0.01}) is not None
    assert verdict_level_note({**plain, "p_adjusted": 0.03}) is not None
    assert verdict_level_note({**plain, "p": None, "p_adjusted": None}) is None
