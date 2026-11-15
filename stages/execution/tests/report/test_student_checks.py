"""The student report has one line for each of three checks of each result: the second computation
of the estimate, the negative control and the E-value. A line states numbers and states that code
recorded; it explains nothing."""

import copy

from logos_execution.report.student import check_lines, student_report_md
from tests.report import scenario


def section(text: str, hid: str) -> str:
    body = text.split("## Checks on each result", 1)[1].split("## Decision timeline", 1)[0]
    return body.split(f"**{hid}**", 1)[1].split("**H", 1)[0]


def with_second_path(bundle, found):
    results = copy.deepcopy(bundle.confirmatory_results)
    for result in results:
        result["second_path"] = found
    return bundle.model_copy(update={"confirmatory_results": results})


def line_of(bundle, plan, label: str) -> str:
    text = "\n".join(check_lines(bundle, plan))
    return next(x for x in section(text, "H1").splitlines() if x.startswith(f"- {label}:"))


def test_each_result_has_one_line_for_each_of_the_three_checks():
    bundle, parts = scenario.bundle()
    text = student_report_md(bundle, parts["plan"], [])
    h1 = section(text, "H1")
    assert h1.count("- Second computation:") == 1
    assert h1.count("- Negative control:") == 1
    assert h1.count("- E-value for unmeasured confounding:") == 1
    assert "flagged as associated with the exposure: no" in h1
    assert "for the interval limit nearest zero; contrast:" in h1


def test_the_second_computation_line_states_the_status_and_the_two_numbers():
    bundle, parts = scenario.bundle()
    plan = parts["plan"]
    stored = copy.deepcopy(bundle.confirmatory_results)
    for result in stored:
        result.pop("second_path", None)
    assert line_of(
        bundle.model_copy(update={"confirmatory_results": stored}), plan, "Second computation"
    ).endswith("not run for this result.")
    fields = [
        {"field": "value", "published": 0.5, "recomputed": 0.5, "status": "match"},
        {"field": "p_value", "published": 0.01, "recomputed": 0.02, "status": "mismatch"},
    ]
    equal = line_of(
        with_second_path(bundle, {"status": "equal", "fields": fields[:1]}),
        plan,
        "Second computation",
    )
    assert "equal on all 1 compared fields" in equal
    differs = line_of(
        with_second_path(bundle, {"status": "differs", "fields": fields, "reason": "x"}),
        plan,
        "Second computation",
    )
    assert "p_value: first computation 0.01, second computation 0.02" in differs
    assert "value: first" not in differs.replace("p_value: first", "")
    unproven = line_of(
        with_second_path(
            bundle, {"status": "unproven", "reason": "the family kruskal is not covered"}
        ),
        plan,
        "Second computation",
    )
    assert "not run (the family kruskal is not covered)" in unproven


def test_a_gap_in_the_evalue_is_a_line_with_its_reason():
    bundle, parts = scenario.bundle(
        evalues={"H1": {"gap": "no E-value is given for the kruskal family"}, "H2": None}
    )
    line = line_of(bundle, parts["plan"], "E-value for unmeasured confounding")
    assert "not computed (no E-value is given for the kruskal family)" in line


def test_a_line_adds_no_reading_of_its_numbers():
    bundle, parts = scenario.bundle()
    lines = "\n".join(check_lines(bundle, parts["plan"])).lower()
    for reading in ("certainty", "lowers", "explain", "rests on", "means", "robust"):
        assert reading not in lines
    # the matcher finds a word that is present
    assert "robust" in (lines + " robust")


def summary_of(text: str) -> str:
    return (
        text.split("## Summary of findings", 1)[1]
        .split("## Computed once", 1)[0]
        .split("## Checks on each result", 1)[0]
    )


def test_a_result_computed_once_is_listed_under_its_own_heading_not_with_the_confirmed():
    bundle, parts = scenario.bundle()
    plan = parts["plan"]
    first = bundle.confirmatory_results[0]
    once = copy.deepcopy(bundle.confirmatory_results)
    for result in once:
        if result["experiment_id"] == first["experiment_id"]:
            result["second_path"] = {"status": "unproven", "reason": "no file was sent"}
    text = student_report_md(bundle.model_copy(update={"confirmatory_results": once}), plan, [])
    hid = first["hypothesis_id"]
    heading = text.split("## Computed once", 1)[1].split("## Checks on each result", 1)[0]
    assert f"| {hid} |" in heading and "none of them is a confirmed result" in heading
    assert f"| {hid} |" not in summary_of(text)
    other = next(r["hypothesis_id"] for r in once if r["hypothesis_id"] != hid)
    assert f"| {other} |" in summary_of(text) and f"| {other} |" not in heading
    # positive control: with the second computation equal, nothing is computed once
    equal = student_report_md(with_second_path(bundle, {"status": "equal", "fields": []}), plan, [])
    assert "## Computed once" not in equal and f"| {hid} |" in summary_of(equal)
