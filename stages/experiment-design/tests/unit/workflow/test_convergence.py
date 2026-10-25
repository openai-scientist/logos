from logos_experiment_design.contracts import AgentOutput, Finding
from logos_experiment_design.workflow.convergence import due_later, severity_adjustments


def _finding(id, severity="MAJOR", anchor="", **extra):
    return Finding(
        id=id, severity=severity, issue="Issue " + id, consequence="c", suggestion="s",
        anchor=anchor, **extra,
    )  # fmt: skip


def _output(*findings):
    return AgentOutput(markdown="m", findings=list(findings))


def test_later_findings_never_block():
    out = _output(_finding("F1", due="later"), _finding("F2"))
    due_later(out)
    assert out.findings[0].severity == "MINOR"
    assert out.findings[0].issue == "[for execution] Issue F1"
    assert out.findings[1].severity == "MAJOR"


def test_severity_adjustments_lists_each_demotion():
    out = _output(_finding("F1", due="later"), _finding("F2"))
    due_later(out)
    text = severity_adjustments(out)
    assert "## Severity adjustments" in text and "F1: MAJOR → MINOR [for execution]" in text
    assert "F2" not in text
    assert severity_adjustments(_output(_finding("F3"))) == ""


def test_design_flaws_are_not_deferred_to_execution():
    out = _output(
        _finding("F1", due="later", category="leakage"),
        _finding("F2", due="later", category="control"),
        _finding("F3", due="later", category="baseline"),
        _finding("F4", severity="MINOR", due="later", category="statistics"),
    )
    due_later(out)
    assert [f.severity for f in out.findings] == ["MAJOR", "MAJOR", "MAJOR", "MINOR"]
    assert out.findings[0].issue == "Issue F1"
    # A finding that was MINOR already is not listed as a demotion.
    assert out.findings[3].issue == "Issue F4"
    assert severity_adjustments(out) == ""


def test_due_later_cannot_remove_an_evidence_or_decision_rule_finding():
    out = _output(
        _finding("F1", due="later", category="evidence"),
        _finding("F2", due="later", category="other", anchor="Decision rule for H1"),
        _finding("F3", due="later", category="other"),
    )
    due_later(out)
    assert [f.severity for f in out.findings] == ["MAJOR", "MAJOR", "MINOR"]


def test_needs_evidence_cannot_remove_an_integrity_major_from_the_fix_loop():
    from logos_experiment_design.workflow.convergence import keep_in_fix_loop

    out = _output(
        _finding("F1", kind="needs_evidence", category="leakage"),
        _finding("F2", kind="needs_evidence", category="baseline"),
        _finding("F3", kind="needs_evidence", category="control"),
        _finding("F4", kind="needs_evidence", category="evidence"),
        _finding("F5", kind="needs_evidence", category="statistics", anchor="Decision rules"),
        _finding("F6", kind="needs_evidence", category="statistics"),
        _finding("F7", "MINOR", kind="needs_evidence", category="control"),
    )
    keep_in_fix_loop(out)
    assert [f.kind for f in out.findings] == ["fix"] * 5 + ["needs_evidence"] * 2


def test_enforce_evidence_keeps_findings_records_unknown_refs_and_marks_unsupported_majors():
    from logos_experiment_design.workflow.convergence import enforce_evidence

    out = _output(
        _finding("F1", category="statistics", evidence_refs=["source:" + "a" * 32]),
        _finding("F2", category="statistics", evidence_refs=["source:ok", "source:" + "b" * 32]),
        _finding("F3", category="statistics"),
        _finding("F4", category="control"),
        _finding("F5", "MINOR", category="statistics"),
    )
    records = enforce_evidence(out, {"source:ok"}, require_ref=True)
    f1, f2, f3, f4, f5 = out.findings
    assert (f1.evidence_refs, f1.kind) == ([], "needs_evidence")
    assert f1.issue.startswith("[evidence refs not accepted: source:aaaaaaaaaaa")
    assert (f2.evidence_refs, f2.kind) == (["source:ok"], "fix")
    assert f3.kind == "needs_evidence"
    assert f4.kind == "fix" and f5.kind == "fix"
    assert [r["finding"] for r in records] == ["F1", "F2", "F3"]
    assert records[0]["unknown_refs"] == ["source:" + "a" * 32]
    # Without the requirement only a finding that cited an unknown ref is marked.
    other = _output(_finding("F1", category="statistics"))
    assert enforce_evidence(other, set(), require_ref=False) == []
    assert other.findings[0].kind == "fix"
