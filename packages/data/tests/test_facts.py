"""The facts a data Workspace hands on carry what its analyses computed, not only what its
agent wrote up: a lead it computed but did not record as a pattern still reaches the next stage."""

from logos_data.facts import facts
from logos_data.objects import CleanVersion, DatasetVersion, Finding, Pattern, Run
from logos_data.record import MemoryRecord


def _version() -> DatasetVersion:
    return DatasetVersion(
        raw_sha256="r", source="s", reader="csv", tier1_sha256="t", environment={}, rows=9,
        columns=2,
    )  # fmt: skip


def test_the_handoff_carries_analyses_statistics_and_current_patterns_and_findings_only():
    record = MemoryRecord()
    old = DatasetVersion(
        raw_sha256="o", source="s", reader="csv", tier1_sha256="o", environment={}, rows=9,
        columns=2,
    )  # fmt: skip
    record.append(old)
    version = _version()
    record.append(version)
    mined = {"found": 2, "subgroups": [{"where": {"seg": "C"}, "rate": 0.6, "p_adjusted": 0.001}]}
    run = Run(
        command="mining.subgroups(...)", image="logos_dataset", execution_status="succeeded",
        output_status="shown", output=mined, reads_outcome=True, sequence=1,
        based_on=[version.id],
    )  # fmt: skip
    record.append(run)
    record.append(Run(
        command="before cleaning", image="logos_dataset", execution_status="succeeded",
        output_status="shown", output={"x": 1}, sequence=0, based_on=[old.id],
    ))  # fmt: skip
    record.append(Run(
        command="held back", image="logos_dataset", execution_status="succeeded",
        output_status="withheld", output=None, sequence=2, based_on=[version.id],
    ))  # fmt: skip
    first = Pattern(
        description="spend high", run=run.id, columns=["spend"], size=3, question="Why?",
        reads_outcome=True, after_outcome=False, runs=1, looks=1, proposed_by="agent",
    )  # fmt: skip
    record.append(first)
    record.append(Pattern(**{
        **first.model_dump(exclude={"id"}), "version": 2, "based_on": [first.id],
        "claim": "corrected", "challenge": "gone at equal size", "stands": "falls",
    }))  # fmt: skip
    record.append(Pattern(
        description="seg C", run=run.id, columns=["seg"], size=4, reads_outcome=True,
        after_outcome=False, runs=1, looks=1, proposed_by="agent",
    ))  # fmt: skip
    record.append(Finding(
        check="outcome_relation", check_version="1", kind="outcome_association",
        columns=["seg", "y"], statistics={"p_value": 0.0003}, part="exploration",
        reads_outcome=True, based_on=[version.id],
    ))  # fmt: skip
    record.append(Finding(  # a finding of the table before it was read again: not handed on
        check="missing_values", check_version="1", kind="missing_values", columns=["Seg"],
        part="all", based_on=[old.id],
    ))  # fmt: skip
    record.append(Finding(  # skipped before the outcome was named, run after: the run stands
        check="outcome_relation", check_version="1", kind="skipped", columns=[],
        statistics={"reason": "no_outcome"}, part="all", based_on=[version.id],
    ))  # fmt: skip
    record.append(Finding(
        check="outcome_relation", check_version="1", kind="outcome_association",
        columns=["seg", "y"], statistics={"p_value": 0.0003}, part="exploration",
        reads_outcome=True, based_on=[version.id],
    ))  # fmt: skip
    handed = facts(record)
    assert [a["command"] for a in handed["analyses"]] == ["mining.subgroups(...)"]
    assert handed["analyses"][0]["output"] == mined
    assert [p["description"] for p in handed["patterns"]] == ["spend high", "seg C"]
    assert handed["patterns"][0]["claim"] == "corrected"
    (lead,) = handed["candidates"]
    assert (lead["text"], lead["challenge"], lead["stands"]) == (
        "Why?", "gone at equal size", "falls",
    )  # fmt: skip
    finding, again = handed["findings"]
    assert again["kind"] == "outcome_association"  # no skip left beside the run
    assert finding["statistics"] == {"p_value": 0.0003} and finding["part"] == "exploration"


def test_a_number_measured_before_a_step_changed_its_column_says_so():
    record, version = MemoryRecord(), _version()
    record.append(version)
    for column in ("price", "carat"):
        record.append(Finding(
            check="numbers", check_version="1", kind="profile", columns=[column], part="all",
            statistics={"mean": 11711}, based_on=[version.id],
        ))  # fmt: skip
    step = {"step": "s", "kind": "convert_units", "columns": ["price"], "params": {"factor": 0.01}}
    record.append(CleanVersion(
        dataset_version=version.id, tier1_sha256="t", recipe=[step], recipe_sha256="r",
        suite_version="1", tier2_sha256="u", number=1, rows=9, columns=2, based_on=[version.id],
    ))  # fmt: skip
    price, carat = facts(record)["findings"]
    assert price["measured_before"] == [{"kind": "convert_units", "columns": ["price"]}]
    assert "measured_before" not in carat
    # fewer rows move the numbers of every column, whichever the step names
    fewer = {"step": "d", "kind": "drop_duplicates", "columns": ["id"], "params": {}}
    record.append(CleanVersion(
        dataset_version=version.id, tier1_sha256="t", recipe=[step, fewer], recipe_sha256="r2",
        suite_version="1", tier2_sha256="v", number=2, rows=8, columns=2, based_on=[version.id],
    ))  # fmt: skip
    assert facts(record)["findings"][1]["measured_before"][0]["kind"] == "drop_duplicates"
