import json
from types import SimpleNamespace

from logos_contract import ReviewFindings

from logos_experiment_design.contracts import FINDING_CATEGORIES
from logos_experiment_design.publication.findings import review_outcome


def _record(finding_id, severity="MINOR", kind="fix"):
    return {
        "finding_id": finding_id,
        "id": finding_id,
        "severity": severity,
        "issue": "Gap.",
        "consequence": "Bad.",
        "suggestion": "Fix.",
        "kind": kind,
    }


class _Store:
    """A store that stopped after the critics (no final review) or finished with one."""

    def __init__(self, path, *, final, records):
        self.path = path
        self.state = SimpleNamespace(attempt=1)
        self._final = final
        self._records = records

    def valid(self, stage):
        return stage == 4 or (stage == 5 and self._final)

    def tampered(self, stage):
        return False

    def read(self, stage, name):
        return (self.path / f"stage-0{stage}" / name).read_text(encoding="utf-8")

    def bound_findings(self, stage, name, round):
        if not (self.path / f"stage-0{stage}" / name).is_file():
            raise FileNotFoundError(name)
        return [dict(r) for r in self._records.get(name, [])]


def _store(tmp_path, *, final=False, records, files=()):
    for stage, name in files:
        folder = tmp_path / f"stage-0{stage}"
        folder.mkdir(exist_ok=True)
        (folder / name).write_text(json.dumps({"findings": []}), encoding="utf-8")
    return _Store(tmp_path, final=final, records=records)


def test_a_stop_after_the_critics_with_only_minor_findings_is_a_valid_failed_review(tmp_path):
    store = _store(
        tmp_path,
        records={"methodologist_review.json": [_record("F1-1")]},
        files=[(4, "methodologist_review.json")],
    )
    findings, passed = review_outcome(store, round=1)
    assert passed is False
    assert [f.severity for f in findings] == ["minor", "blocking"]
    assert findings[-1].issue.startswith("review incomplete:")
    ReviewFindings(
        round=1, reviewed_artifact_id="a", reviewer_model="m", findings=findings, passed=passed
    )


def test_a_stop_with_a_blocking_finding_adds_nothing(tmp_path):
    store = _store(
        tmp_path,
        records={"skeptic_review.json": [_record("F1-1", "MAJOR")]},
        files=[(4, "skeptic_review.json")],
    )
    findings, passed = review_outcome(store, round=1)
    assert passed is False and [f.finding_id for f in findings] == ["F1-1"]


def test_the_critics_findings_stay_open_beside_the_final_findings(tmp_path):
    store = _store(
        tmp_path,
        final=True,
        records={
            "methodologist_review.json": [_record("F1-1", "MAJOR", "needs_evidence")],
            "final_review.json": [_record("F1-2")],
        },
        files=[(4, "methodologist_review.json"), (5, "final_review.json")],
    )
    findings, passed = review_outcome(store, round=1)
    assert [(f.finding_id, f.open) for f in findings] == [("F1-1", True), ("F1-2", True)]
    assert passed is True  # only the final review decides


def test_every_local_category_is_a_contract_category():
    from logos_contract import FindingCategory

    assert set(FINDING_CATEGORIES) <= set(FindingCategory)
