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


def _store(tmp_path, *, final=False, records, files=(), maintained=None):
    """`maintained` maps a rejoinder file to the raw findings it still holds."""
    maintained = maintained or {}
    for stage, name in files:
        folder = tmp_path / f"stage-0{stage}"
        folder.mkdir(exist_ok=True)
        body = {"findings": maintained.get(name, [])}
        (folder / name).write_text(json.dumps(body), encoding="utf-8")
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


def _records(anchor):
    return {**_record("F1-1", "MAJOR"), "anchor": anchor}


def _revised(tmp_path, maintained):
    return _store(
        tmp_path,
        final=True,
        records={
            "methodologist_review.json": [_records("Power"), _records("Sampling")],
            "skeptic_review.json": [_records("Bias")],
            "final_review.json": [],
        },
        files=[
            (4, "methodologist_review.json"),
            (4, "skeptic_review.json"),
            (4, "methodologist_rejoinder.json"),
            (5, "final_review.json"),
        ],
        maintained={"methodologist_rejoinder.json": maintained},
    )


def test_a_rejoinder_closes_only_the_objections_it_does_not_maintain(tmp_path):
    store = _revised(tmp_path, [{"id": "x", "anchor": " power "}])
    findings, _ = review_outcome(store, round=1)
    by_locator = {f.anchor.locator: f.open for f in findings}
    # Power is maintained; Sampling is closed; the skeptic wrote no rejoinder, so Bias is open.
    assert by_locator == {"section:Power": True, "section:Sampling": False, "section:Bias": True}


def test_a_rejoinder_with_no_findings_closes_all_of_its_critics_objections(tmp_path):
    findings, _ = review_outcome(_revised(tmp_path, []), round=1)
    assert {f.anchor.locator: f.open for f in findings} == {
        "section:Power": False,
        "section:Sampling": False,
        "section:Bias": True,
    }


def test_an_objection_without_an_anchor_stays_open_while_the_rejoinder_maintains_anything(
    tmp_path,
):
    store = _revised(tmp_path, [{"id": "x", "anchor": "Other"}])
    store._records["methodologist_review.json"][0]["anchor"] = ""
    findings, _ = review_outcome(store, round=1)
    assert {f.anchor.locator: f.open for f in findings}["document:exp_plan.md"] is True


def test_every_local_category_is_a_contract_category():
    from logos_contract import FindingCategory

    assert set(FINDING_CATEGORIES) <= set(FindingCategory)
