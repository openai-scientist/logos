"""The package laid out for a reader: each file built from the records, a missing part said
missing with its reason, hypotheses named by their labels, never by a platform id."""

from __future__ import annotations

from logos_execution import layout
from logos_execution.reporting import checklist


def _contents(**over):
    found = {
        "title": "A study",
        "question": {"state": "not_delivered", "why": "typed_in"},
        "data": {"state": "not_delivered", "why": "not_published", "rows": 10, "columns": []},
        "designs": [],
        "results": [],
        "figures": [],
        "tables": [],
        "deviations": [],
        "limitations": [
            {"source": "request", "to": "data", "text": "A unit column", "why": "rows repeat"}
        ],
        "conclusions": {},
        "guidelines": ["STROBE"],
        "trace": {},
        "promises": [],
        "explorations": {"analyses": []},
        "reporting": [],
    }
    return {**found, **over}


def test_a_missing_part_says_why_and_no_file_invents_it():
    files = layout.layout(_contents(), [])
    sheet = files["data/datasheet.md"].decode()
    assert "is not in this package: not published" in sheet
    assert "typed in" in files["literature/review.md"].decode()
    assert "literature/references.bib" not in files  # no paper kept: no reference invented


def test_each_missing_reporting_item_carries_its_reason():
    found = _contents()
    found["reporting"] = checklist(found)
    papers = next(r for r in found["reporting"] if "papers" in r["topic"])
    assert papers["state"] == "missing" and "typed in" in papers["why"]
    text = layout.layout(found, [])["report/reporting_checklist.md"].decode()
    assert "question Workspace's hand-off is not in this package" in text


def test_a_limitation_asked_of_another_workspace_says_so():
    text = layout.layout(_contents(), [])["results/conclusions.md"].decode()
    assert "Asked of the data Workspace and not part of this result: A unit column" in text
    assert "(rows repeat)" in text


def test_the_requirements_pin_what_the_runs_recorded_and_name_what_they_did_not():
    files = layout.layout(_contents(), [], versions={"numpy": "2.1.0", "python": "3.12.1"})
    req = files["code/requirements.txt"].decode()
    assert "numpy==2.1.0" in req and "python" not in req.split("#")[0].split("\n")[0]
    assert "pyarrow  # imported by the harness" in req
    assert "Python 3.12.1" in files["README.md"].decode()


def test_figures_and_tables_are_named_by_hypothesis():
    rows = [{"part": "sealed", "estimate": 0.1, "low": 0.0, "high": 0.2}]
    found = _contents(
        figures=[{"design": "0f2a-long-id", "member": "H1", "id": "F2", "key": "effect",
                  "title": "Effect", "state": "delivered", "rows": rows}],
        tables=[{"design": "0f2a-long-id", "member": "H1", "id": "T2", "key": "main_groups",
                 "title": "Main", "state": "delivered", "rows": rows}],
    )  # fmt: skip
    files = layout.layout(found, [])
    assert files["figures/H1-F2-effect.png"][:4] == b"\x89PNG"
    assert "tables/H1-T2-main_groups.csv" in files
    assert not any("long-id" in name for name in files)


def test_long_member_ids_are_named_h1_h2_for_a_reader():
    members = [{"member": "hypothesis-5eb0d91ffed7e629"}, {"member": "hypothesis-7a3f3aaf6a97f3e1"}]
    names = layout.labels(members)
    assert names == {"hypothesis-5eb0d91ffed7e629": "H1", "hypothesis-7a3f3aaf6a97f3e1": "H2"}
    files = layout.relabel(
        {"methods/hypothesis-5eb0d91ffed7e629-analysis-plan.md": b"# hypothesis-5eb0d91ffed7e629"},
        names,
    )
    assert files == {"methods/H1-analysis-plan.md": b"# H1"}
    assert layout.labels([{"member": "H3"}]) == {"H3": "H3"}
