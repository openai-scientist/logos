"""The contract of a paper on the workspace of the study: green for the careful manuscript, red
with a reason when one thing is missing."""

import pytest

from logos_paper import pack
from logos_paper.items import CONTRACT, PARTS
from logos_paper.sections import SECTIONS
from logos_paper.tools import store
from logos_paper.workspace import put
from tests.support.manuscript import TEXTS
from tests.support.study import workspace

CHECKS = {item.key: item.check for item in CONTRACT}


@pytest.fixture(autouse=True)
def _fresh_cache(monkeypatch):
    """A fake PDF rendered here never reaches a test that compiles a real one."""
    monkeypatch.setattr(pack, "_cache", {})


@pytest.fixture
def written(monkeypatch):
    monkeypatch.setattr(pack, "compile_pdf", lambda tex, files: (b"%PDF-1.5", ""))
    ws = workspace()
    for section, text in TEXTS.items():
        assert store(ws, section, text)["stored"], section
    return ws


def test_every_item_is_green_for_the_careful_manuscript_and_the_review_waits(written):
    results = {key: check(written) for key, check in CHECKS.items()}
    assert {k for k, r in results.items() if not r.ok} == set()
    assert results["review"].not_applicable
    assert results["declarations"].reason == "5 declarations await the authors"


def test_an_empty_workspace_is_red_for_what_the_scribe_writes(monkeypatch):
    monkeypatch.setattr(pack, "compile_pdf", lambda tex, files: (b"%PDF-1.5", ""))
    ws = workspace()
    pack.refresh_formats(ws)
    red = {key for key, check in CHECKS.items() if not check(ws).ok}
    assert red == {*PARTS, "reporting_checklist", "limitations", "formats"}
    assert CHECKS["front_matter"](ws).reason.startswith("title is not written")
    assert CHECKS["formats"](ws).reason.startswith("rendered once every section is written")
    # what code writes holds no claim the verdicts forbid, before any Scribe text
    assert CHECKS["claims"](ws).ok


def test_a_limitation_left_out_turns_the_limitations_item_red(written):
    text = TEXTS["discussion.limitations"].replace("{{point:L13}}", "")
    assert store(written, "discussion.limitations", text)["stored"]
    result = CHECKS["limitations"](written)
    assert not result.ok and result.reason == "limitation L13 is not discussed"


def test_a_visual_check_that_did_not_run_is_a_gap_not_a_pass(written):
    put(written, "figure_review", {"ran": False, "reason": "the run has no vision model"})
    result = CHECKS["figures_tables"](written)
    assert not result.ok
    assert "the visual check of the figures did not run: the run has no vision model" in (
        result.reason
    )


def test_a_visual_check_an_admin_turned_off_is_no_gap(written):
    assert CHECKS["figures_tables"](written).ok
    off = {"ran": False, "off": True, "reason": "the visual review is off in the settings"}
    put(written, "figure_review", off)
    assert CHECKS["figures_tables"](written).ok


def test_a_figure_whose_numbers_differ_from_its_record_is_red(written):
    put(written, "figure_problems", {"F2": ["the drawn estimate of H1 is not its record"]})
    result = CHECKS["figures_tables"](written)
    assert not result.ok and "F2: the drawn estimate of H1 is not its record" in result.reason


def test_a_review_that_left_a_blocking_finding_open_is_red(written):
    risk = {"anchor": "manuscript.abstract", "failure_scenario": "the abstract overstates H1"}
    put(written, "review", {"known_risks": [risk]})
    result = CHECKS["review"](written)
    assert not result.ok
    # the hand-off states the scenario of a known risk once, as its own gap
    assert result.reason == "open after review: manuscript.abstract"


def test_a_finding_the_fix_could_not_change_is_stated_whole(written):
    put(written, "review", {"known_risks": []})
    left = {"anchor": "manuscript.methods.design", "failure_scenario": "the design is code text"}
    put(written, "unfixable", [left])
    result = CHECKS["review"](written)
    assert not result.ok
    assert result.reason == "open after review: manuscript.methods.design: the design is code text"


def test_the_formats_go_stale_when_the_manuscript_changes_behind_them(written):
    manuscript = dict(written.get("manuscript"))
    manuscript["conclusion"] = TEXTS["conclusion"].replace("professional ", "")
    put(written, "manuscript", manuscript)
    result = CHECKS["formats"](written)
    assert not result.ok and "older manuscript" in result.reason


def test_a_pdf_that_does_not_compile_is_red_with_its_reason(monkeypatch, written):
    monkeypatch.setattr(pack, "compile_pdf", lambda tex, files: (None, "tectonic is missing"))
    monkeypatch.setattr(pack, "_cache", {})
    put(written, "formats", {})
    pack.refresh_formats(written)
    result = CHECKS["formats"](written)
    assert not result.ok and result.reason == "the PDF did not compile: tectonic is missing"


def test_the_parts_hold_every_scribe_section_once():
    held = [sid for part in PARTS.values() for sid in part]
    assert sorted(held) == sorted(s.id for s in SECTIONS)
