"""The review of the paper: how a finding is verified against the manuscript and what the fix
does with each kind of finding."""

import asyncio
from types import SimpleNamespace

import pytest
from logos_contract.base import Severity
from logos_engine.harness import HarnessFinding, Verification, bound_workspace

from logos_paper import pack, reviewers
from logos_paper.items import CONTRACT
from logos_paper.pack import pack_key
from logos_paper.reviewers import fix, verify
from logos_paper.tools import store
from logos_paper.workspace import document_of, manuscript_of, put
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


def _finding(anchor: str, evidence: str = "") -> HarnessFinding:
    return HarnessFinding(
        category="overclaim",
        severity=Severity.blocking,
        anchor=anchor,
        evidence=evidence,
        failure_scenario="a reader takes the result as stronger than it is",
        fix="say what the verdict allows",
    )


@pytest.mark.parametrize(
    ("anchor", "evidence", "expected"),
    [
        ("manuscript.abstract", "Remote work and AI coding tools have changed", "confirmed"),
        ("manuscript.abstract", "words the abstract never holds", "plausible"),
        ("manuscript.title", "Remote work, yearly pay and daily AI tool use", "confirmed"),
        ("manuscript.no_such_section", "Remote work", "rejected"),
        ("manuscript.figures.F2", "", "confirmed"),
        ("manuscript.figures.F99", "", "rejected"),
    ],
)
def test_a_finding_is_confirmed_by_its_quote_plausible_by_its_anchor_and_else_rejected(
    written, anchor, evidence, expected
):
    assert verify(written, _finding(anchor, evidence)) is Verification(expected)


def test_a_finding_on_text_no_agent_writes_is_kept_as_unfixable(written):
    changed = asyncio.run(fix(None, written, [_finding("manuscript.methods.design", "code")]))
    assert changed == set()
    assert [f["anchor"] for f in written.get("unfixable")] == ["manuscript.methods.design"]
    put(written, "review", {"known_risks": []})
    assert CHECKS["review"](written).reason == (
        "open after review: manuscript.methods.design: a reader takes the result as stronger "
        "than it is"
    )


def test_a_finding_found_again_after_a_rerun_is_kept_once(written):
    finding = _finding("manuscript.methods.design", "code")
    asyncio.run(fix(None, written, [finding]))
    asyncio.run(fix(None, written, [finding]))
    assert len(written.get("unfixable")) == 1


class _Ctx:
    def __init__(self, vision=None):
        self.request = SimpleNamespace(models=SimpleNamespace(vision=vision))

    def llm(self, role):
        return None  # every model call of these tests is replaced


def test_a_reviewer_that_gave_no_answer_is_recorded_not_a_clean_review(written, monkeypatch):
    async def no_answer(*args, **kwargs):
        return SimpleNamespace(output=None, error=TimeoutError("the gateway did not answer"))

    monkeypatch.setattr(reviewers, "run_call", no_answer)
    with bound_workspace(written):
        assert asyncio.run(reviewers.SKEPTIC.review(_Ctx(), None)) == []
        assert asyncio.run(reviewers.FIGURE_REVIEWER.review(_Ctx(vision=object()), None)) == []
    put(written, "review", {"known_risks": []})
    reason = CHECKS["review"](written).reason
    assert "the Skeptic did not review: TimeoutError: the gateway did not answer" in reason
    figures = CHECKS["figures_tables"](written)
    assert not figures.ok and "the vision model gave no answer: TimeoutError" in figures.reason


def test_a_visual_review_turned_off_is_no_gap_with_or_without_a_vision_model(written):
    put(written, "limits", {**(written.get("limits") or {}), "vision_review": False})
    with bound_workspace(written):
        asyncio.run(reviewers.FIGURE_REVIEWER.review(_Ctx(), None))
    assert written.get("figure_review")["off"] is True
    assert CHECKS["figures_tables"](written).ok


def test_a_section_the_revise_agent_left_as_it_was_stays_open(written, monkeypatch):
    async def does_nothing(*args, **kwargs):
        return None

    monkeypatch.setattr(reviewers, "run_agent", does_nothing)
    monkeypatch.setattr(reviewers, "current_tools", list)
    before = manuscript_of(written)["abstract"]
    changed = asyncio.run(fix(None, written, [_finding("manuscript.abstract", "Remote work")]))
    assert changed == set()
    assert manuscript_of(written)["abstract"] == before
    assert [f["anchor"] for f in written.get("unfixable")] == ["manuscript.abstract"]


def test_a_figure_finding_redraws_the_figure_and_renders_the_pack_again(written):
    assert CHECKS["formats"](written).ok
    before = written.get("formats")["digest"]
    changed = asyncio.run(fix(None, written, [_finding("manuscript.figures.F2")]))
    assert changed == {"figures"}
    assert written.get("figure_variants") == {"F2": 1}
    document, _ = document_of(written)
    assert written.get("formats")["digest"] == pack_key(written, document) != before
    assert CHECKS["formats"](written).ok
