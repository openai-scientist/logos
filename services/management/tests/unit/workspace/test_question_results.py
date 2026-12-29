"""The question Workspace's results: one piece failing leaves the rest, every warning of the
highest importance reaches the first screen, and the numbers name their cells."""

from __future__ import annotations

from types import SimpleNamespace

from logos_question import phases as core_phases
from logos_question import review

from management.workspace import guard
from management.workspace.question import results
from management.workspace.question.store import QuestionRecord


def _made():
    record = QuestionRecord([], None, None, False)
    return results.results(record, None, [])


def test_an_empty_study_gives_every_analysis():
    made = _made()
    keys = [a["key"] for a in made["overview"]["analyses"]]
    # every analysis in order, then the counts the takeaways state
    assert keys == [*(k for k, _, _ in results.ANALYSES), "counts"]
    assert all(a["rows"] or a["empty"] for a in made["overview"]["analyses"])
    assert made["overview"]["failed"] == []
    assert made["overview"]["first_screen"]["what_it_is"] == "No question is chosen yet"


def test_one_analysis_failing_leaves_the_rest(monkeypatch):
    def broken(h):
        raise KeyError("trace")

    held = [(k, q, broken if k == "papers" else m) for k, q, m in results.ANALYSES]
    monkeypatch.setattr(results, "ANALYSES", tuple(held))
    made = _made()
    by_key = {a["key"]: a for a in made["overview"]["analyses"]}
    assert by_key["papers"]["empty"].startswith("could not be made: KeyError")
    assert "failed" not in by_key["search_flow"]
    assert len(by_key) == len(results.ANALYSES) + 1  # and the counts
    told = [t for t in made["overview"]["takeaways"] if "analysis papers" in t["text"]]
    # papers may hide a warning of the highest importance: its failure is told at that importance
    assert told and told[0]["importance"] == 5
    assert "could not be read" in told[0]["text"] and "unknown" in told[0]["text"]
    assert made["overview"]["first_screen"]["failed"]


def test_a_read_of_the_record_failing_leaves_the_rest(monkeypatch):
    def broken(record):
        raise ValueError("no such paper")

    monkeypatch.setattr(review, "prisma", broken)
    monkeypatch.setattr(core_phases, "critique_of", broken)
    made = _made()
    failed = [f["what"] for f in made["overview"]["failed"]]
    assert "the record's flow of the review" in failed
    assert "the record's independent review" in failed
    told = [t for t in made["overview"]["takeaways"] if "flow of the review" in t["text"]]
    assert told and all(t["importance"] == 5 for t in told)
    # unknown, never 0: what rests on the failed read says so
    flow = {a["key"]: a for a in made["overview"]["analyses"]}["search_flow"]
    assert flow["rows"] == [] and "could not be read" in flow["empty"]
    assert made["overview"]["headline"]["work"]["searches"] is None


def test_a_takeaway_group_failing_leaves_the_others(monkeypatch):
    def broken(h, made, n):
        raise RuntimeError("boom")

    groups = [(w, broken if w == "literature" else m, top) for w, m, top in results.TAKEAWAYS]
    monkeypatch.setattr(results, "TAKEAWAYS", tuple(groups))
    made = _made()
    told = [t for t in made["overview"]["takeaways"] if "takeaways on literature" in t["text"]]
    assert told and told[0]["importance"] == 5
    # the handoff group still says it is not ready
    assert any(t["text"].startswith("The question is not ready") for t in
               made["overview"]["takeaways"])  # fmt: skip


def test_the_first_screen_keeps_every_warning_of_the_highest_importance():
    takeaways = [{"importance": i, "text": str(n)} for n, i in enumerate([5] * 7 + [4] * 3 + [2])]
    top = results._top(takeaways)
    assert [t["importance"] for t in top] == [5] * 7
    few = [{"importance": i, "text": str(n)} for n, i in enumerate([5, 4, 4, 4, 4, 3, 2])]
    assert [t["importance"] for t in results._top(few)] == [5, 4, 4, 4, 4]


def test_guard_names_what_failed():
    failed: list[dict[str, str]] = []
    assert guard.call("x", lambda: 1 / 0, "stand-in", failed) == "stand-in"
    assert failed == [{"what": "x", "error": "ZeroDivisionError: division by zero"}]
    empty = guard.analysis("k", "q?", failed[0]["error"])
    assert empty["rows"] == [] and empty["empty"].startswith("could not be made")


def test_a_read_that_fails_is_unknown_on_the_first_screen(monkeypatch):
    def broken(record):
        raise ValueError("no such paper")

    monkeypatch.setattr(review, "prisma", broken)
    record = QuestionRecord([], None, None, False)
    first = results.overview(results.Held(record, None, []))["first_screen"]
    assert "searches: could not be read" in first["what_was_done"]
    assert {"the record's flow of the review"} <= {f["what"] for f in first["failed"]}
    assert all(f["may_hide_a_warning"] for f in first["failed"])


def test_readiness_with_no_level_does_not_break_the_page(monkeypatch):
    from logos_question import handoff

    monkeypatch.setattr(handoff, "readiness", lambda *a, **k: {"levels": [], "notes": []})
    made = _made()
    assert made["overview"]["failed"] == []
    assert made["overview"]["first_screen"]["usable_for"].startswith("unknown")


def test_a_list_cut_short_names_the_count_of_what_it_left_out():
    n = results.Tally()
    results._TALLY.set(n)
    results._UNLISTED.set([])
    text = results._some(["a", "b", "c", "d", "e"], "objections")
    t = results._takeaway(3, "open", "critique", f"Five: {text}")
    assert "and 2 more" in text
    assert {"analysis": "counts", "field": "count", "where": {"what": "more:objections:0"}} in t[
        "basis"
    ]
    assert n.rows["more:objections:0"]["count"] == 2


def test_the_level_a_hypothesis_hands_on_never_claims_above_its_question():
    """Stated before looking, it is confirmatory only when its question may claim more than an
    exploration: a question whose ceiling is an exploration hands on an exploratory level."""
    from types import SimpleNamespace

    def level(look, ceiling):
        q = SimpleNamespace(id="q", family="predict", ceiling=ceiling, targets={"target": ["y"]},
                            rivals=[], threats=[], population="", done_when="")  # fmt: skip
        x = SimpleNamespace(id="h", question="q", columns={}, test=None, look=look, rival=False)
        h = SimpleNamespace(all_questions=[q], current=[q], hypotheses=[x], failed=[],
                            record=QuestionRecord([], None, None, False))  # fmt: skip
        made = results._for_design(h, x)
        return made["level"], made["for_design_basis"]["level"]

    assert level("before", "association")[0] == "confirmatory"
    assert level("after", "association")[0] == "exploratory"
    found, basis = level("before", "explore")
    assert found == "exploratory" and "ceiling (explore)" in basis


def test_only_the_last_change_of_meaning_is_told():
    def version(number, replaces):
        return {
            "id": f"q-{number}", "kind": "question", "version": number, "text": f"wording {number}",
            "replaces": replaces, "meaning_changed": replaces is not None, "changed": "outcome",
            "decided": None, "decided_by": None,
        }  # fmt: skip

    held = SimpleNamespace(main=None, stopped=None, purpose=None)
    rows = [version(1, None), version(2, "q-1"), version(3, "q-2")]
    told = results._t_question(held, {"history": {"rows": rows}}, results.Tally())
    changes = [t["text"] for t in told if "changed its meaning" in t["text"]]
    assert len(changes) == 1 and "from version 2 to 3" in changes[0]
