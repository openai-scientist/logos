"""What a hypothesis hands on claims no more than its question."""

from __future__ import annotations

from types import SimpleNamespace

from management.workspace.question import results
from management.workspace.question.store import QuestionRecord


def test_the_level_a_hypothesis_hands_on_never_claims_above_its_question():
    """Stated before looking, it is confirmatory only when its question may claim more than an
    exploration: a question whose ceiling is an exploration hands on an exploratory level."""
    from types import SimpleNamespace

    def level(look, ceiling):
        q = SimpleNamespace(id="q", family="predict", ceiling=ceiling, targets={"target": ["y"]},
                            rivals=[], threats=[], population="", done_when="")  # fmt: skip
        x = SimpleNamespace(id="h", question="q", columns={}, test=None, look=look, rival=False)
        h = SimpleNamespace(all_questions=[q], current=[q], hypotheses=[x], failed=[],
                            data=None, record=QuestionRecord([], None, None, False))  # fmt: skip
        made = results._for_design(h, x)
        return made["level"], made["for_design_basis"]["level"]

    assert level("before", "association")[0] == "confirmatory"
    assert level("after", "association")[0] == "exploratory"
    found, basis = level("before", "explore")
    assert found == "exploratory" and "ceiling (explore)" in basis


def test_only_an_approved_question_changed_without_the_person_is_told_as_not_approved():
    """In run ae67 a draft was rewritten and then chosen; the warning still said that nobody had
    decided, and the person was asked to approve the same question again."""
    from types import SimpleNamespace

    from logos_question.objects import Question

    def asked(n, text, on=(), by=None):
        return Question(id=f"q{n}", version=n, based_on=list(on), text=text, source="agent",
                        kind="k", family="compare", ceiling="association", main=by is not None,
                        proposed_by="agent:assistant", chosen_by=by)  # fmt: skip

    def warned(questions, decisions=()):
        h = SimpleNamespace(
            need=lambda *a: None, all_questions=questions, all_hypotheses=[], hypotheses=[],
            current=questions[-1:], decisions=list(decisions), labels={}, main=None, stopped=None,
            purpose=None,
        )  # fmt: skip
        made = {"history": results._history(h)}
        return [t["kind"] for t in results._t_question(h, made, results.Tally())]

    draft, rewritten = asked(1, "a"), asked(2, "b", ["q1"])
    chosen = asked(3, "b", ["q2"], by="person")
    assert warned([draft, rewritten]) == warned([draft, rewritten, chosen]) == []
    changed = asked(4, "c", ["q3"])
    assert warned([draft, rewritten, chosen, changed]) == ["warning"]
    later = asked(5, "c", ["q4"])  # one more version does not make the change approved
    assert warned([draft, rewritten, chosen, changed, later]) == ["warning"]
    said = SimpleNamespace(stop="meaning_change", subject="q3", choice="corrected", by="person",
                           known=True)  # fmt: skip
    kept = changed.model_copy(update={"chosen_by": "person"})
    assert warned([draft, rewritten, chosen, kept], [said]) == ["changed"]


def test_only_the_last_change_of_meaning_is_told():
    def version(number, replaces):
        return {
            "id": f"q-{number}", "kind": "question", "version": number, "text": f"wording {number}",
            "replaces": replaces, "meaning_changed": replaces is not None, "changed": "outcome",
            "decided": None, "decided_by": None, "current": number == 3, "chosen_by": None,
        }  # fmt: skip

    held = SimpleNamespace(main=None, stopped=None, purpose=None)
    rows = [version(1, None), version(2, "q-1"), version(3, "q-2")]
    told = results._t_question(held, {"history": {"rows": rows}}, results.Tally())
    changes = [t["text"] for t in told if "changed its meaning" in t["text"]]
    assert len(changes) == 1 and "version 3" in changes[0]
