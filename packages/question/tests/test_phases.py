import pytest

from logos_data.record import MemoryRecord
from logos_question import ethics, handoff, phases, proposals
from logos_question.objects import (
    Critique,
    Decision,
    Gap,
    Hypothesis,
    Question,
    SourceCard,
)

MAPPED = {
    "counts": {"provided": 1},
    "items": [{"id": "record:1", "source": "decision", "status": "provided"}],
    "digest": "d",
}


def _map(*statuses):
    """A context map of one decision per status."""
    items = [{"id": f"record:{n}", "source": "decision", "status": s}
             for n, s in enumerate(statuses)]  # fmt: skip
    counts: dict = {}
    for s in statuses:
        counts[s] = counts.get(s, 0) + 1
    return {"counts": counts, "items": items, "digest": "d"}


def _states(record, data=None, context=None):
    return {p["key"]: p["state"] for p in phases.progress(record, data, context)}


def _exit(record, key, data=None, context=None):
    row = next(p for p in phases.progress(record, data, context) if p["key"] == key)
    return {e["key"]: e["met"] for e in row["exit"]}


def _move(record, to, context=MAPPED, **kw):
    """A move as the platform's phase service makes it (``PhasePlan.move``), the context map
    assembled."""
    return phases.PLAN.move(record, phases.progress(record, None, context), to, **kw)


def _context_done(record):
    """The context phase's minimum: the goal said and whether the study is sensitive (no)."""
    record.append(Decision(stop="goal", subject="study", choice="learn", by="person:dat"))
    record.append(Decision(stop="sensitive", subject="study", choice="no", by="person:dat"))
    return record


def _question(family, targets, ceiling, **extra):
    return Question(
        text="What share of students work?",
        source="researcher",
        kind=family,
        family=family,
        targets=targets,
        ceiling=ceiling,
        proposed_by="agent:q",
        **{"why_it_matters": "to plan student support", **extra},
    )


def test_the_main_question_is_the_researchers_choice_in_the_synthesis():
    record = MemoryRecord()
    draft = record.append(_question("describe", {}, "describe", done_when="A supported rate"))
    assert not _exit(record, "synthesis")["question_chosen"]
    row = next(p for p in phases.progress(record, None) if p["key"] == "synthesis")
    assert "question_request_choose" in [w["tool"] for w in row["work"]]
    proposals.choose(record, None, draft.id, by="person:dat", reason="In scope")
    assert _exit(record, "synthesis")["question_chosen"]


def test_context_waits_for_the_goal_and_for_ethics_when_sensitive():
    record = MemoryRecord()
    assert _exit(record, "context", context=MAPPED) == {
        "goal": False, "intake": True, "pinned": True, "extracted": True, "mapped": True,
        "domain": True, "sensitive": False, "ethics": False,
    }  # fmt: skip
    record.append(Decision(stop="goal", subject="study", choice="decide a fund", by="person:dat"))
    record.append(Decision(stop="sensitive", subject="study", choice="yes", by="person:dat"))
    assert _exit(record, "context")["ethics"] is False
    keys = [key for key, _, _ in ethics.ITEMS]
    for key in keys[:-1]:
        record.append(Decision(stop="ethics", subject=key, choice="answered", by="person:dat"))
    assert _exit(record, "context")["ethics"] is False  # all five, not four
    record.append(Decision(stop="ethics", subject=keys[-1], choice="ok", by="person:dat"))
    assert _states(record, context=MAPPED)["context"] == "done"
    shown = phases.progress(record, None)[0]["ethics"]["items"]
    assert [i["answered"] for i in shown] == [True] * 5
    # nobody confirmed the reading: answered, not known, and a warning the package carries
    record.append(Decision(stop="ethics", subject=keys[0], choice="check the licence first",
                           known=False, by="agent:assistant"))  # fmt: skip
    listed = ethics.checklist(record, [], None)
    assert [i["known"] for i in listed["items"]] == [False, True, True, True, True]
    assert [w for w in listed["warnings"] if w.startswith(f"{keys[0]}: nobody confirmed it")]


@pytest.mark.parametrize(
    ("choice", "reads_as", "sensitive"),
    [("no", None, False), ("Dữ liệu không nhạy cảm", "no", False), ("Không chắc", "open", True),
     # words nobody read settle nothing: the study is treated with care
     ("Không chắc", None, True), ("It is not sensitive", None, True)],
)  # fmt: skip
def test_an_answer_means_what_was_recorded_with_it_never_what_its_words_look_like(
    choice, reads_as, sensitive
):
    record = MemoryRecord()
    record.append(Decision(stop="sensitive", subject="study", choice=choice, by="person:dat",
                           reads_as=reads_as))  # fmt: skip
    assert phases.sensitive_of(record) is sensitive


@pytest.mark.parametrize(("state", "holds"), [
    ("not_independent", True),  # no independent model: carried to the handoff as a limitation
    ("unavailable", True),  # it failed again: the phase waits no more
    ("failed", False),
])  # fmt: skip
def test_a_critique_holds_the_phase_by_its_state(state, holds):
    record = MemoryRecord()
    record.append(_question("describe", {}, "describe"))
    record.append(Critique(state=state, reason="why", on=phases.subjects(record)))
    assert phases.critique_state(record) == state
    assert _exit(record, "critique")["critique"] is holds


def test_an_effect_question_needs_its_graph_its_threats_and_a_hypothesis():
    record = MemoryRecord()
    question = record.append(_question("effect", {}, "explore"))
    assert _exit(record, "synthesis")["related"] is False  # its causal graph is not drawn
    met = _exit(record, "hypothesis")
    assert (met["standing"], met["threats"]) == (False, False)
    record.append(Hypothesis(question=question.id, form="effect", statement="More, lower GPA.",
                             refuted_if="Inside the SESOI.", look="before",
                             proposed_by="agent:q"))  # fmt: skip
    assert _exit(record, "hypothesis")["standing"] is True
    said = _row(record, "hypothesis")["work"][-1]
    assert said["tool"] == "question_propose_hypothesis" and said["ids"]


def test_literature_keeps_only_checked_quotes_and_a_gap_rests_on_them():
    record = MemoryRecord()
    unchecked = record.append(
        SourceCard(title="Work and grades", included=True, reason="on topic", proposed_by="agent:q")
    )
    met = _exit(record, "literature")
    assert (met["screened"], met["quotes"]) == (True, False)
    assert _exit(record, "synthesis")["appraised"] is False
    record.append(
        Gap(
            kind="context",
            text="No study of Vietnamese students",
            proposed_by="agent:q",
            based_on=[unchecked.id],
        )
    )
    assert _exit(record, "synthesis")["grounded"] is False
    checked = record.append(
        SourceCard(
            title="Work in Vietnam",
            quote="x",
            quote_checked=True,
            included=True,
            reason="on topic",
            proposed_by="agent:q",
        )
    )
    record.append(
        Gap(
            kind="context",
            text="No study of Vietnamese students",
            proposed_by="agent:q",
            based_on=[checked.id],
        )
    )
    met = _exit(record, "synthesis")
    assert met["grounded"] is False  # the first gap still rests on nothing
    assert met["gaps"] is False  # no gap says where it was searched


def _row(record, key):
    return next(p for p in phases.progress(record, None) if p["key"] == key)


def _critique(record):
    return next(p for p in phases.progress(record, None) if p["key"] == "critique")


def test_a_phase_is_left_once_its_minimum_holds_and_carries_the_rest():
    record = MemoryRecord()
    # what is not said yet holds nothing: it goes with the move as a limitation
    assert phases.PLAN.change(phases.progress(record, None, MAPPED), "literature")["carried"]
    _context_done(record)
    stale = _map("provided", "stale")
    lines = len(record.lines)
    plan = phases.PLAN.change(phases.progress(record, None, stale), "question")
    assert plan["from"] == "context" and plan["back"] is False
    assert len(record.lines) == lines  # a preview writes nothing
    # only conditions past the minimum are carried: here the stale source not settled
    assert len(plan["carried"]) == 1 and "stale or in conflict" in plan["carried"][0]
    done, _ = _move(record, "question", stale, by="person:dat", summary="goal set")
    assert done.carried == plan["carried"]
    _move(record, "context", by="person:dat", summary="b", reason="redo")
    assert phases.PLAN.summaries(record)[-1].carried == []  # going back carries nothing
    assert phases.PLAN.carried(record) == plan["carried"]


def test_every_objection_that_could_change_the_answer_needs_an_answer():
    from logos_question.objects import Objection

    record = MemoryRecord()
    record.append(_question("describe", {}, "describe"))
    record.append(Critique(state="done", model="other", on=phases.subjects(record), objections=[
        Objection(subject="q", check="claim", text="too strong"),
        Objection(subject="q", check="support", text="the card says less"),
        Objection(subject="q", check="chain", text="a plainer word exists", severity="low"),
    ]))  # fmt: skip
    assert _exit(record, "critique")["resolved"] is False
    with pytest.raises(ValueError, match="no standing point 3"):
        phases.resolve(record, objection=3, outcome="fixed", why="x", by="person:dat")
    phases.resolve(record, objection=0, outcome="fixed", why="lowered", by="person:dat")
    assert _exit(record, "critique")["resolved"] is False
    phases.resolve(record, objection=1, outcome="limit", why="kept", by="person:dat")
    assert _exit(record, "critique")["resolved"] is True
    shown = _critique(record)["objections"]
    assert [(o["answer"] or {}).get("outcome") for o in shown] == ["fixed", "limit", None]
    # nobody was asked about it, and it is not lost
    assert any("a plainer word exists" in line for line in handoff._left_open(record))
