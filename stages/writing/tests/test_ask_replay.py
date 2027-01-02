"""A step that runs again after a pause reads its finished model calls from their logs. A call that
ended at a limit gave no accepted answer; the step goes on with the best answer the model gave
(the one with the fewest problems), so the replay must find that same answer, not end the step."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from logos_engine import AgentResult, StepError, Trace
from logos_engine.agent import Call
from pydantic import BaseModel

from logos_writing.steps import common


class Out(BaseModel):
    text: str


def _ctx():
    return SimpleNamespace(
        settings=SimpleNamespace(repairs=1, call_max_tokens=100), step_key="axis"
    )


def _stopped(rejected):
    return AgentResult(
        output=None,
        stopped="tokens",
        trace=Trace(),
        problems=["x"],
        reason="token limit 200000 reached",
        rejected=rejected,
    )


@pytest.fixture
def replayed(monkeypatch):
    calls: list[str] = []

    def answer(results):
        def run(ctx, name, **kwargs):
            calls.append(name)
            return results[len(calls) - 1]

        monkeypatch.setattr(common, "run_call_blocking", run)
        monkeypatch.setattr(common, "with_notes", lambda ctx, system, task: (system, task))
        monkeypatch.setattr(common, "progress", lambda *a, **k: None)
        return calls

    return answer


def test_a_replayed_call_that_stopped_at_its_limit_ends_on_the_best_answer_it_logged(replayed):
    calls = replayed(
        [
            _stopped([(Out(text="first"), ["p1", "p2", "p3"]), (Out(text="second"), ["p1"])]),
            _stopped([(Out(text="third"), ["p1", "p2"])]),
        ]
    )
    out, left = common.ask(
        _ctx(), "statements-0", role="stage", system="s", task={}, schema=Out, check=lambda o, f: []
    )
    assert calls == ["statements-0", "statements-0-again"]
    assert (out, left) == (Out(text="second"), ["p1"])


def test_a_replayed_call_with_nothing_logged_still_says_the_model_gave_no_answer(replayed):
    replayed([_stopped([]), _stopped([])])
    with pytest.raises(StepError, match="no usable answer"):
        common.ask(
            _ctx(),
            "statements-0",
            role="stage",
            system="s",
            task={},
            schema=Out,
            check=lambda o, f: [],
        )


class Parts(BaseModel):
    """An answer that may keep a part of the one that went back: "=2" is its second part."""

    parts: list[str]


def _whole(out: Parts, before: Parts | None) -> list[str]:
    was = before.parts if before is not None else []
    lost = [p for p in out.parts if p[0] == "=" and int(p[1:]) > len(was)]
    out.parts = [was[int(p[1:]) - 1] if p[0] == "=" else p for p in out.parts if p not in lost]
    return [f"no part {p[1:]} to keep" for p in lost]


def _call(turn: int, *parts: str) -> Call:
    return Call(turn, "finish", {"parts": list(parts)}, "", False, {})


def test_an_answer_keeps_parts_of_the_one_that_went_back_whatever_ran_between():
    """Each answer is filled from the one before it, itself filled, read from the call's log: a
    run that stopped between two answers goes on as if it had not."""
    left: list[str] = []
    seen = []
    judge = common._judge(lambda o, f: seen.append(list(o.parts)) or [], left, whole=_whole)
    trace = Trace(
        calls=[_call(1, "a", "b", "c"), _call(2, "=1", "B"), Call(3, "finish", {}, "", 0)]
    )
    out = Parts(parts=["=2", "=1", "d"])
    assert judge(out, trace) == []
    # The second answer was "a", "B"; one that was no answer at all changes nothing.
    assert out.parts == ["B", "a", "d"] == seen[0]
    assert judge(Parts(parts=["=3"]), trace) == ["no part 3 to keep"]


def test_a_replayed_answer_that_kept_parts_is_read_whole(replayed):
    replayed(
        [
            _stopped([(Parts(parts=["a", "b"]), ["p1", "p2"]), (Parts(parts=["=1", "c"]), ["p1"])]),
            _stopped([]),
        ]
    )
    out, left = common.ask(
        _ctx(),
        "free-discussion",
        role="stage",
        system="s",
        task={},
        schema=Parts,
        check=lambda o, f: [],
        whole=_whole,
    )
    assert (out.parts, left) == (["a", "c"], ["p1"])


def _section_asked(monkeypatch, start=None):
    """The ``whole`` a planned section of three paragraphs is asked with, and a maker of its
    answers."""
    from logos_writing.paper import SectionDraft
    from logos_writing.steps import draft

    asked: dict = {}

    def ask(ctx, name, *, whole, **kwargs):
        asked["whole"] = whole
        raise RuntimeError("asked")

    monkeypatch.setattr(draft, "ask", ask)
    profile = SimpleNamespace(
        section=lambda sid: SimpleNamespace(
            guidance="", tense="", heading="Results", words=(1, 2), moves=[]
        )
    )
    contracts = [
        SimpleNamespace(
            paragraph_id=f"results-{n}", statements=[], cites=[], moves=[], obligations=[]
        )
        for n in (1, 2, 3)
    ]
    monkeypatch.setattr(draft, "section_words", lambda *a: (1, 2))
    monkeypatch.setattr(draft, "with_core_text", lambda c, frame: {})
    monkeypatch.setattr(draft, "defined_before", lambda *a: set())
    monkeypatch.setattr(draft, "sources_brief", lambda *a: [])
    frame = SimpleNamespace(
        profile=profile,
        statements={},
        obligations={},
        sources=[],
        atoms=[],
        synthesis=None,
        aside=[],
    )

    def answer(**texts: str):
        return SectionDraft.model_validate(
            {
                "paragraphs": [
                    {
                        "paragraph_id": k.replace("_", "-"),
                        "sentences": [{"text": t, "role": "evidence"}],
                    }
                    for k, t in texts.items()
                ]
            }
        )

    with pytest.raises(RuntimeError, match="asked"):
        draft.write_section(
            SimpleNamespace(),
            "results",
            contracts,
            frame,
            {},
            "section-results",
            start=answer(**start) if start else None,
        )
    return asked["whole"], answer


def _texts(d) -> list[tuple[str, str]]:
    return [(p.paragraph_id, p.text) for p in d.paragraphs]


def test_a_planned_section_s_answer_sends_only_the_paragraphs_it_changes(monkeypatch):
    """COIL run c8ae194c: the Results were written again whole, 38 seconds, for three numbers."""
    whole, answer = _section_asked(monkeypatch)
    first = answer(results_1="One.", results_2="Two.", results_3="Three.")
    assert whole(first, None) == []
    second = answer(results_2="Two, mended.")
    assert whole(second, first) == []
    assert _texts(second) == [
        ("results-1", "One."),
        ("results-2", "Two, mended."),
        ("results-3", "Three."),
    ]


def test_a_fix_keeps_the_paragraphs_it_leaves_out_as_the_writing_it_fixes_has_them(monkeypatch):
    """COIL run 8e6e2995: a fix that sent the paragraph it changed was refused for the others."""
    whole, answer = _section_asked(
        monkeypatch, start={"results_1": "One.", "results_2": "Two.", "results_3": "Three."}
    )
    fixed = answer(results_2="Two, fixed.")
    assert whole(fixed, None) == []
    kept = [("results-1", "One."), ("results-2", "Two, fixed."), ("results-3", "Three.")]
    assert _texts(fixed) == kept
    # sent back, the next answer stands on this one, never on the first writing again
    again = answer(results_3="Three, fixed.")
    assert whole(again, fixed) == []
    assert _texts(again) == [*kept[:2], ("results-3", "Three, fixed.")]
