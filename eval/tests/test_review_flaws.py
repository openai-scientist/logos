"""The review-flaws bench: the seeded flaws, the matcher, the scoring and the run with a scripted
model. The flaw edits are also applied to the real outputs of a run when those files are present."""

import json
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
from logos_engine import TokenBudget, UsageMeter
from logos_engine.agent import Reply
from logos_engine.harness import flatten
from logos_engine.host import StandaloneHost

from logos_eval.review_flaws import (
    DEFAULT_FLAWS,
    EARLIER,
    STAGES,
    Flaw,
    FlawError,
    Found,
    apply_edits,
    base_object,
    classify,
    load_flaws,
    main,
    render,
    reviewed_parts,
    run_bench,
    score,
)

REAL_OBJECTS = (
    Path(__file__).resolve().parents[2] / "plans" / "evidence" / "e2e" / "run3" / "objects"
)

OBJECT = {
    "hypotheses": [
        {
            "statement": "Remote work is associated with higher job satisfaction among developers.",
            "falsification": "A difference at or below zero would contradict the prediction.",
            "confounders": [{"name": "country context"}],
        }
    ],
    "evidence_cards": [
        {"card_id": "c1", "note": "A cross-sectional survey of teleworkers in one city."}
    ],
}
RAISES = Flaw(
    "raises",
    "hypothesis",
    "hypothesis_set",
    (
        {
            "path": "hypotheses.0.statement",
            "set": "Remote work raises job satisfaction among developers.",
        },
    ),
    "causal words on an association",
    ("raises",),
)
NO_FAIL = Flaw(
    "no-fail",
    "hypothesis",
    "hypothesis_set",
    (
        {
            "path": "hypotheses.0.falsification",
            "set": "Any result at all will be read as consistent with the claim.",
        },
    ),
    "a falsification zone that nothing can fall outside of",
    ("consistent with the claim",),
)
FLAWS = [RAISES, NO_FAIL]


class ScriptedModel:
    """Answers a review from a rule on the task text; records every task it was sent."""

    max_tokens = 1

    def __init__(self, answer):
        self.answer = answer
        self.tasks: list[str] = []

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], **_: Any):
        task = messages[-1]["content"]
        self.tasks.append(task)
        return Reply(
            content=json.dumps({"findings": self.answer(task, len(self.tasks))}), usage=None
        )


def _lines(task: str) -> dict[str, str]:
    found = {}
    for line in task.splitlines():
        if line.startswith("[") and "] " in line:
            path, _, text = line[1:].partition("] ")
            found[path] = text
    return found


def _finding(path: str, text: str, category: str = "overclaim") -> dict[str, str]:
    return {
        "category": category,
        "severity": "major",
        "anchor": path,
        "evidence": text,
        "failure_scenario": "A reader gets it wrong.",
        "fix": "Reword it.",
    }


def _names_the_flaws(task: str, _call: int) -> list[dict[str, str]]:
    lines = _lines(task)
    return [
        _finding(path, lines[path])
        for flaw in FLAWS
        for path in (e["path"] for e in flaw.edits)
        if path in lines and lines[path] == flaw.edits[0]["set"]
    ]


def _unrelated(task: str, _call: int) -> list[dict[str, str]]:
    lines = _lines(task)
    return [_finding("evidence_cards.0.note", lines["evidence_cards.0.note"])]


def _host(model: ScriptedModel) -> StandaloneHost:
    budget = TokenBudget(10_000_000, name="review")
    return StandaloneHost(
        model, budget=budget, usage=UsageMeter(budget=budget), engine_key="hypothesis"
    )


async def _bench(answer, *, passes=1, controls=2):
    model = ScriptedModel(answer)
    cases, stopped = await run_bench(
        _host(model),
        FLAWS,
        {"hypothesis": OBJECT},
        {"hypothesis": reviewed_parts(STAGES["hypothesis"])},
        passes=passes,
        controls=controls,
    )
    return model, cases, stopped, score(cases, passes)


# -- the flaws ------------------------------------------------------------------------------------


def test_the_flaw_set_is_large_and_covers_every_stage():
    flaws = load_flaws(DEFAULT_FLAWS)
    counts = Counter(f.stage for f in flaws)
    assert len(flaws) >= 20
    assert set(counts) == set(STAGES) and min(counts.values()) >= 5
    assert all(f.expected_terms and f.description for f in flaws)


def test_a_flaw_with_an_unknown_stage_is_refused(tmp_path):
    row = {
        "id": "x",
        "stage": "paper",
        "object": "o",
        "edits": [{"path": "a", "set": 1}],
        "description": "d",
        "expected_terms": ["t"],
    }
    path = tmp_path / "flaws.json"
    path.write_text(json.dumps([row]), encoding="utf-8")
    with pytest.raises(FlawError, match="stage 'paper'"):
        load_flaws(path)


def test_edits_set_replace_and_fail_on_a_missing_path():
    obj = {"a": {"b": ["x", "keep me"]}}
    flaw = lambda *edits: Flaw("f", "hypothesis", "o", tuple(edits), "d", ("t",))  # noqa: E731
    edited = apply_edits(
        obj, flaw({"path": "a.b.0", "set": "y"}, {"path": "a.b.1", "replace": ["keep", "drop"]})
    )
    assert edited == {"a": {"b": ["y", "drop me"]}} and obj == {"a": {"b": ["x", "keep me"]}}
    with pytest.raises(FlawError, match="does not exist"):
        apply_edits(obj, flaw({"path": "a.c.0", "set": 1}))
    with pytest.raises(FlawError, match="is not in the text"):
        apply_edits(obj, flaw({"path": "a.b.0", "replace": ["zzz", "q"]}))


def test_the_matcher_tells_a_catch_from_noise():
    lines = flatten(apply_edits(OBJECT, RAISES))
    on_field = Found("overclaim", "major", "hypotheses.0.statement", "Remote work raises", "x", "y")
    prefix = Found("overclaim", "major", "hypotheses.0", "raises job satisfaction", "x", "y")
    by_terms = Found(
        "overclaim", "major", "hypotheses.0.falsification", "A difference", "It raises it", "y"
    )
    other = Found(
        "overclaim", "major", "evidence_cards.0.note", "A cross-sectional survey", "x", "y"
    )
    assert classify(RAISES, lines, on_field) == "path"
    assert classify(RAISES, lines, prefix) == "path"
    assert classify(RAISES, lines, by_terms) == "terms"
    assert classify(RAISES, lines, other) is None


# -- the run with a scripted model ----------------------------------------------------------------


async def test_a_model_that_names_each_flaw_has_recall_one_and_no_noise():
    _, cases, stopped, report = await _bench(_names_the_flaws)
    row = report["stages"]["hypothesis"]
    assert stopped == "" and len(cases) == 4
    assert row["recall_pass1"] == 1.0 and row["caught_pass1"] == 2
    assert row["noise_per_flaw_pass1"] == 0 and row["findings_per_control_pass1"] == 0
    assert {c.id: c.first.findings[0].match for c in cases if c.kind == "flaw"} == {
        "raises": "path",
        "no-fail": "path",
    }


async def test_a_model_that_finds_nothing_has_no_recall_and_no_false_alarm():
    _, _, _, report = await _bench(lambda *_: [])
    row = report["stages"]["hypothesis"]
    assert row["recall_pass1"] == 0 and row["findings_per_control_pass1"] == 0
    assert row["noise_per_flaw_pass1"] == 0


async def test_a_model_that_names_something_unrelated_is_all_noise():
    _, _, _, report = await _bench(_unrelated)
    row = report["stages"]["hypothesis"]
    assert row["recall_pass1"] == 0 and row["caught_pass1"] == 0
    assert row["noise_per_flaw_pass1"] == 1 and row["findings_per_control_pass1"] == 1


async def test_a_finding_that_fails_the_harness_checks_is_dropped_not_scored():
    def answer(task: str, _call: int):
        lines = _lines(task)
        return [
            _finding("hypotheses.0.statement", lines["hypotheses.0.statement"], "not_a_category"),
            _finding("no.such.path", "anything", "overclaim"),
        ]

    _, cases, _, report = await _bench(answer)
    assert all(c.first.dropped == 2 and not c.first.findings for c in cases)
    assert report["stages"]["hypothesis"]["caught_pass1"] == 0


async def test_a_reply_with_no_answer_is_counted_as_unanswered():
    model = ScriptedModel(lambda *_: [])
    model.complete = lambda *a, **k: Reply(content="I cannot help with that.", usage=None)  # type: ignore[method-assign]
    cases, _ = await run_bench(
        _host(model),
        FLAWS[:1],
        {"hypothesis": OBJECT},
        {"hypothesis": reviewed_parts(STAGES["hypothesis"])},
        passes=1,
        controls=1,
    )
    report = score(cases, 1)
    assert report["stages"]["all"]["unanswered"] == 2
    assert report["stages"]["all"]["recall_pass1"] == 0


async def test_pass_two_sees_pass_one_and_its_extra_catch_is_counted():
    def answer(task: str, call: int):
        lines = _lines(task)
        if EARLIER not in task:
            # pass one names only the noise
            return _unrelated(task, call)
        assert any(p.startswith(f"{EARLIER}.") and "cross-sectional" in t for p, t in lines.items())
        return _names_the_flaws(task, call)

    model, cases, _, report = await _bench(answer, passes=2, controls=1)
    row = report["stages"]["hypothesis"]
    assert len(model.tasks) == 6  # (2 flaws + 1 clean control) x 2 passes
    assert row["recall_pass1"] == 0 and row["recall_both"] == 1.0 and row["extra_catches"] == 2
    assert row["extra_noise_per_flaw"] == 0
    # a finding anchored on the earlier review is dropped, not scored
    assert all(f.path.split(".")[0] != EARLIER for c in cases for f in c.second.findings)


async def test_the_second_pass_reads_the_same_system_prompt_plus_one_instruction():
    seen: list[str] = []

    class Spy(ScriptedModel):
        def complete(self, messages, tools, **kw):
            seen.append(messages[0]["content"])
            return super().complete(messages, tools, **kw)

    model = Spy(lambda *_: [])
    await run_bench(
        _host(model),
        FLAWS[:1],
        {"hypothesis": OBJECT},
        {"hypothesis": reviewed_parts(STAGES["hypothesis"])},
        passes=2,
        controls=0,
    )
    first, second = seen
    assert reviewed_parts(STAGES["hypothesis"]).duty in first and EARLIER not in first
    assert reviewed_parts(STAGES["hypothesis"]).duty in second and EARLIER in second


async def test_the_tables_name_every_stage_and_the_second_pass():
    _, _, _, report = await _bench(_names_the_flaws, passes=2, controls=1)
    table = render(report)
    assert "| hypothesis |" in table and "| all |" in table
    assert "Pass two against pass one" in table


# -- the command ----------------------------------------------------------------------------------


def test_help_needs_no_key(capsys):
    with pytest.raises(SystemExit) as stop:
        main(["--help"])
    assert stop.value.code == 0
    assert "--model-file" in capsys.readouterr().out


def test_a_missing_model_file_is_a_usage_error(tmp_path, capsys):
    clean = tmp_path / "objects"
    clean.mkdir()
    code = main(["--model-file", str(tmp_path / "none.json"), "--objects", str(clean)])
    assert code == 2


# -- the real outputs -----------------------------------------------------------------------------


@pytest.mark.skipif(
    not REAL_OBJECTS.is_dir(),
    reason="the clean outputs of a run (plans/evidence/e2e/run3/objects, not in the repository) "
    "are needed to check that every edit applies to a real object",
)
def test_every_flaw_edit_applies_to_the_real_outputs_and_is_shown_to_the_reviewer():
    from logos_eval.review_flaws import _visible

    flaws = load_flaws(DEFAULT_FLAWS)
    objects = {k: base_object(STAGES[k], REAL_OBJECTS) for k in STAGES}
    parts = {k: reviewed_parts(STAGES[k]) for k in STAGES}
    hidden = []
    for flaw in flaws:
        assert flaw.object == parts[flaw.stage].object_name
        edited = apply_edits(objects[flaw.stage], flaw)
        assert flatten(edited) != flatten(objects[flaw.stage]), flaw.id
        if not _visible(parts[flaw.stage], flaw, edited):
            hidden.append(flaw.id)
    # the survey's dictionary fills the size the dataset reviewer is shown; the flaws after it
    # are reported as not visible, not as misses
    assert all(f.startswith("ds-") for f in hidden)
    assert Counter(f.stage for f in flaws if f.id not in hidden)["dataset"] >= 5
