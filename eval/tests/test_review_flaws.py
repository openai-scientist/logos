"""The review-flaws bench: the seeded flaws, the matcher, the scoring and the run with a scripted
model. The flaw edits are also applied to the real outputs of a run when those files are present."""

import json
import os
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
from logos_engine import TokenBudget, UsageMeter
from logos_engine.agent import Reply, ToolCall
from logos_engine.harness import flatten
from logos_engine.host import StandaloneHost

from logos_eval.review_flaws import (
    DEFAULT_FLAWS,
    EARLIER,
    STAGES,
    Flaw,
    FlawError,
    Found,
    Reviewed,
    _case_records,
    _time_zero,
    apply_edits,
    base_object,
    bench_records,
    classify,
    load_flaws,
    main,
    question_words,
    reached_question,
    render,
    review_pass,
    reviewed_parts,
    run_bench,
    score,
)

PLANTED_FLAWS = DEFAULT_FLAWS.with_name("flaws_planted.json")
#: The flaw edits name places in the outputs of two particular runs, which are not in the
#: repository: each variable names the ``objects`` folder of one of them, or its test skips.
_ABSENT = Path(__file__).parent / "no-saved-objects"
PLANTED_OBJECTS = Path(os.environ.get("LOGOS_PLANTED_RUN_OBJECTS", _ABSENT))
REAL_OBJECTS = Path(os.environ.get("LOGOS_CLEAN_RUN_OBJECTS", _ABSENT))

OBJECT = {
    "candidates": [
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
    "hypotheses",
    (
        {
            "path": "candidates.0.statement",
            "set": "Remote work raises job satisfaction among developers.",
        },
    ),
    "causal words on an association",
    ("raises",),
)
NO_FAIL = Flaw(
    "no-fail",
    "hypothesis",
    "hypotheses",
    (
        {
            "path": "candidates.0.falsification",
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
    on_field = Found("overclaim", "major", "candidates.0.statement", "Remote work raises", "x", "y")
    prefix = Found("overclaim", "major", "candidates.0", "raises job satisfaction", "x", "y")
    by_terms = Found(
        "overclaim", "major", "candidates.0.falsification", "A difference", "It raises it", "y"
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
            _finding("candidates.0.statement", lines["candidates.0.statement"], "not_a_category"),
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
    reason="LOGOS_CLEAN_RUN_OBJECTS names the outputs of the run the flaw edits were written on",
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


# -- the seeded flaws of the planted chain --------------------------------------------------------

NOTE = "A neutral note about the table."


def _mini_objects() -> dict[str, dict[str, Any]]:
    """Small stand-ins for three reviewed outputs. The flaws name fields by position, so each
    stand-in holds every position a planted flaw edits, with clean text."""

    def candidate(n: int) -> dict[str, Any]:
        return {
            "statement": f"Among students, trait {n} is associated with outcome {n}.",
            "falsification": "The association is null or negative.",
            "covariates": ["prior_gpa"],
            "confounders": [{"name": "prior achievement", "card_ids": ["card-a"]}],
            "evidence_trail": [{"card_ids": ["card-a"], "cell": {"exposure": "x"}}],
            "claim_key": f"trait{n}|outcome{n}|>0",
        }

    def hypothesis() -> dict[str, Any]:
        return {
            "decision_rule": {"sesoi_source": "A convention.", "metric": "linear_coefficient"},
            "program": {"family": "linear_regression", "covariates": ["prior_gpa"]},
            "estimand": {"effect_measure": "linear_coefficient", "summary_measure": "Adjusted."},
            "protocol": {"summary": "Adjusted association.", "population": "All students."},
            "interpretation": [{"statement": "The data support it, outside the margin."}],
        }

    return {
        "hypothesis": {
            "candidates": [candidate(n) for n in range(4)],
            "evidence_cards": [{"card_id": "card-a", "note": "A survey."}],
            "unrelated": NOTE,
        },
        "dataset": {
            "dictionary": [
                {"column": f"c{n}", "meaning": "A column.", "unit": "points"} for n in range(10)
            ],
            "question_map": [
                {"column": f"c{n}", "coverage": "proxy", "note": "A proxy."} for n in range(2)
            ],
            "split": {"reason": "the parts are drawn once per unit"},
            "unrelated": NOTE,
        },
        "experiment-design": {
            "hypotheses": [hypothesis(), hypothesis()],
            "robustness": {"H2": {"forks": [{"change": "A rank-based fit."}]}},
            "unrelated": NOTE,
        },
    }


PLANTED = load_flaws(PLANTED_FLAWS)


def test_the_planted_set_covers_hypothesis_dataset_and_plan_and_is_reported_small():
    counts = Counter(f.stage for f in PLANTED)
    assert set(counts) == {"hypothesis", "dataset", "experiment-design"}
    assert all(n >= 6 for n in counts.values())
    assert all(f.object == reviewed_parts(STAGES[f.stage]).object_name for f in PLANTED)


@pytest.mark.parametrize("flaw", PLANTED, ids=lambda f: f.id)
def test_a_planted_flaw_applies_and_only_a_finding_that_names_it_is_caught(flaw):
    clean = _mini_objects()[flaw.stage]
    edited = apply_edits(clean, flaw)
    assert flatten(edited) != flatten(clean)
    lines = flatten(edited)
    leaf = next(p for p in lines if p == flaw.paths[0] or p.startswith(flaw.paths[0] + "."))

    on_field = Found("design", "major", leaf, lines[leaf], "A reader is misled.", "Reword it.")
    by_terms = Found(
        "design",
        "major",
        "unrelated",
        NOTE,
        f"The text says {flaw.expected_terms[0]!r}, which is wrong.",
        "Reword it.",
    )
    elsewhere = Found("design", "major", "unrelated", NOTE, "A reader is misled.", "Reword it.")
    assert classify(flaw, lines, on_field) == "path"
    assert classify(flaw, lines, by_terms) == "terms"
    assert classify(flaw, lines, elsewhere) is None


def test_a_flaw_edit_that_finds_no_field_fails_before_a_model_call():
    flaw = next(f for f in PLANTED if f.stage == "dataset")
    with pytest.raises(FlawError, match="does not exist"):
        apply_edits({"dictionary": []}, flaw)


@pytest.mark.skipif(
    not PLANTED_OBJECTS.is_dir(),
    reason="LOGOS_PLANTED_RUN_OBJECTS names the outputs of the run the planted flaws were written "
    "on",
)
def test_every_planted_flaw_applies_to_the_saved_chain_and_is_shown_to_the_reviewer():
    from logos_eval.review_flaws import _visible

    stages = {f.stage for f in PLANTED}
    objects = {k: base_object(STAGES[k], PLANTED_OBJECTS) for k in stages}
    parts = {k: reviewed_parts(STAGES[k]) for k in stages}
    for flaw in PLANTED:
        edited = apply_edits(objects[flaw.stage], flaw)
        assert flatten(edited) != flatten(objects[flaw.stage]), flaw.id
        assert _visible(parts[flaw.stage], flaw, edited), flaw.id


# -- precision and the question --------------------------------------------------------------------


def _named(flaw: Flaw, task: str, *, scenario: str, evidence: str | None = None):
    lines = _lines(task)
    path = flaw.edits[0]["path"]
    return _finding(path, evidence or lines[path]) | {"failure_scenario": scenario}


async def test_precision_counts_every_finding_of_the_flaw_cases_and_the_clean_controls():
    def answer(task: str, call: int):
        return [*_names_the_flaws(task, call), *_unrelated(task, call)]

    _, _, _, report = await _bench(answer)
    row = report["stages"]["hypothesis"]
    # two flaw cases give one named and one unrelated finding each; two controls one unrelated each
    assert row["findings_pass1"] == 6 and row["matched_findings_pass1"] == 2
    assert row["precision_pass1"] == pytest.approx(1 / 3)
    _, _, _, silent = await _bench(lambda *_: [])
    assert silent["stages"]["hypothesis"]["precision_pass1"] is None


def test_the_words_of_the_gate_hold_only_confirmed_findings_without_their_anchor():
    confirmed = Found(
        "c", "major", "a.b", "quoted text", "It misleads.", "Reword it.", None, "confirmed"
    )
    plausible = Found(
        "c", "major", "a.c", "other", "It also misleads.", "Cut it.", None, "plausible"
    )
    words = question_words([confirmed, plausible])
    assert "It misleads." in words and "Reword it." in words
    assert "also misleads" not in words and "a.b" not in words and "quoted text" not in words
    assert "no confirmed problem" in question_words([plausible])


def test_a_flaw_reaches_the_question_only_with_a_confirmed_finding_whose_words_name_it():
    def found(match, verification, scenario):
        return Found("c", "major", "p", "e", scenario, "Reword it.", match, verification)

    assert reached_question(RAISES, [found("path", "confirmed", "It says raises.")]) == (True, True)
    # confirmed and anchored on the flaw, but the words the researcher reads do not name it
    assert reached_question(RAISES, [found("path", "confirmed", "It misleads.")]) == (True, False)
    # not confirmed: the gate would not show it
    assert reached_question(RAISES, [found("path", "plausible", "It says raises.")]) == (
        False,
        False,
    )
    # confirmed but noise: it names no flaw
    assert reached_question(RAISES, [found(None, "confirmed", "It says raises.")]) == (False, False)


async def test_in_question_and_reached_are_counted_per_flaw_case():
    def vague(task: str, call: int):
        return [_named(f, task, scenario="A reader is misled.") for f in FLAWS if _has(f, task)]

    def clear(task: str, call: int):
        return [
            _named(f, task, scenario=f"It says {f.expected_terms[0]}.")
            for f in FLAWS
            if _has(f, task)
        ]

    def unconfirmed(task: str, call: int):
        return [
            _named(f, task, scenario=f"It says {f.expected_terms[0]}.", evidence="A difference")
            for f in FLAWS
            if _has(f, task)
        ]

    def _has(flaw: Flaw, task: str) -> bool:
        return _lines(task).get(flaw.edits[0]["path"]) == flaw.edits[0]["set"]

    rows = {}
    for name, answer in (("vague", vague), ("clear", clear), ("unconfirmed", unconfirmed)):
        _, _, _, report = await _bench(answer)
        rows[name] = report["stages"]["hypothesis"]
    assert (rows["vague"]["in_question_pass1"], rows["vague"]["reached_pass1"]) == (2, 0)
    assert (rows["clear"]["in_question_pass1"], rows["clear"]["reached_pass1"]) == (2, 2)
    assert rows["clear"]["reached_rate_pass1"] == 1.0
    assert (rows["unconfirmed"]["in_question_pass1"], rows["unconfirmed"]["reached_pass1"]) == (
        0,
        0,
    )
    # a caught flaw that was not confirmed is still recall, but it never reaches the question
    assert rows["unconfirmed"]["caught_pass1"] == 2


async def test_the_report_names_the_flaw_count_and_says_a_small_set_is_small():
    _, _, _, report = await _bench(_names_the_flaws)
    assert report["stages"]["hypothesis"]["small_set"] is True
    table = render(report)
    assert "Small flaw set: hypothesis has 2 seeded flaw(s)" in table
    assert "| hypothesis | 2 (2) |" in table
    assert "no gate was run" in table


# -- the reads --------------------------------------------------------------------------------


class ReadingModel:
    """Reads one record, then answers by calling finish with one finding on the object."""

    max_tokens = 1

    def __init__(self):
        self.sent: list[list[dict[str, Any]]] = []
        self.tools: list[list[str]] = []

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], **_: Any):
        self.sent.append(messages)
        self.tools.append([t.get("function", t).get("name", "") for t in tools])
        if not any(m["role"] == "tool" for m in messages):
            call = ToolCall("r", "read_record", {"name": "cards", "key": "c9"})
            return Reply(tool_calls=(call,), usage=None)
        finding = _finding("candidates.0.statement", OBJECT["candidates"][0]["statement"])
        return Reply(tool_calls=(ToolCall("f", "finish", {"findings": [finding]}),), usage=None)


async def test_the_bench_runs_the_reviewer_with_its_read_tool_and_scores_the_finding():
    reviewed = Reviewed(
        "the Skeptic",
        frozenset({"overclaim"}),
        "Check.",
        "hypotheses",
        10_000,
        {"cards": {"c9": {"card_id": "c9", "quote": "no difference in pay"}}},
    )
    model = ReadingModel()
    result = await review_pass(_host(model), reviewed, OBJECT, None)
    assert model.tools[0] == ["read_record", "finish"]
    assert "no difference in pay" in str(model.sent[-1])  # positive control: the card was read
    assert result.answered and [f.verification for f in result.findings] == ["confirmed"]


def test_a_card_in_the_case_object_replaces_the_stored_card_so_a_seeded_flaw_is_not_undone():
    reviewed = Reviewed("n", frozenset(), "d", "o", 1, {"cards": {"c1": {"v": "clean"}, "c2": {}}})
    case = _case_records(reviewed, {"evidence_cards": [{"card_id": "c1", "v": "edited"}]})
    assert case["cards"]["c1"] == {"card_id": "c1", "v": "edited"} and "c2" in case["cards"]
    assert reviewed.records["cards"]["c1"] == {"v": "clean"}


def test_the_bench_lists_the_records_of_each_stage_and_none_of_execution(committed_objects):
    records = {k: bench_records(STAGES[k], committed_objects) for k in STAGES}
    assert set(records["hypothesis"]) == {"cards"} and records["hypothesis"]["cards"]
    assert set(records["dataset"]) == {"profile"}
    assert set(records["experiment-design"]) == {"findings", "dictionary"}
    assert records["execution"] == {}
    assert reviewed_parts(STAGES["dataset"], committed_objects).records == records["dataset"]
    assert reviewed_parts(STAGES["dataset"]).records == {}


@pytest.mark.parametrize(
    ("outcome", "shown"),
    [
        ({"value": "after", "source": "codebook", "status": "confirmed"}, "confirmed"),
        ({"value": "before", "source": "codebook", "status": "confirmed"}, "not_before_outcome"),
        ({"value": "before", "source": "model", "status": "proposed"}, "proposed"),
    ],
)
def test_the_time_zero_the_bench_shows_reads_the_order_of_exposure_and_outcome(
    tmp_path, outcome, shown
):
    exposure = {"value": "before", "source": "codebook", "status": "confirmed"}
    timeline = {"tiers": ["before", "after"], "columns": {"x": exposure, "y": outcome}}
    (tmp_path / "dataset.snapshot.v1.json").write_text(json.dumps({"timeline": timeline}))
    plan = {
        "hypotheses": [
            {
                "id": "H1",
                "claim_type": "causal",
                "estimand": {"exposure": {"variable": "x"}},
                "protocol": {"time_zero": "intake"},
                "program": {"outcome": ["y"]},
            }
        ]
    }
    assert _time_zero(plan, tmp_path)["H1"]["exposure_time_status"] == shown


def test_the_plan_the_bench_shows_has_the_time_zero_part_the_duty_names(committed_objects):
    shown = base_object(STAGES["experiment-design"], committed_objects)
    assert list(shown)[:2] == ["hypotheses", "time_zero"]
    assert "time_zero" in reviewed_parts(STAGES["experiment-design"]).duty
