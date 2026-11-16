"""The question at the end of a stage: plain words about what the agent did, accept or send back
with a note, a bounded number of rounds, and no question without a present researcher at
``milestones`` or with nothing to review."""

import asyncio
import json
from dataclasses import replace

import pytest
from logos_contract.actions import ActionGroup, ActionType

from logos_engine.context import Answer
from logos_engine.harness import (
    Actor,
    Checkpoint,
    HarnessFinding,
    HarnessTool,
    to_engine_spec,
)
from logos_engine.harness.review import review_words
from logos_engine.harness.stage_review import SEND_BACK, _note_of
from logos_engine.testing import EngineHarness, FakeLLMFactory
from logos_engine.testing.backoff import Backoff

from .toy_engine import GOOD_REPLIES, TOY, TOY_WITH_REVIEW, published, set_greeting_tool

DRAFT = ActionType(name="toy.draft_greeting", group=ActionGroup.object_drafting)
WORDS = "Write the greeting of the report"
MILESTONES = {"presets": {"toy": "milestones"}, "presence": "present"}
NOTE = "Hello and welcome, friend"


def _seen_notes(log: list[str], changes: bool = True):
    async def fix(ctx, ws, findings: list[HarnessFinding]) -> set[str]:
        log.extend(f.evidence for f in findings)
        if changes:
            ws.put("greeting", {"text": findings[0].evidence}, Actor.agent)
        return {"text"} if changes else set()

    return fix


def _spec(
    log: list[str], *, changes: bool = True, drafting: bool = True, stage_review: bool = True
):
    """A toy whose greeting tool is a drafting action: at ``milestones`` it runs and becomes a
    review item. Its fix writes the researcher's note as the greeting."""
    tools = [HarnessTool(set_greeting_tool, DRAFT.name)] if drafting else TOY.tools
    return to_engine_spec(
        replace(
            TOY_WITH_REVIEW,
            tools=tools,
            actions={**TOY.actions, DRAFT.name: DRAFT},
            reviewers=[],
            stage_review=stage_review,
            review_object="greeting",
            fix=_seen_notes(log, changes),
            checkpoints={DRAFT.name: Checkpoint(f"{WORDS}.", "w", "a", "r")},
        )
    )


async def _next_gate(h, run_id, after: str | None = None):
    pause = Backoff()
    async with asyncio.timeout(5):
        while True:
            gate = (await h.state(run_id))["open_gate"]
            if gate and gate["gate_id"] != after:
                return gate
            await pause()


async def _finish(h, run_id):
    await h.wait_phase(run_id, "published")
    await h.wait_delivered(run_id)


def _factory() -> FakeLLMFactory:
    return FakeLLMFactory(tool_replies={"stage": GOOD_REPLIES})


async def _run(tmp_path, spec, answers, policy=MILESTONES, settings=None):
    """Answer each question with the next of ``answers`` (option id, text); return the prompts, the
    gaps, the body and the run directory."""
    prompts: list[str] = []
    async with EngineHarness(spec, tmp_path, client_factory=_factory(), settings=settings) as h:
        run_id = await h.create(mode="light", permission_policy=policy)
        gate = None
        for option, text in answers:
            gate = await _next_gate(h, run_id, gate["gate_id"] if gate else None)
            prompts.append(gate["prompt"])
            reply = await h.answer(
                run_id, gate["gate_id"], action="answer", option_id=option, text=text
            )
            assert reply.status_code == 200, reply.text
        await _finish(h, run_id)
        gaps, body = published(h)
    return prompts, gaps, body


async def test_the_end_of_the_stage_names_the_permissions_only_of_who_set_them(tmp_path):
    [chosen], _, _ = await _run(tmp_path / "chosen", _spec([]), [("approve", None)])
    assert "Your permission settings let the agent act" in chosen
    [unset], _, _ = await _run(tmp_path / "unset", _spec([]), [("approve", None)], policy=None)
    assert "permission settings" not in unset
    assert "Why you are asked: The agent did this work on its own" in unset


def _with_summary(tmp, summary=lambda ws: ["The code says fit."], accepted=None):
    spec = replace(
        TOY_WITH_REVIEW,
        tools=[HarnessTool(set_greeting_tool, DRAFT.name)],
        actions={**TOY.actions, DRAFT.name: DRAFT},
        reviewers=[],
        stage_review=True,
        review_object="greeting",
        fix=_seen_notes([]),
        checkpoints={DRAFT.name: Checkpoint(f"{WORDS}.", "w", "a", "r")},
        stage_review_summary=summary,
        on_stage_accepted=accepted,
    )
    return tmp, to_engine_spec(spec)


async def test_the_summary_of_the_stage_shows_in_the_question_and_only_a_researcher_accepts(
    tmp_path,
):
    accepted: list[str] = []

    def record(ws):
        accepted.append("yes")

    tmp, spec = _with_summary(tmp_path, accepted=record)
    [prompt], _, _ = await _run(tmp, spec, [("approve", None)])
    assert "The code says fit." in prompt and accepted == ["yes"]
    silent: list[str] = []
    tmp, spec = _with_summary(tmp_path / "away", accepted=lambda ws: silent.append("yes"))
    await _run(tmp, spec, [], policy={"presets": {"toy": "milestones"}, "presence": "away"})
    assert silent == []  # no researcher, nothing accepted


async def test_a_note_keeps_the_summary_unaccepted(tmp_path):
    accepted: list[str] = []
    tmp, spec = _with_summary(tmp_path, accepted=lambda ws: accepted.append("yes"))
    await _run(tmp, spec, [(SEND_BACK, NOTE), ("approve", None)])
    assert accepted == ["yes"]  # the last answer accepted; the note alone did not
    accepted.clear()
    tmp, spec = _with_summary(tmp_path / "two", accepted=lambda ws: accepted.append("yes"))
    await _run(tmp, spec, [(SEND_BACK, NOTE), (SEND_BACK, NOTE), (SEND_BACK, NOTE)])
    assert accepted == []


def test_the_summary_is_trimmed_with_the_question_and_keeps_its_first_line():
    from logos_engine.harness.stage_review import question_words

    lines = ["The verdict: fit_with_limits", *[f"- limit {i} " + "x" * 400 for i in range(6)]]
    text = question_words([], [], 0, False, summary=lines)
    assert text.startswith("The verdict: fit_with_limits") and "more" in text and len(text) < 1100


async def test_the_question_opens_once_in_plain_words_and_accept_ends_it(tmp_path):
    prompts, gaps, body = await _run(tmp_path, _spec([]), [("approve", None)])
    assert len(prompts) == 1 and gaps == [] and body == {"greeting": "Hello world"}
    [prompt] = prompts
    assert prompt.startswith("The agent did this for you without asking first:")
    assert f"- {WORDS}" in prompt and "Accept the stage as it is" in prompt
    assert "toy." not in prompt and '{"' not in prompt
    record = json.loads(next(tmp_path.rglob("stage_review.json")).read_text(encoding="utf-8"))
    assert record["accepted"] is True and record["rounds"] == 0


async def test_send_back_passes_the_note_to_revise_and_the_object_changes(tmp_path):
    seen: list[str] = []
    prompts, gaps, body = await _run(tmp_path, _spec(seen), [(SEND_BACK, NOTE), ("approve", None)])
    assert seen == [NOTE] and body == {"greeting": NOTE} and gaps == []
    assert len(prompts) == 2 and "You have sent this stage back 1 time." in prompts[1]
    # the note is kept as the researcher's own put
    saved = json.loads(next(tmp_path.rglob("researcher_notes.v1.json")).read_text("utf-8"))
    assert saved == {"notes": [NOTE]}
    state = json.loads(next(tmp_path.rglob("02-review/agent-harness.json")).read_text("utf-8"))
    assert "researcher_notes" in state["user_puts"]


async def test_the_limit_leaves_the_note_as_a_gap_and_the_run_goes_on(tmp_path):
    seen: list[str] = []
    prompts, gaps, body = await _run(
        tmp_path,
        _spec(seen),
        [(SEND_BACK, "Hello first"), (SEND_BACK, "Hello second")],
        settings={"stage_review_max_rounds": 1},
    )
    assert seen == ["Hello first"] and body == {"greeting": "Hello first"}
    assert "A note you write now is kept as an open gap" in prompts[1]
    assert gaps == ["researcher's note not acted on, no revision is left: Hello second"]


async def test_a_note_that_changes_nothing_is_a_gap(tmp_path):
    seen: list[str] = []
    prompts, gaps, _ = await _run(tmp_path, _spec(seen, changes=False), [(SEND_BACK, NOTE)])
    assert len(prompts) == 1 and seen == [NOTE]
    assert gaps == [f"researcher's note changed nothing: {NOTE}"]


@pytest.mark.parametrize(
    "policy",
    [
        {"presets": {"toy": "milestones"}, "presence": "away"},
        {"presets": {"toy": "autopilot"}, "presence": "present"},
    ],
)
async def test_no_question_when_away_or_at_autopilot_and_nothing_is_accepted(tmp_path, policy):
    async with EngineHarness(_spec([]), tmp_path, client_factory=_factory()) as h:
        run_id = await h.create(mode="light", permission_policy=policy)
        await _finish(h, run_id)
        assert h.platform.of_type("toy.ask_user") == []
    assert not list(tmp_path.rglob("stage_review.json"))


async def test_co_work_asks_per_action_and_no_stage_question(tmp_path):
    policy = {"presets": {"toy": "co_work"}, "presence": "present"}
    async with EngineHarness(_spec([]), tmp_path, client_factory=_factory()) as h:
        run_id = await h.create(mode="light", permission_policy=policy)
        gate = await _next_gate(h, run_id)
        assert gate["prompt"].startswith(f"Decision: {WORDS}")  # asked before the action
        await h.answer(run_id, gate["gate_id"], action="answer", option_id="approve")
        await _finish(h, run_id)
        asked = h.platform.of_type("toy.ask_user")
    assert len(asked) == 1 and not list(tmp_path.rglob("stage_review.json"))


async def test_a_stage_that_does_not_opt_in_asks_nothing(tmp_path):
    async with EngineHarness(
        _spec([], stage_review=False), tmp_path, client_factory=_factory()
    ) as h:
        run_id = await h.create(mode="light", permission_policy=MILESTONES)
        await _finish(h, run_id)
        assert h.platform.of_type("toy.ask_user") == []
    assert not list(tmp_path.rglob("stage_review.json"))


async def test_a_stage_with_nothing_to_review_asks_nothing(tmp_path):
    async with EngineHarness(_spec([], drafting=False), tmp_path, client_factory=_factory()) as h:
        run_id = await h.create(mode="light", permission_policy=MILESTONES)
        await _finish(h, run_id)
        assert h.platform.of_type("toy.ask_user") == []


async def test_a_repeated_action_is_one_line_with_its_count(tmp_path):
    from logos_engine.harness.actions import InboxItem, InboxKind
    from logos_engine.harness.stage_review import done_lines

    def item(action: str, kind: InboxKind = InboxKind.review_batch) -> InboxItem:
        return InboxItem(
            id="i", kind=kind, action=action, object_ref="", question="q", options=[],
            recommended="approve", why="w",
        )  # fmt: skip

    lines = done_lines(
        [item("toy.a"), item("toy.a"), item("toy.b_c"), item("toy.d", InboxKind.question)],
        {"toy.a": Checkpoint("Do a thing.", "w", "a", "r")},
    )
    assert lines == ["Do a thing (2 times)", "b c"]


@pytest.mark.parametrize(
    ("option", "text", "note"),
    [
        ("approve", "", None),
        ("approve", "typed anyway", None),
        (SEND_BACK, "change it", "change it"),
        (SEND_BACK, "", "The researcher sent the stage back and did not say what to change."),
        ("other", "typed answer", "typed answer"),
        ("other", "", None),
    ],
)
def test_which_answers_send_the_stage_back(option, text, note):
    answer = Answer(option_id=option, label=option, text=text, by="researcher")
    assert _note_of(answer) == note


def test_open_problems_are_followed_by_the_sentence_that_asks_the_researcher_to_check_them():
    from logos_engine.harness.review import CHECK_THE_FINDINGS
    from logos_engine.harness.stage_review import question_words

    with_risks = question_words(["Do a thing"], ["The plan is wrong."], 0, False).splitlines()
    assert with_risks[with_risks.index("- The plan is wrong.") + 1] == CHECK_THE_FINDINGS
    assert CHECK_THE_FINDINGS not in question_words(["Do a thing"], [], 0, False)


def test_an_item_the_agent_could_not_finish_is_in_the_question_and_the_answer_is_recorded():
    from logos_engine.harness.actions import InboxItem, InboxKind
    from logos_engine.harness.contract import ItemState, ItemStatus
    from logos_engine.harness.journal import HarnessState, Journal, StageReview
    from logos_engine.harness.stage_review import _unmet, question_words

    state = HarnessState(
        status={"search_log": ItemStatus(key="search_log", state=ItemState.needs_you)},
        inbox=[
            InboxItem(
                id="i", kind=InboxKind.needs_you, action="toy.repair", object_ref="search_log",
                question="The search is not finished.", options=[],
                recommended="fix", why="w",
            )
        ],
    )  # fmt: skip
    review = StageReview()
    unmet = _unmet(Journal(None, state, persist=False), review)  # type: ignore[arg-type]
    assert list(unmet) == ["search_log"]
    text = question_words([], [], 0, False, list(unmet.values()))
    assert "The search is not finished." in text
    assert "leaves them as gaps" in text
    review.item_answers["search_log"] = "left as a gap"
    assert _unmet(Journal(None, state, persist=False), review) == {}  # type: ignore[arg-type]


# -- the words the researcher reads ----------------------------------------------------------

INTERNAL_KEYS = ("cleaning_recipe", "set_missing_codes", "cannot_repair", "write_recipe_step")


def _leaks(text: str) -> list[str]:
    return [key for key in INTERNAL_KEYS if key in text] + (["κ"] if "κ" in text else [])


def _stuck_question(note: str, missing: str, label: str = "the cleaning recipe") -> str:
    """The text the researcher reads for one item the agent handed over, as the stage review
    shows it next to the actions the agent did and the open problems."""
    from logos_contract.actions import PermissionPolicy

    from logos_engine.harness import ActionPipeline, InboxKind, Workspace
    from logos_engine.harness.stage_review import question_words

    from .toy_engine import ToyCtx

    ctx = ToyCtx([])
    pipeline = ActionPipeline(
        ctx,
        Workspace(ctx),
        PermissionPolicy(),
        "toy",
        [],
        lambda: None,
        internal_names=INTERNAL_KEYS,
    )
    pipeline.add_needs_you("cleaning_recipe", label, note, missing, "The agent gave up.")
    (item,) = [i for i in pipeline.inbox() if i.kind is InboxKind.needs_you]
    assert item.object_ref == "cleaning_recipe"  # the key stays for the log
    return item.question + "\n" + question_words(["Do a thing"], [], 0, False, [item.question])


def test_the_note_limit_cuts_a_note_at_a_word_and_the_content_limit_the_call():
    from logos_contract.actions import PermissionPolicy

    from logos_engine.harness import ActionPipeline, Workspace

    from .toy_engine import ToyCtx

    ctx = ToyCtx([])
    short = ActionPipeline(
        ctx, Workspace(ctx), PermissionPolicy(), "toy", [], lambda: None, note_limit=40
    )
    short.add_needs_you(
        "k", "the search", "The abstracts were not read for most of the papers.", "", "c"
    )
    question = short.inbox()[0].question
    assert question.endswith("...") and len(question.split("reported: ")[1]) <= 40
    roomy = ActionPipeline(ctx, Workspace(ctx), PermissionPolicy(), "toy", [], lambda: None)
    roomy.add_needs_you(
        "k", "the search", "The abstracts were not read for most of the papers.", "", "c"
    )
    assert "most of the papers." in roomy.inbox()[0].question


def _asked_with_gap(gap: str) -> str:
    from logos_contract.actions import PermissionPolicy

    from logos_engine.harness import ActionPipeline, Workspace

    from .toy_engine import ToyCtx

    ctx = ToyCtx([])
    pipeline = ActionPipeline(
        ctx,
        Workspace(ctx),
        PermissionPolicy(),
        "toy",
        [],
        lambda: None,
        internal_names=INTERNAL_KEYS,
    )
    hidden = "set_missing_codes is refused"
    pipeline.add_needs_you("k", "the recipe", hidden, hidden, "The agent gave up.", plain_gap=gap)
    return pipeline.inbox()[0].question


def test_a_stage_that_says_what_is_missing_replaces_the_notes_it_cannot_show():
    question = _asked_with_gap("Two columns have values that break a rule: say if they are wrong.")
    assert "What is missing: Two columns have values" in question
    assert "terms of the code" not in question
    assert _leaks(question) == []


def test_a_stage_with_nothing_to_say_keeps_the_sentence_every_stage_has_today():
    """Positive control of the test above: the same notes without a sentence from the stage."""
    assert "terms of the code" in _asked_with_gap("")


def test_the_matcher_finds_an_internal_key_when_one_is_present():
    old = "Item cleaning_recipe is not met: set_missing_codes is refused; kappa κ=0.65"
    assert _leaks(old) == ["cleaning_recipe", "set_missing_codes", "κ"]
    assert _leaks("The cleaning recipe is not finished.") == []


def test_a_model_reason_with_a_word_of_the_code_never_reaches_the_researcher():
    text = _stuck_question(
        "set_missing_codes is refused; the task is specifically to repair stopping",
        "step 2 (set_missing_codes on credits) is refused",
    )
    assert _leaks(text) == []
    assert "The cleaning recipe is not finished." in text
    assert "What the agent reported" not in text and "What is missing" not in text
    assert "use terms of the code, so they are not shown here" in text


def test_a_note_that_names_a_column_or_a_word_of_the_data_reaches_the_researcher():
    """A column named in snake_case and the words "survey items" are the data's, not the code's."""
    note = "The survey items of job_sat have no documentation, so their order is a guess."
    text = _stuck_question(note, "")
    assert f"What the agent reported: {note}" in text
    assert "terms of the code" not in text


def test_a_note_that_names_a_tool_of_the_stage_still_stays_in_the_log():
    """Positive control of the test above: the same note with a tool name of the harness."""
    text = _stuck_question("job_sat needs set_missing_codes before its order is read.", "")
    assert "What the agent reported" not in text and _leaks(text) == []
    assert "use terms of the code, so they are not shown here" in text


def test_a_plain_model_reason_shows_behind_a_prefix_that_names_the_agent():
    text = _stuck_question("No tool can write a greeting in this language.", "")
    assert "What the agent reported: No tool can write a greeting in this language." in text
    assert _leaks(text) == []


def test_the_end_question_stays_near_a_thousand_characters_and_keeps_its_options_text():
    from logos_engine.harness.stage_review import question_words

    lines = [f"Do thing number {n} on your data ({n} times)" for n in range(7)]
    risks = ["The cited card says something else than the claim. " * 6] * 5
    unmet = ["The screening is not finished. What the agent reported: " + "agreement " * 30] * 2
    text = question_words(lines, risks, 0, False, unmet)
    assert len(text) <= 1000
    assert text.endswith("send it back with a note that says what to change.")


def test_a_squeezed_open_item_drops_its_whole_note_and_keeps_the_plain_sentence():
    from logos_engine.harness.stage_review import question_words

    note = "Screening was done on titles only. " + "The abstracts were not read. " * 8
    plain = "The check that the search found enough is not finished."
    unmet = [f"{plain} What the agent reported: {note}"]
    risks = ["A finding long enough to push the question over its budget. " * 6] * 3
    squeezed = question_words(["Do a thing"], risks, 0, False, unmet)
    assert len(squeezed) <= 1000
    assert "- The check that the search found enough is not finished.\n" in squeezed
    assert "Screening" not in squeezed
    roomy = question_words(
        [],
        [],
        0,
        False,
        ["The screening is not finished. What the agent reported: Titles only."],
    )
    assert "What the agent reported: Titles only." in roomy


def test_a_long_finding_in_the_end_question_is_cut_at_a_sentence_end():
    from logos_engine.harness.stage_review import question_words

    risk = (
        "The quote names another group. "
        + "It also says something about a later year, which is a different claim " * 4
    )
    text = question_words(["Do a thing"], [risk], 0, False)
    assert "- The quote names another group.\n" in text


def test_a_question_shows_three_findings_cut_at_a_sentence_and_counts_the_rest() -> None:
    first = "The quote does not name this population. " + "It says more about another group. " * 9
    found = [{"failure_scenario": first, "fix": "narrow the claim"} for _ in range(5)]
    text = review_words({"found": found}, {})
    assert text.count("- The quote does not name this population.") == 3
    assert "- and 2 more, kept with the known risks" in text
    shown = [line for line in text.splitlines() if line.startswith("- The")]
    assert all(len(line) <= 300 for line in shown)
    assert all(". A change that would help: narrow the claim" in line for line in shown)
