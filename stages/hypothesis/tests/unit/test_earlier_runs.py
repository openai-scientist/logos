"""The stage that chooses what to study knows what the researcher's earlier runs on this file asked
and found: it keeps the earlier results for the agent, shows the researcher which selected claims
repeat an earlier one and what that one found, and uses the researcher's earlier answers to its
questions in place of asking again, until the researcher says to change them."""

from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace
from typing import Any

import pytest
from logos_contract import EarlierResult, Inputs, PriorUnseal
from logos_contract.actions import PermissionPolicy, Presence
from logos_contract.artifacts import ANSWER_KEPT, PROJECT_VIEWS, EarlierAnswer, ProjectViews
from logos_contract.base import InteractionMode
from logos_contract.runs import ArtifactRef
from logos_engine import InputFile
from logos_engine.context import Answer
from logos_engine.harness import Actor, Workspace, bound_workspace

from logos_hypothesis import ask_again, earlier, gap_choice, gaps
from logos_hypothesis.engine import build_harness
from logos_hypothesis.hypotheses import SelectArgs
from logos_hypothesis.student_claim import KEY, SKIP, STATE, ask_claim, claim_word
from tests.unit.test_gaps import on_pairs
from tests.unit.test_student_claim import CLAIM, agent_claim, describe, stated, workspace

TOPIC = "How does the work setting relate to job satisfaction?"
KEPT = f"hypothesis.{ANSWER_KEPT}"
RESULT = EarlierResult(
    run_id="run-aaaaaaaa-1",
    hypothesis_id="H1",
    claim_key="remote|satisfaction|>0",
    exposure=["RemoteWork"],
    outcome=["JobSat"],
    verdict="supported",
    assessment="supported",
    metric="mean_difference",
    estimate=0.45678,
    ci_low=0.12,
    ci_high=0.79,
    headline="A clear difference. Association only.",
    next_step="replicate",
    same_rows=True,
)


def _views(folder, *answers: EarlierAnswer) -> InputFile:
    body = ProjectViews(run_id="this-run", earlier_answers=list(answers))
    content = json.dumps(body.model_dump(mode="json", by_alias=True)).encode()
    path = folder / "views.json"
    path.write_bytes(content)
    ref = ArtifactRef(
        artifact_id="views",
        schema=PROJECT_VIEWS,
        version=1,
        sha256=hashlib.sha256(content).hexdigest(),
        download_url="http://platform.test/v",
    )
    return InputFile(ref=ref, path=path)


def answered(topic: str, word: str, question: str = TOPIC) -> EarlierAnswer:
    return EarlierAnswer(
        topic=topic,
        column=topic,
        word=word,
        run_id="run-bbbbbbbb-2",
        record_id="rec-1",
        question=question,
    )


class Ctx:
    """A run context with the Platform's inputs, the project views and a list of answers."""

    engine_key = "hypothesis"

    def __init__(
        self,
        folder,
        answers: list[Answer] | None = None,
        earlier_answers: list[EarlierAnswer] | None = None,
        results: list[EarlierResult] | None = None,
        prior: list[PriorUnseal] | None = None,
        presence: Presence = Presence.present,
    ) -> None:
        self.answers = list(answers or [])
        self.asked: list[str] = []
        self.emitted: list[tuple[str, dict[str, Any]]] = []
        self.request = SimpleNamespace(
            permission_policy=PermissionPolicy(presence=presence),
            interaction_mode=InteractionMode.light,
            stage_key="hypothesis",
            inputs=Inputs(earlier_results=results or [], prior_unseals=prior or []),
        )
        self.views = _views(folder, *earlier_answers) if earlier_answers else None

    def input(self, schema: str):
        return self.views if schema == PROJECT_VIEWS else None

    def ask(self, text, options, recommended, why, *, counted=True):
        self.asked.append(text)
        return self.answers.pop(0)

    async def ask_async(self, text, options, recommended, why, *, counted=True):
        return self.ask(text, options, recommended, why, counted=counted)

    def assume(self, text, options, default, reason):
        return default

    def emit(self, event_type, payload, message, check=True):
        self.emitted.append((event_type, payload))


def researcher(option: str, **params: Any) -> Answer:
    return Answer(option_id=option, label=option, text="", by="researcher", params=params)


def asked_on(ws: Workspace, topic: str = TOPIC) -> Workspace:
    ws.put("question", {"topic": topic, "domains": [], "constraints": []}, Actor.code)
    return ws


# -- the earlier results ------------------------------------------------------------------------


def test_a_first_run_keeps_nothing_and_its_selection_names_no_earlier_run(tmp_path):
    ws = workspace()
    earlier.prelude_earlier(Ctx(tmp_path), ws)
    stated(ws)
    assert ws.get(earlier.EARLIER) is None
    assert "Your earlier runs" not in describe(ws, SelectArgs(ids=["H1"], primary="H1"))


def test_the_earlier_results_are_kept_and_the_agent_reads_them_through_one_view(tmp_path):
    prior = PriorUnseal(
        claim_key="k", claim_scope="", run_ids=[RESULT.run_id], count=3, other_owner_count=2
    )
    ws = workspace()
    earlier.prelude_earlier(Ctx(tmp_path, results=[RESULT], prior=[prior]), ws)
    view = earlier.agent_view(ws, ws.get(earlier.EARLIER))
    (one,) = view["results"]
    assert one["found"] == (
        "supported, mean_difference 0.457 [0.12, 0.79]; next step it named: replicate"
    )
    assert (one["exposure"], one["outcome"], one["headline"]) == (
        ["RemoteWork"],
        ["JobSat"],
        RESULT.headline,
    )
    assert view["your_earlier_runs"] == 1 and view["other_owners_runs_at_least"] == 2
    assert "the same file gives the same confirmation rows" in view["rows"]
    assert "exploratory" in view["what_a_claim_chosen_now_is_worth"]
    assert build_harness().agent_views[earlier.EARLIER] is earlier.agent_view


@pytest.mark.parametrize(
    ("same", "words"),
    [(True, "same confirmation rows"), (False, "not the split"), (None, "not known")],
)
def test_the_rows_are_said_to_be_the_same_other_or_unknown(tmp_path, same, words):
    ws = workspace()
    result = RESULT.model_copy(update={"same_rows": same})
    earlier.prelude_earlier(Ctx(tmp_path, results=[result]), ws)
    assert words in earlier.rows_words(ws)


def test_a_result_the_report_does_not_hold_is_said_so(tmp_path):
    empty = RESULT.model_copy(
        update={"verdict": None, "assessment": None, "estimate": None, "next_step": None}
    )
    assert earlier.found_words(empty.model_dump(mode="json")) == (
        "no report of that run holds a result"
    )


def test_the_selection_shows_which_claim_repeats_an_earlier_one_and_what_it_found(tmp_path):
    ws = workspace()
    earlier.prelude_earlier(Ctx(tmp_path, results=[RESULT]), ws)
    stated(ws)  # H1: RemoteWork -> JobSat, the columns of the earlier claim
    agent_claim(ws)  # H2: OrgSize -> JobSat, a new claim
    text = describe(ws, SelectArgs(ids=["H1", "H2"], primary="H1"))
    assert "Your earlier runs on this file and what they found:" in text
    assert (
        "- H1 repeats a claim of your run run-aaaa (1 earlier test of these columns): it found "
        "supported, mean_difference 0.457 [0.12, 0.79]; next step it named: replicate." in text
    )
    assert "- H2 is a new claim, chosen after those results were seen." in text
    assert "the design stage labels it exploratory" in text


# -- the researcher's earlier answers -----------------------------------------------------------


def test_an_earlier_skip_to_the_same_question_is_used_and_not_asked_again(tmp_path):
    ws = asked_on(workspace())
    ctx = Ctx(tmp_path, earlier_answers=[answered(earlier.CLAIM_TOPIC, SKIP)])
    ask_claim(ctx, ws)  # type: ignore[arg-type]
    assert ctx.asked == [] and ws.get(KEY)["status"] == "skipped"
    assert earlier.carried_of(ws)["claim"]["word"] == "no claim stated (you skipped it)"
    lines = "\n".join(earlier.carried_lines(ws))
    assert "your claim: no claim stated (you skipped it), your answer in an earlier run" in lines
    assert "reject and say which" in lines


def test_an_earlier_answer_to_another_question_is_not_used(tmp_path):
    ws = asked_on(workspace())
    earlier_one = answered(earlier.CLAIM_TOPIC, SKIP, question="Another question")
    ctx = Ctx(tmp_path, [researcher(SKIP)], earlier_answers=[earlier_one])
    ask_claim(ctx, ws)  # type: ignore[arg-type]
    assert len(ctx.asked) == 1 and earlier.carried_of(ws) == {}


def test_an_earlier_stated_claim_is_used_and_one_off_the_dictionary_is_asked(tmp_path):
    ws = asked_on(workspace())
    ctx = Ctx(tmp_path, earlier_answers=[answered(earlier.CLAIM_TOPIC, claim_word(CLAIM))])
    ask_claim(ctx, ws)  # type: ignore[arg-type]
    assert ctx.asked == [] and ws.get(KEY) == {"status": "stated", **CLAIM}
    gone = claim_word({**CLAIM, "exposure": "NoSuchColumn"})
    ws = asked_on(workspace())
    ctx = Ctx(tmp_path, [researcher(SKIP)], earlier_answers=[answered("claim", gone)])
    ask_claim(ctx, ws)  # type: ignore[arg-type]
    assert len(ctx.asked) == 1


def test_the_researchers_own_answer_is_kept_for_the_next_run_and_an_away_one_is_not(tmp_path):
    ws = asked_on(workspace())
    ctx = Ctx(tmp_path, [researcher(STATE, **CLAIM)])
    ask_claim(ctx, ws)  # type: ignore[arg-type]
    assert ctx.emitted == [
        (KEPT, {"topic": "claim", "column": "claim", "word": claim_word(CLAIM), "question": TOPIC})
    ]
    ctx = Ctx(tmp_path, [researcher(SKIP)])
    ask_claim(ctx, asked_on(workspace()))  # type: ignore[arg-type]
    assert [p["word"] for _, p in ctx.emitted] == [SKIP]
    away = Ctx(tmp_path, presence=Presence.away)
    ask_claim(away, asked_on(workspace()))  # type: ignore[arg-type]
    assert away.emitted == []


def test_an_earlier_choice_of_gaps_is_used_by_its_rule_or_its_columns(tmp_path):
    ws = asked_on(on_pairs())
    ranked = gaps.candidates(ws)["ranked"]
    top = Ctx(tmp_path, earlier_answers=[answered(earlier.GAPS_TOPIC, gap_choice.TOP)])
    assert gap_choice.carried_choice(top, ws, ranked, []) == [ranked[0]["id"]]  # type: ignore[arg-type]
    second = f"pairs:{ranked[1]['exposure_column']}|{ranked[1]['outcome_column']}"
    named = Ctx(tmp_path, earlier_answers=[answered(earlier.GAPS_TOPIC, second)])
    assert gap_choice.carried_choice(named, ws, ranked, []) == [ranked[1]["id"]]  # type: ignore[arg-type]
    assert earlier.carried_of(ws)["gaps"]["word"] == "the gaps on Staff -> JobSat"
    # positive control: a pair this run did not find, or the question rule with no pair of the
    # question, is asked
    lost = Ctx(tmp_path, earlier_answers=[answered(earlier.GAPS_TOPIC, "pairs:Gone|JobSat")])
    assert gap_choice.carried_choice(lost, ws, ranked, []) is None  # type: ignore[arg-type]
    rule = Ctx(tmp_path, earlier_answers=[answered(earlier.GAPS_TOPIC, gap_choice.QUESTION)])
    assert gap_choice.carried_choice(rule, ws, ranked, []) is None  # type: ignore[arg-type]


async def test_a_used_choice_of_gaps_asks_nothing_and_a_new_one_is_kept(tmp_path, monkeypatch):
    async def explained(ctx: Any, ws: Workspace, gap: dict[str, Any]) -> dict[str, Any]:
        return {"gap_id": gap["id"], "exposure": gap["exposure"], "outcome": gap["outcome"]}

    monkeypatch.setattr(gap_choice, "_explain", explained)
    ws = asked_on(on_pairs())
    ctx = Ctx(tmp_path, earlier_answers=[answered(earlier.GAPS_TOPIC, gap_choice.TOP)])
    with bound_workspace(ws):
        await gap_choice._choose(ctx, gap_choice._NoArgs())  # type: ignore[arg-type]
    assert ctx.asked == [] and ws.get(gaps.SELECTED)["by"] == "researcher"
    ws = asked_on(on_pairs())
    ctx = Ctx(tmp_path, [researcher(gap_choice.CHOOSE, ids=["G2"])])
    with bound_workspace(ws):
        await gap_choice._choose(ctx, gap_choice._NoArgs())  # type: ignore[arg-type]
    assert len(ctx.asked) == 1
    assert [p["word"] for _, p in ctx.emitted] == ["pairs:Staff|JobSat"]


async def test_asked_again_the_claim_shows_the_earlier_answer_and_replaces_the_students(tmp_path):
    ws = asked_on(workspace())
    stated(ws)
    agent_claim(ws)
    ctx = Ctx(tmp_path, [researcher(SKIP)])
    with bound_workspace(ws):
        refused = await ask_again._ask_again(ctx, ask_again.AskAgainArgs(topic="claim"))  # type: ignore[arg-type]
    assert "error" in refused and ctx.asked == []  # nothing was used, so nothing is asked again
    earlier.note_carried(ctx, ws, "claim", answered("claim", claim_word(CLAIM)), "the old claim")  # type: ignore[arg-type]
    with bound_workspace(ws):
        done = await ask_again._ask_again(ctx, ask_again.AskAgainArgs(topic="claim"))  # type: ignore[arg-type]
    assert "You answered the old claim in an earlier run" in ctx.asked[0]
    assert "It is asked again so you can keep it or change it." in ctx.asked[0]
    assert done == {"claim": "skipped", "changed": ["H1"]}
    assert [h["id"] for h in ws.get("hypotheses")] == ["H2"] and earlier.carried_of(ws) == {}


async def test_asked_again_a_new_claim_takes_the_students_place_under_its_id(tmp_path):
    ws = asked_on(workspace())
    stated(ws)
    agent_claim(ws)
    ctx = Ctx(tmp_path, [researcher(STATE, **{**CLAIM, "exposure": "OrgSize"})])
    earlier.note_carried(ctx, ws, "claim", answered("claim", claim_word(CLAIM)), "the old claim")  # type: ignore[arg-type]
    with bound_workspace(ws):
        await ask_again._ask_again(ctx, ask_again.AskAgainArgs(topic="claim"))  # type: ignore[arg-type]
    by_id = {h["id"]: h for h in ws.get("hypotheses")}
    assert sorted(by_id) == ["H1", "H2"]
    assert by_id["H1"]["variables"]["exposure"] == ["OrgSize"]
