"""Cards: the quote and number checks, the extraction tool with a repaired answer, the check."""

import json
import threading
from typing import Any

import pytest
from logos_engine import UsageMeter
from logos_engine.agent import Reply
from logos_engine.budget import TokenBudget
from logos_engine.harness import Actor, Workspace, bound_workspace
from logos_engine.host import claim
from logos_engine.testing import tool_reply

from logos_hypothesis.evidence.cards import (
    EXTRACT,
    CardDraft,
    card_problems,
    card_tools,
    check_cards,
    numbers_in,
)
from logos_hypothesis.evidence.models import (
    Card,
    Concept,
    Effect,
    Peco,
    Protocol,
    Quoted,
    Record,
    Screening,
    ScreeningDecision,
)
from logos_hypothesis.settings import HypothesisSettings

ABSTRACT = (
    "We surveyed 1,234 developers in remote and office settings. Remote work was associated "
    "with higher job satisfaction (odds ratio 1.42, 95% CI 1.10-1.83). Pay decreased by 0.3 "
    "standard deviations, and the share of remote staff was 25%."
)
EXPOSURES, OUTCOMES = {"remote"}, {"satisfaction", "pay"}
PROTOCOL = Protocol(
    version=1,
    question="Does remote work change satisfaction and pay?",
    peco=Peco(population="developers", exposure="remote", comparator="office", outcome="outcomes"),
    exposures=[Concept(key="remote", label="Remote work")],
    outcomes=[
        Concept(key="satisfaction", label="Job satisfaction"),
        Concept(key="pay", label="Pay"),
    ],
    inclusion=["empirical"],
    exclusion=["editorial"],
    sources=["openalex"],
    search_strings=["remote work"],
    locked=True,
)


def _effect(**kw: Any) -> Effect:
    base: dict[str, Any] = {
        "exposure": "remote",
        "outcome": "satisfaction",
        "measure": "odds ratio",
        "value": 1.42,
        "ci_low": 1.10,
        "ci_high": 1.83,
        "direction": "positive",
        "quote": "higher job satisfaction (odds ratio 1.42, 95% CI 1.10-1.83)",
    }
    return Effect(**{**base, **kw})


def _card(**kw: Any) -> Card:
    base: dict[str, Any] = {
        "card_id": "card-r1",
        "record_id": "r1",
        "population": Quoted(value="developers", quote="We surveyed 1,234 developers"),
        "effects": [_effect()],
    }
    return Card(**{**base, **kw})


# -- numbers_in -----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("effect 0.25 here", [0.25]),
        ("effect .25 here", [0.25]),
        ("a change of -0.3", [-0.3]),
        ("a change of −0.3", [-0.3]),
        ("n = 1,234 people", [1234.0]),
        ("25% of staff", [25.0]),
        ("odds ratio 1.42, 95% CI 1.10-1.83", [1.42, 95.0, 1.10, 1.83]),
        ("no numbers at all", []),
    ],
)
def test_numbers_in_reads_each_number_format(text, expected):
    assert numbers_in(text) == pytest.approx(expected)


# -- card_problems --------------------------------------------------------------------------------


def test_a_backed_card_has_no_problems():
    assert card_problems(_card(), ABSTRACT, EXPOSURES, OUTCOMES) == []


def test_a_value_without_a_quote_is_a_problem():
    card = _card(setting=Quoted(value="remote and office"))
    assert card_problems(card, ABSTRACT, EXPOSURES, OUTCOMES) == [
        "setting has a value but no quote from the abstract"
    ]


def test_a_quote_without_a_value_is_a_problem():
    card = _card(setting=Quoted(quote="in remote and office settings"))
    assert (
        "setting has a quote but no value" in card_problems(card, ABSTRACT, EXPOSURES, OUTCOMES)[0]
    )


def test_a_field_quote_not_in_the_abstract_is_a_problem():
    card = _card(design=Quoted(value="cohort", quote="a prospective cohort of developers"))
    [problem] = card_problems(card, ABSTRACT, EXPOSURES, OUTCOMES)
    assert problem.startswith("design quote") and "not in the abstract" in problem


def test_a_quote_differing_only_in_case_and_space_still_matches():
    card = _card(population=Quoted(value="developers", quote="WE  surveyed 1,234\ndevelopers"))
    assert card_problems(card, ABSTRACT, EXPOSURES, OUTCOMES) == []


def test_an_effect_quote_not_in_the_abstract_is_a_problem():
    card = _card(effects=[_effect(quote="odds ratio 3.0 for satisfaction")])
    [problem] = card_problems(card, ABSTRACT, EXPOSURES, OUTCOMES)
    assert problem.startswith("effect 1: quote") and "not in the abstract" in problem


def test_a_value_missing_from_its_quote_names_the_number():
    card = _card(effects=[_effect(value=0.42)])
    assert card_problems(card, ABSTRACT, EXPOSURES, OUTCOMES) == [
        "effect 1: value 0.42 is not in its quote"
    ]


def test_a_missing_interval_bound_names_the_bound():
    card = _card(effects=[_effect(ci_low=1.05, ci_high=1.9)])
    assert card_problems(card, ABSTRACT, EXPOSURES, OUTCOMES) == [
        "effect 1: ci_low 1.05 is not in its quote",
        "effect 1: ci_high 1.9 is not in its quote",
    ]


def test_a_negative_value_matches_a_quote_that_says_decreased_by():
    quote = "Pay decreased by 0.3 standard deviations"
    card = _card(
        effects=[_effect(outcome="pay", value=-0.3, ci_low=None, ci_high=None, quote=quote)]
    )
    assert card_problems(card, ABSTRACT, EXPOSURES, OUTCOMES) == []


def test_a_percent_value_matches_the_number_before_the_sign():
    quote = "the share of remote staff was 25%"
    card = _card(effects=[_effect(value=25, ci_low=None, ci_high=None, quote=quote)])
    assert card_problems(card, ABSTRACT, EXPOSURES, OUTCOMES) == []


def test_an_outcome_used_as_exposure_is_refused():
    card = _card(effects=[_effect(exposure="satisfaction", outcome="remote")])
    problems = card_problems(card, ABSTRACT, EXPOSURES, OUTCOMES)
    assert "exposure 'satisfaction' is not an exposure key" in problems[0]
    assert "outcome 'remote' is not an outcome key" in problems[1]


def test_unknown_concept_keys_are_listed_with_the_valid_ones():
    card = _card(effects=[_effect(exposure="sleep", outcome="mood")])
    problems = card_problems(card, ABSTRACT, EXPOSURES, OUTCOMES)
    assert len(problems) == 2
    assert "exposure 'sleep' is not an exposure key" in problems[0]
    assert "['remote']" in problems[0]
    assert "outcome 'mood'" in problems[1]


# -- the tool -------------------------------------------------------------------------------------


class _LLM:
    max_tokens = 1

    def __init__(self, replies: list[Reply]):
        self.replies = replies
        self.calls = 0
        self.sent: list[list[dict[str, Any]]] = []

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], **_: Any):
        self.sent.append(json.loads(json.dumps(messages, default=str)))
        reply = self.replies[min(self.calls, len(self.replies) - 1)]
        self.calls += 1
        return reply


class _Ctx:
    """What ``run_call`` uses from a run context, with a scripted model."""

    engine_key = "hypothesis"

    def __init__(self, replies: list[Reply]):
        self.llm = _LLM(replies)
        self.budget = TokenBudget(1_000_000, name="stage")
        self.usage = UsageMeter(budget=self.budget)
        # extraction is tested alone; test_support.py covers the support check
        self.settings = HypothesisSettings(check_quote_support=False)
        self.writes: dict[str, Any] = {}
        self._keys: dict[str, int] = {}
        self._lock = threading.Lock()

    @property
    def llm_calls(self) -> int:
        return self.llm.calls

    def llm_tools(self, role: str) -> _LLM:
        return self.llm

    def claim_key(self, key: str) -> str:
        return claim(self._keys, self._lock, key)

    def agent_logs(self) -> None:
        return None

    def checkpoint(self) -> None:
        return None

    def write(self, name: str, value: Any) -> None:
        self.writes[name] = value

    def emit(self, *_: Any, **__: Any) -> None:
        return None


def _screening(record_id: str, include: bool) -> dict[str, Any]:
    decision = ScreeningDecision(
        record_id=record_id,
        screener="first",
        include=include,
        score=0.9 if include else 0.1,
        reason=None if include else "wrong_population",
    )
    return Screening(
        record_id=record_id,
        decisions=[decision],
        near_threshold=False,
        include=include,
        reason=decision.reason,
    ).model_dump(mode="json")


def _workspace(ctx: _Ctx) -> Workspace:
    ws = Workspace(ctx)
    ws.put("protocol", PROTOCOL.model_dump(mode="json"), Actor.code)
    records = [
        Record(record_id="r1", title="Remote work study", abstract=ABSTRACT, found_in_round=1),
        Record(record_id="r2", title="Other study", abstract=ABSTRACT, found_in_round=1),
        Record(record_id="r3", title="Excluded study", abstract=ABSTRACT, found_in_round=1),
    ]
    ws.put("records", [r.model_dump(mode="json") for r in records], Actor.code)
    ws.put(
        "screening",
        [_screening("r1", True), _screening("r2", True), _screening("r3", False)],
        Actor.code,
    )
    return ws


def _draft(**kw: Any) -> dict[str, Any]:
    draft = CardDraft(
        population=Quoted(value="developers", quote="We surveyed 1,234 developers"),
        effects=[_effect()],
    )
    return {**draft.model_dump(mode="json"), **kw}


async def _run_tool(ctx: _Ctx, ws: Workspace, **args: Any) -> dict[str, Any]:
    [harness_tool] = card_tools()
    assert harness_tool.action == EXTRACT.name
    tool = harness_tool.tool
    with bound_workspace(ws):
        return await tool.run(ctx, tool.args(**args))


async def test_extraction_repairs_a_rejected_first_answer_and_stores_the_card():
    bad = _draft(effects=[_effect(value=0.42).model_dump(mode="json")])
    ctx = _Ctx([tool_reply(("finish", bad)), tool_reply(("finish", _draft()))])
    ws = _workspace(ctx)
    result = await _run_tool(ctx, ws, record_ids=["r1"])
    assert result == {"extracted": ["card-r1"], "failed": []}
    assert ctx.llm.calls == 2
    assert "value 0.42 is not in its quote" in json.dumps(ctx.llm.sent[1])
    [stored] = ws.get("cards")
    assert (stored["card_id"], stored["record_id"], stored["scope"]) == (
        "card-r1",
        "r1",
        "abstract",
    )
    assert stored["effects"][0]["value"] == 1.42


async def test_extraction_with_no_ids_covers_included_records_without_a_card():
    ctx = _Ctx([tool_reply(("finish", _draft()))])
    ws = _workspace(ctx)
    ws.put("cards", [_card().model_dump(mode="json")], Actor.agent)
    result = await _run_tool(ctx, ws)
    assert result["extracted"] == ["card-r2"]
    assert ctx.llm.calls == 1
    assert [c["card_id"] for c in ws.get("cards")] == ["card-r1", "card-r2"]


def test_code_extracts_when_an_included_record_has_no_card_and_not_otherwise():
    from logos_hypothesis.evidence.cards import extract_call

    ws = _workspace(_Ctx([]))
    name, args = extract_call(ws)
    assert name == "extract_cards" and args.record_ids == []
    ws.put("cards", [_card().model_dump(mode="json")], Actor.agent)
    assert extract_call(ws)[0] == "extract_cards"  # r2 still has none
    both = [_card(), _card(card_id="card-r2", record_id="r2")]
    ws.put("cards", [c.model_dump(mode="json") for c in both], Actor.agent)
    assert extract_call(ws) is None
    assert extract_call(Workspace(_Ctx([]))) is None  # no protocol


async def test_extraction_refuses_a_record_that_is_not_finally_included():
    ctx = _Ctx([tool_reply(("finish", _draft()))])
    result = await _run_tool(ctx, _workspace(ctx), record_ids=["r3", "r9"])
    assert "not finally included" in result["error"]
    assert "r3" in result["error"] and "r9" in result["error"]
    assert ctx.llm.calls == 0


async def test_extraction_reports_a_record_whose_answer_never_passes():
    ctx = _Ctx(
        [tool_reply(("finish", _draft(effects=[_effect(value=0.42).model_dump(mode="json")])))]
    )
    ws = _workspace(ctx)
    result = await _run_tool(ctx, ws, record_ids=["r1"])
    assert result["extracted"] == []
    assert result["failed"][0]["record_id"] == "r1"
    assert ws.get("cards") is None


# -- check_cards ----------------------------------------------------------------------------------


def _checked(cards: list[Card]) -> Workspace:
    ws = _workspace(_Ctx([]))
    ws.put("cards", [c.model_dump(mode="json") for c in cards], Actor.agent)
    return ws


def test_check_cards_passes_when_every_included_record_has_a_backed_card():
    ws = _checked([_card(), _card(card_id="card-r2", record_id="r2")])
    assert check_cards(ws).ok


def test_check_cards_names_an_included_record_without_a_card():
    result = check_cards(_checked([_card()]))
    assert not result.ok
    assert "included records without a card: ['r2']" in result.reason


def test_check_cards_rechecks_a_stored_card_against_its_abstract():
    bad = _card(card_id="card-r2", record_id="r2", effects=[_effect(value=0.42)])
    result = check_cards(_checked([_card(), bad]))
    assert not result.ok
    assert "card-r2: effect 1: value 0.42 is not in its quote" in result.reason


def test_a_card_of_a_record_now_excluded_turns_check_cards_red():
    ws = _checked([_card(), _card(card_id="card-r2", record_id="r2")])
    screening = ws.get("screening")
    screening[1] = {**screening[1], "include": False, "reason": "retracted"}
    ws.put("screening", screening, Actor.code)
    result = check_cards(ws)
    assert not result.ok
    assert "card-r2: its record r2 is excluded" in result.reason


async def test_extraction_drops_the_card_of_an_excluded_record_even_when_nothing_is_new():
    ctx = _Ctx([])
    from logos_hypothesis.evidence.cards import extract_call

    ws = _checked([_card(), _card(card_id="card-r2", record_id="r2")])
    screening = ws.get("screening")
    screening[1] = {**screening[1], "include": False, "reason": "retracted"}
    ws.put("screening", screening, Actor.code)
    assert extract_call(ws) is not None
    result = await _run_tool(ctx, ws)
    assert result["extracted"] == []
    assert {c["record_id"] for c in ws.get("cards")} == {"r1"}
    assert check_cards(ws).ok


def test_check_cards_needs_the_protocol():
    ws = Workspace(_Ctx([]))
    assert not check_cards(ws).ok


# -- the role of a number in its quote ------------------------------------------------------------

ROLE_QUOTE = "In 2020, 500 adults saw scores decreased by 0.3 (p = 0.04)"
ROLE_ABSTRACT = f"{ROLE_QUOTE}, in a survey."


def _role_card(**kw: Any) -> Card:
    effect = {
        "measure": "mean difference",
        "direction": "negative",
        "ci_low": None,
        "ci_high": None,
        "quote": ROLE_QUOTE,
    }
    return _card(
        population=Quoted(),
        sample_size=Quoted(value="500 adults", quote="500 adults"),
        effects=[_effect(**{**effect, **kw})],
    )


def _role_problems(**kw: Any) -> list[str]:
    return card_problems(_role_card(**kw), ROLE_ABSTRACT, EXPOSURES, OUTCOMES)


def test_the_effect_of_a_quote_with_a_year_a_sample_size_and_a_p_value_is_accepted():
    assert _role_problems(value=-0.3) == []


@pytest.mark.parametrize(
    ("value", "kind"), [(2020, "a year"), (500, "sample size"), (0.04, "a p-value")]
)
def test_a_value_that_is_a_year_a_sample_size_or_a_p_value_is_refused(value, kind):
    [problem] = _role_problems(value=value, direction="positive")
    assert "not the effect" in problem and kind.split()[-1] in problem


def test_a_sample_size_written_next_to_its_subjects_is_refused_without_a_sample_size_field():
    card = _role_card(value=500, direction="positive").model_copy(update={"sample_size": Quoted()})
    [problem] = card_problems(card, ROLE_ABSTRACT, EXPOSURES, OUTCOMES)
    assert "not the effect" in problem


def test_an_interval_that_is_reversed_or_does_not_hold_the_value_is_refused():
    quote = "a change of 0.9 (95% CI 0.1 to 0.5)"
    for value, low, high, expected in [
        (0.9, 0.5, 0.1, "ci_low 0.5 is above ci_high 0.1"),
        (0.9, 0.1, 0.5, "value 0.9 lies outside its interval"),
    ]:
        effect = _effect(measure="odds ratio", value=value, ci_low=low, ci_high=high, quote=quote)
        card = _card(population=Quoted(), effects=[effect])
        problems = card_problems(card, f"{quote} in a survey.", EXPOSURES, OUTCOMES)
        assert any(expected in p for p in problems), problems


def test_a_difference_whose_sign_contradicts_its_direction_or_its_words_is_refused():
    assert any("negative" in p for p in _role_problems(value=0.3, direction="negative"))
    assert any("positive" in p for p in _role_problems(value=-0.3, direction="positive"))
    assert any("went down" in p for p in _role_problems(value=0.3, direction="positive"))


def test_a_ratio_below_one_with_a_negative_direction_stays_accepted():
    quote = "an odds ratio 0.5 for the outcome"
    effect = _effect(measure="odds ratio", value=0.5, direction="negative", quote=quote)
    effect = effect.model_copy(update={"ci_low": None, "ci_high": None})
    card = _card(population=Quoted(), effects=[effect])
    assert card_problems(card, f"{quote}.", EXPOSURES, OUTCOMES) == []
