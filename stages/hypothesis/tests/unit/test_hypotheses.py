"""Hypotheses: the guards, the proposal tool, the prior-art check and the selected set."""

import json
import threading
from itertools import permutations
from typing import Any

from logos_contract.actions import CATALOGUE, Level, Presence
from logos_engine import UsageMeter
from logos_engine.agent import Reply
from logos_engine.budget import TokenBudget
from logos_engine.harness import Actor, Outcome, Workspace, bound_workspace
from logos_engine.harness.actions import DecisionEntry
from logos_engine.harness.journal import HarnessState, Journal
from logos_engine.host import claim
from logos_engine.testing import tool_reply

from logos_hypothesis.evidence.evidence_map import build_map
from logos_hypothesis.evidence.models import (
    Appraisal,
    Card,
    Concept,
    Design,
    Effect,
    Peco,
    Protocol,
)
from logos_hypothesis.hypotheses import (
    SELECT_SET,
    PriorArtArgs,
    ProposeArgs,
    SelectArgs,
    hypothesis_tools,
    record_hypothesis,
    select_guard,
    selection_gaps,
)
from logos_hypothesis.literature.models import Paper, SearchReport, make_paper_id
from logos_hypothesis.settings import HypothesisSettings

PROTOCOL = Protocol(
    version=1,
    question="Does work setting relate to satisfaction?",
    peco=Peco(population="developers", exposure="setting", comparator="office", outcome="outcome"),
    exposures=[
        Concept(key="remote", label="Remote work", columns=["RemoteWork"]),
        Concept(key="size", label="Organisation size", columns=["OrgSize"]),
    ],
    outcomes=[
        Concept(key="satisfaction", label="Job satisfaction", columns=["JobSat"]),
        Concept(key="hours", label="Working hours", columns=[]),
    ],
    inclusion=["empirical"],
    exclusion=["editorial"],
    sources=["openalex"],
    search_strings=["remote work satisfaction"],
    locked=True,
)
SNAPSHOT = {
    "id": "snap",
    "version": 1,
    "dictionary": [{"column": c} for c in ("RemoteWork", "OrgSize", "JobSat", "Age")],
    "question_map": [],
    # a split with an exploration part: the dataset stage judged leakage
    "split": {"fractions": {"exploration": 0.3, "confirmation": 0.7}},
}


def _assessed(*columns: str) -> list[dict[str, Any]]:
    """A row of the dataset stage with nothing to report, for every ordered pair of the columns."""
    sides = ("timing", "measurement", "sample_strength", "missing", "positivity", "cluster")
    return [
        {
            "exposure": exposure,
            "outcome": outcome,
            "claim_ceiling": "association",
            "generalisation": {"status": "ok", "reason": ""},
            **{side: {"status": "ok", "reason": ""} for side in sides},
        }
        for exposure, outcome in permutations(columns, 2)
    ]


def _effect(exposure: str, outcome: str, direction: str) -> Effect:
    return Effect(
        exposure=exposure,
        outcome=outcome,
        measure="correlation",
        direction=direction,
        quote="r",
        exposure_column={"remote": "RemoteWork", "size": "OrgSize"}.get(exposure, exposure),
    )


CARDS = [
    Card(card_id="c1", record_id="r1", effects=[_effect("remote", "satisfaction", "positive")]),
    Card(card_id="c2", record_id="r2", effects=[_effect("remote", "satisfaction", "negative")]),
    Card(card_id="c4", record_id="r4", effects=[_effect("size", "satisfaction", "positive")]),
]
APPRAISALS = [
    Appraisal(
        card_id=c.card_id,
        design=Design.cohort,
        risk_of_bias="low",
        population_match=True,
        reason="x",
    )
    for c in CARDS
]


class _Ctx:
    """The parts of a run context a tool and a model call use."""

    engine_key = "hypothesis"
    language = "en"

    def __init__(self, replies: list[Reply] | None = None):
        self.llm = _Model(replies or [])
        self.budget = TokenBudget(1_000_000, name="stage")
        self.usage = UsageMeter(budget=self.budget)
        self.settings = HypothesisSettings()
        self.writes: dict[str, Any] = {}
        self._keys: dict[str, int] = {}
        self._lock = threading.Lock()

    def llm_tools(self, role: str) -> "_Model":
        assert role == "review"
        return self.llm

    def claim_key(self, key: str) -> str:
        return claim(self._keys, self._lock, key)

    def agent_logs(self) -> None:
        return None

    def checkpoint(self) -> None:
        return None

    def write(self, name: str, value: Any) -> None:
        self.writes[name] = value

    def emit(self, *args: Any, **kwargs: Any) -> None:
        return None


class _Model:
    max_tokens = 1

    def __init__(self, replies: list[Reply]):
        self.replies = replies
        self.calls = 0
        self.tasks: list[dict[str, Any]] = []

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], **_: Any):
        self.tasks.append(json.loads(messages[1]["content"]))
        reply = self.replies[min(self.calls, len(self.replies) - 1)]
        self.calls += 1
        return reply


class _Literature:
    def __init__(self, papers: list[Paper]):
        self.papers = papers
        self.queries: list[list[str]] = []

    async def search(self, queries: list[str], *, limit: int, year_min: int = 0) -> SearchReport:
        self.queries.append(queries)
        return SearchReport(papers=self.papers)


def workspace(snapshot: dict | None = SNAPSHOT) -> Workspace:
    ws = Workspace(_Ctx())  # type: ignore[arg-type]
    ws.put("protocol", PROTOCOL.model_dump(mode="json"), Actor.code)
    if snapshot is not None:
        ws.put("snapshot", snapshot, Actor.code)
    ws.put("cards", [c.model_dump(mode="json") for c in CARDS], Actor.code)
    evidence_map = build_map(PROTOCOL, CARDS, APPRAISALS, snapshot)
    ws.put("evidence_map", evidence_map.model_dump(mode="json"), Actor.code)
    return ws


def args(**over: Any) -> ProposeArgs:
    base: dict[str, Any] = {
        "statement": "Remote developers report higher job satisfaction.",
        "claim_type": "association",
        "exposure": "remote",
        "outcome": "satisfaction",
        "card_ids": ["c1", "c2"],
        "variables": {"exposure": ["RemoteWork"], "outcome": ["JobSat"], "covariates": ["Age"]},
        "draft_estimand": {
            "population": "employed developers",
            "exposure_contrast": "remote versus on site",
            "outcome": "job satisfaction",
            "summary_measure": "mean difference",
        },
        "prediction": "> 0",
        "constructs": [{"concept": "work setting", "variable": "RemoteWork", "fit": "direct"}],
    }
    merged = {**base, **over}
    cited = merged["card_ids"]
    merged.setdefault(
        "confounders",
        [{"name": "age", "card_ids": cited[:1]} if cited else {"name": "age", "column": "Age"}],
    )
    return ProposeArgs.model_validate(merged)


def propose(ws: Workspace, **over: Any) -> dict[str, Any]:
    return record_hypothesis(ws, args(**over))


def second(ws: Workspace) -> dict[str, Any]:
    """A second hypothesis on another cell, so the set has two claims."""
    return propose(
        ws,
        statement="Larger organisations have lower satisfaction.",
        exposure="size",
        outcome="satisfaction",
        card_ids=["c4"],
        prediction="< 0",
        variables={"exposure": ["OrgSize"], "outcome": ["JobSat"], "covariates": []},
        constructs=[],
    )


# -- the proposal tool ----------------------------------------------------------------------------


def test_the_falsification_is_written_by_code_and_a_model_cannot_supply_it():
    assert "falsify" not in ProposeArgs.model_fields
    ws = workspace()
    propose(ws, falsify={"text": "words of the model", "zone": [1.0, 2.0], "unit": "x"})
    made = ws.get("hypotheses")[0]
    assert "words of the model" not in made["falsify"]["text"]
    assert "RemoteWork" in made["falsify"]["text"] and "JobSat" in made["falsify"]["text"]
    assert made["falsify"]["zone"] == [None, 0.0]
    assert made["sesoi_suggestion"]["value"] is None
    assert "no cited card" in made["sesoi_suggestion"]["limitation"]


# -- the selected set -----------------------------------------------------------------------------


def select(
    ws: Workspace,
    ids: list[str],
    primary: str,
    dropped: list[dict[str, str]] | None = None,
    not_studied: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    tool = next(
        ht.tool
        for ht in hypothesis_tools(lambda ctx: _Literature([]))
        if ht.tool.name == "select_set"
    )
    with bound_workspace(ws):
        return tool.run(
            _Ctx(),
            SelectArgs(
                ids=ids,
                primary=primary,
                dropped=dropped or [],
                not_studied=not_studied or [],
            ),
        )


def two_hypotheses() -> Workspace:
    ws = workspace()
    propose(ws)
    second(ws)
    return ws


def _describe(ws: Workspace, args: SelectArgs) -> str:
    held = next(
        ht for ht in hypothesis_tools(lambda ctx: _Literature([])) if ht.tool.name == "select_set"
    )
    with bound_workspace(ws):
        return held.describe(args)


# -- prior art ------------------------------------------------------------------------------------

ABSTRACT = (
    "We estimate the effect of remote work on job satisfaction among software developers "
    "in a large panel."
)
QUOTE = "the effect of remote work on job satisfaction among software developers"


def paper(title: str = "Remote work and satisfaction", abstract: str = ABSTRACT) -> Paper:
    return Paper(paper_id="", title=title, year=2021, abstract=abstract, doi="10.1/x")


def answer(paper_id: str | None, quote: str | None) -> Reply:
    return tool_reply(("finish", {"paper_id": paper_id, "quote": quote}))


async def prior_art(ws: Workspace, ctx: _Ctx, papers: list[Paper], hypothesis_id: str = "H1"):
    literature = _Literature(papers)
    tool = next(
        ht.tool
        for ht in hypothesis_tools(lambda c: literature)
        if ht.tool.name == "check_prior_art"
    )
    with bound_workspace(ws):
        return await tool.run(ctx, PriorArtArgs(hypothesis_id=hypothesis_id)), literature


async def test_a_confirmed_paper_makes_the_hypothesis_a_replication_and_removes_nothing():
    ws = two_hypotheses()
    before = ws.get("hypotheses")
    pid = make_paper_id("10.1/x", "", "Remote work and satisfaction")
    ctx = _Ctx([answer(pid, QUOTE)])
    result, literature = await prior_art(ws, ctx, [paper()])
    assert result == {"hypothesis_id": "H1", "prior_art": pid, "papers_checked": 1}
    first, other = ws.get("hypotheses")
    assert first["contribution_type"] == "replication"
    assert first["prior_art"] == {
        "paper_id": pid,
        "title": "Remote work and satisfaction",
        "quote": QUOTE,
    }
    assert first["contribution_type"] != before[0]["contribution_type"]
    assert other == before[1]
    assert literature.queries == [
        ["Remote work Job satisfaction", "Remote work Job satisfaction developers"]
    ]
    assert ctx.llm.tasks[0]["review_population"] == "developers"


async def test_a_quote_that_is_not_in_the_abstract_is_never_accepted():
    ws = two_hypotheses()
    before = ws.get("hypotheses")
    pid = make_paper_id("10.1/x", "", "Remote work and satisfaction")
    ctx = _Ctx([answer(pid, "remote work raises satisfaction in every developer studied")])
    result, _ = await prior_art(ws, ctx, [paper()])
    assert "no valid answer" in result["error"] and ctx.llm.calls == 3
    assert ws.get("hypotheses") == before


# -- covariates and the dictionary ----------------------------------------------------------------

DICTIONARY_25 = [
    {"column": f"Col{i:02d}", "type": "numeric", "role": "covariate"} for i in range(22)
]
DICTIONARY_25 += [
    {"column": "RemoteWork", "type": "categorical", "role": "exposure"},
    {"column": "JobSat", "type": "numeric", "role": "outcome"},
    {"column": "OrgSize", "type": "categorical"},
]


# -- the breadth of the pool ----------------------------------------------------------------------

WIDE_PROTOCOL = PROTOCOL.model_copy(
    update={
        "exposures": [
            Concept(key="remote", label="Remote work", columns=["RemoteWork"]),
            Concept(key="size", label="Organisation size", columns=["OrgSize"]),
            Concept(key="age", label="Age", columns=["Age"]),
        ],
        "outcomes": [
            Concept(key="satisfaction", label="Job satisfaction", columns=["JobSat"]),
            Concept(key="pay", label="Pay", columns=["Pay"]),
        ],
    }
)
WIDE_SNAPSHOT = {
    **SNAPSHOT,
    "dictionary": [
        {"column": "RemoteWork"},
        {"column": "OrgSize", "role": "covariate"},
        {"column": "Age", "role": "covariate"},
        {"column": "JobSat"},
        {"column": "Pay"},
    ],
    "pair_fitness": _assessed("RemoteWork", "OrgSize", "Age", "JobSat", "Pay"),
}
COLUMNS = {"remote": "RemoteWork", "size": "OrgSize", "age": "Age", "satisfaction": "JobSat"}
COLUMNS["pay"] = "Pay"


def wide_workspace(journal: Journal | None = None) -> Workspace:
    """Six testable pairs."""
    ws = Workspace(_Ctx(), journal)  # type: ignore[arg-type]
    ws.put("protocol", WIDE_PROTOCOL.model_dump(mode="json"), Actor.code)
    ws.put("snapshot", WIDE_SNAPSHOT, Actor.code)
    ws.put("cards", [c.model_dump(mode="json") for c in CARDS], Actor.code)
    evidence_map = build_map(WIDE_PROTOCOL, [], [], WIDE_SNAPSHOT)
    ws.put("evidence_map", evidence_map.model_dump(mode="json"), Actor.code)
    return ws


#: The third column as a common cause, in the parts the agent states.
OTHER_PARTS = {
    key: {"answer": answer, "sentence": "It is fixed before the exposure and drives both."}
    for key, answer in (
        ("exposure_changes_it", "no"),
        ("outcome_changes_it", "no"),
        ("it_changes_exposure", "yes"),
        ("it_changes_outcome", "yes"),
        ("fixed", "before"),
    )
}


def propose_pair(ws: Workspace, exposure: str, outcome: str, prediction: str = "> 0") -> None:
    variables = {
        "exposure": [COLUMNS[exposure]],
        "outcome": [COLUMNS[outcome]],
        "covariates": [],
    }
    made = record_hypothesis(
        ws,
        args(
            statement=f"{exposure} relates to {outcome} ({prediction}).",
            basis="theory",
            mechanism=f"{exposure} changes {outcome}.",
            exposure=exposure,
            outcome=outcome,
            card_ids=[],
            prediction=prediction,
            variables=variables,
            confounders=[
                {
                    "name": "other",
                    "column": "OrgSize" if exposure == "age" else "Age",
                    "parts": OTHER_PARTS,
                }
            ],
            constructs=[],
        ),
    )
    assert "id" in made, made


PAIRS = [("remote", "satisfaction"), ("remote", "pay"), ("size", "satisfaction"), ("age", "pay")]
#: The two cells of the wide protocol that PAIRS leaves without a hypothesis.
UNPROPOSED = ["Age x Job satisfaction", "Organisation size x Pay"]
UNTESTED = [{"target": UNPROPOSED, "reason": "no card links them"}]


def _refused_with_words(journal: Journal, words: str) -> None:
    journal.state.entries.append(
        DecisionEntry(
            action=SELECT_SET,
            level=Level.must_ask,
            policy_version="v",
            actor=Actor.agent,
            presence=Presence.present,
            args_digest="d",
            outcome=Outcome.refused,
            reason=f'the researcher did not approve this and wrote: "{words}"',
            typed=words,
        )
    )


def test_after_the_researcher_refused_with_words_code_adds_no_pair_back():
    journal = Journal(_Ctx(), HarnessState(), persist=False)  # type: ignore[arg-type]
    ws = wide_workspace(journal=journal)
    for pair in PAIRS:
        propose_pair(ws, *pair)
    _refused_with_words(journal, "keep the two remote hypotheses only")
    dropped = [
        {"id": i, "reason": "the researcher asked for the remote ones"} for i in ("H3", "H4")
    ]
    made = select(ws, ["H1", "H2"], "H1", dropped=dropped, not_studied=UNTESTED)
    assert made["ok"] and made["ids"] == ["H1", "H2"]
    assert "agent_advice" not in ws.get("selected_set")


def _select_action():
    return CATALOGUE[SELECT_SET]


# -- the outcome the researcher approved in the dataset stage -------------------------------------

APPROVED = {"column": "Pay", "kind": "outcome", "defined_outcome": True}
PAY_NOT_STUDIED = [
    {
        "target": ["Organisation size x Pay", "Age x Job satisfaction", "Age x Pay"],
        "reason": "no card links them",
    }
]


def _pay_workspace(journal: Journal | None = None) -> Workspace:
    """The researcher approved Pay. H1 and H2 read job satisfaction, H3 reads Pay."""
    ws = wide_workspace(journal=journal)
    ws.put("snapshot", {**WIDE_SNAPSHOT, "question_map": [APPROVED]}, Actor.code)
    for pair in (("remote", "satisfaction"), ("size", "satisfaction"), ("remote", "pay")):
        propose_pair(ws, *pair)
    return ws


def _dropped(ids: list[str]) -> list[dict[str, str]]:
    return [{"id": h, "reason": "weaker"} for h in ("H1", "H2", "H3") if h not in ids]


def _select_args(ids: list[str]) -> dict[str, Any]:
    return {
        "ids": ids,
        "primary": ids[0],
        "dropped": _dropped(ids),
        "not_studied": PAY_NOT_STUDIED,
    }


def _guard(ws: Workspace, ids: list[str]) -> str | None:
    with bound_workspace(ws):
        return select_guard(_select_action(), _select_args(ids))


def _question(ws: Workspace, ids: list[str]) -> str:
    return _describe(ws, SelectArgs(**_select_args(ids)))


def _store(ws: Workspace, ids: list[str]) -> dict[str, Any]:
    return select(ws, ids, ids[0], _dropped(ids), PAY_NOT_STUDIED)


def test_words_the_researcher_typed_are_followed_and_the_selection_is_not_refused():
    journal = Journal(_Ctx(), HarnessState(), persist=False)  # type: ignore[arg-type]
    ws = _pay_workspace(journal)
    _refused_with_words(journal, "Pay is not what I care about, use job satisfaction.")
    assert _guard(ws, ["H1", "H2"]) is None
    assert ws.get("outcome_refusals") is None
    assert "None of these reads" not in _question(ws, ["H1", "H2"])
    assert _store(ws, ["H1", "H2"])["ok"]
    assert selection_gaps(ws) == []


def test_the_agents_words_at_the_selection_gate_hold_no_number_the_workspace_lacks():
    ws = _pay_workspace()
    ids = ["H1", "H3"]
    with bound_workspace(ws):

        def guard(said: str) -> str | None:
            return select_guard(_select_action(), {**_select_args(ids), "explanation": said})

        assert guard("H1 and H3 read the two outcomes the question names.") is None  # control
        assert guard("The effect is 0.4217 for H1.") is not None
        assert guard("The effect is {{ref:analysis.h1}} for H1.") is None
        assert guard("x" * 401) is None  # a little over the asked length is kept
        assert guard("x" * 801) is not None
    shown = _describe(ws, SelectArgs(**{**_select_args(ids), "explanation": "My own words."}))
    assert shown.startswith("My own words.")
