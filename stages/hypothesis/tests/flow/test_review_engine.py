"""The rapid-review engine end to end on the harness: a fixture literature, a scripted model and
the Stack Overflow 2025 snapshot as the dataset hand-off."""

from __future__ import annotations

import asyncio
import dataclasses
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
from logos_contract.artifacts import StageStory
from logos_contract.artifacts.hypothesis import EvidenceArtifact, HypothesesArtifact
from logos_contract.handoff import HypothesisSet, LiteratureBase
from logos_engine.agent import Reply, ToolCall, Usage
from logos_engine.decisions import in_force
from logos_engine.harness import Budgets, CheckResult
from logos_engine.harness.loop import TIME_LIMIT
from logos_engine.provider import CallDeadline, ProviderUnavailable
from logos_engine.quotes import normalise_quote
from logos_engine.testing import EngineHarness, RepairScript
from logos_engine.testing.backoff import Backoff

from logos_hypothesis import engine, exploration
from logos_hypothesis.engine import build_spec
from logos_hypothesis.evidence.models import EvidenceMap, Prisma
from logos_hypothesis.evidence.protocol import ACCEPT_PROTOCOL, DRAFT_PROTOCOL, FROZEN
from logos_hypothesis.evidence.search import check_prisma
from logos_hypothesis.hypotheses import SELECT_SET, SET_BY_POLICY
from logos_hypothesis.kit import Kit
from logos_hypothesis.literature.models import Paper, SearchReport, make_paper_id

pytestmark = pytest.mark.slow

SNAPSHOT_FILE = Path(__file__).parents[4] / "eval" / "fixtures" / "so2025" / "dataset_snapshot.json"
CASE = {
    "status": "settled",
    "intent": {"kind": "explain", "text": "Understand what drives developer satisfaction"},
    "problem": {"text": "How does remote work relate to job satisfaction and pay of developers?"},
    "domains": ["software engineering"],
}
# Autopilot runs a content judgment by itself; the researcher still approves the set here, so the
# runs below test the question that a researcher who asks to approve it is put.
POLICY = {
    "presets": {"hypothesis": "autopilot"},
    "overrides": {SELECT_SET: "must_ask"},
    "presence": "present",
}
# The search strings code composes from the concepts of PROTOCOL; the third round comes from a
# term added to the exposure.
ROUND_1 = "Remote work Job satisfaction"
ROUND_2 = "Remote work Pay"
ROUND_3 = "telework Pay"
TELEWORK = [
    {
        "key": "remote",
        "label": "Remote work",
        "columns": ["RemoteWork"],
        "terms": ["Remote work", "telework"],
    }
]

# -- the literature -------------------------------------------------------------------------------

# title -> (abstract, effects as (outcome, value, direction, quote), sample-size quote)
STUDIES: dict[str, tuple[str, list[tuple[str, float, str, str]], str | None]] = {
    "Remote work and job satisfaction among developers": (
        "We surveyed 1200 software developers. Remote work was associated with higher job "
        "satisfaction (r = 0.21).",
        [
            (
                "satisfaction",
                0.21,
                "positive",
                "Remote work was associated with higher job satisfaction (r = 0.21)",
            )
        ],
        "We surveyed 1200 software developers",
    ),
    "Working from home and satisfaction: a cohort": (
        "In a cohort of 800 developers, remote work lowered job satisfaction (r = -0.12).",
        [("satisfaction", -0.12, "negative", "remote work lowered job satisfaction (r = -0.12)")],
        None,
    ),
    "Remote work and yearly pay": (
        "Across 5000 developers, remote work was associated with higher yearly pay (r = 0.08).",
        [("pay", 0.08, "positive", "remote work was associated with higher yearly pay (r = 0.08)")],
        None,
    ),
    "Telework and well-being in office staff": (
        "Office staff who teleworked reported better well-being.",
        [],
        None,
    ),
    "Commute times of nurses": ("Nurses commute long distances to hospitals.", [], None),
    "Remote work and yearly pay: a second look": (
        "In a panel of 3000 developers, remote work was associated with higher yearly pay "
        "(r = 0.10).",
        [("pay", 0.10, "positive", "remote work was associated with higher yearly pay (r = 0.10)")],
        None,
    ),
    "Editorial: the future of remote work": ("", [], None),
    "Office layout and noise": ("Open offices are noisy places for programmers.", [], None),
}
TITLES = list(STUDIES)
# title -> screeners as (include, score, reason)
SCREENERS: dict[str, dict[str, tuple[bool, float, str | None]]] = {
    TITLES[0]: {"first": (True, 0.95, None), "second": (True, 0.9, None)},
    TITLES[1]: {"first": (True, 0.9, None), "second": (True, 0.9, None)},
    TITLES[2]: {"first": (True, 0.6, None), "second": (True, 0.65, None)},
    TITLES[3]: {
        "first": (False, 0.45, "wrong_population"),
        "second": (True, 0.55, None),
        "third": (False, 0.3, "wrong_population"),
    },
    TITLES[4]: {
        "first": (False, 0.02, "wrong_population"),
        "second": (False, 0.05, "wrong_population"),
    },
    TITLES[5]: {"first": (True, 0.55, None), "second": (True, 0.5, None)},
    # No abstract: only the first screener reads the title, and code never includes the record.
    TITLES[6]: {"first": (True, 0.6, None)},
    TITLES[7]: {"first": (False, 0.1, "wrong_exposure"), "second": (False, 0.1, "wrong_exposure")},
}
INCLUDED = [TITLES[0], TITLES[1], TITLES[2], TITLES[5]]


def paper(title: str) -> Paper:
    doi = f"10.1000/so.{TITLES.index(title) + 1}"
    return Paper(
        paper_id="",
        title=title,
        year=2021,
        abstract=STUDIES[title][0],
        doi=doi,
        pub_type="journal-article",
    )


def card_id(title: str) -> str:
    p = paper(title)
    return "card-" + make_paper_id(p.doi, "", p.title)


class FixtureLiterature:
    """Round 1 finds eight papers; round 2 finds three of them again and one new, off-topic one.
    Any other query (the prior-art search) finds the first study."""

    def __init__(self) -> None:
        self.rounds = {
            ROUND_1: [paper(t) for t in TITLES[:7]],
            ROUND_2: [paper(t) for t in (TITLES[0], TITLES[1], TITLES[2], TITLES[7])],
        }

    async def search(
        self, queries: list[str], *, limit: int, year_min: int = 0, sources: Any = None
    ) -> SearchReport:
        found: list[Paper] = []
        per_query: dict[str, dict[str, int]] = {}
        for query in queries:
            papers = self.rounds.get(query, [paper(TITLES[0])])
            found += papers
            per_query[query] = {"openalex": len(papers)}
        return SearchReport(papers=found, per_query=per_query)

    async def lookup(self, dois: list[str]) -> SearchReport:
        return SearchReport()


# -- the scripted model ---------------------------------------------------------------------------

PROTOCOL = {
    "question": CASE["problem"]["text"],
    "peco": {
        "population": "professional software developers",
        "exposure": "remote work",
        "comparator": "working on site",
        "outcome": "job satisfaction and pay",
    },
    "exposures": [
        {
            "key": "remote",
            "label": "Remote work",
            "columns": ["RemoteWork"],
            "terms": ["Remote work"],
        }
    ],
    "outcomes": [
        {
            "key": "satisfaction",
            "label": "Job satisfaction",
            "columns": ["JobSat"],
            "terms": ["Job satisfaction"],
        },
        {"key": "pay", "label": "Pay", "columns": ["ConvertedCompYearly"], "terms": ["Pay"]},
    ],
    "inclusion": ["empirical study of developers"],
    "exclusion": ["editorial", "not about developers"],
    "sources": ["openalex"],
}
VARIABLES = {"exposure": ["RemoteWork"], "covariates": ["WorkExp"]}


def hypothesis(statement: str, outcome: str, title_ids: list[str], column: str) -> dict[str, Any]:
    cards = [card_id(t) for t in title_ids]
    return {
        "statement": statement,
        "claim_type": "association",
        "exposure": "remote",
        "outcome": outcome,
        "card_ids": cards,
        "variables": {**VARIABLES, "outcome": [column]},
        "draft_estimand": {
            "population": "employed professional developers",
            "exposure_contrast": "remote versus on site",
            "outcome": outcome,
            "summary_measure": "standardized mean difference",
        },
        "prediction": "> 0",
        "confounders": [{"name": "organisation size", "card_ids": cards[:1]}],
        "constructs": [{"concept": "work setting", "variable": "RemoteWork", "fit": "direct"}],
    }


H1 = hypothesis("Remote developers are more satisfied.", "satisfaction", TITLES[:2], "JobSat")
# Cites only the card whose quote contradicts it.
H3 = {
    **hypothesis("Remote developers are less satisfied.", "satisfaction", TITLES[:1], "JobSat"),
    "prediction": "< 0",
}
H2 = hypothesis(
    "Remote developers earn more.", "pay", [TITLES[2], TITLES[5]], "ConvertedCompYearly"
)

REASON = "telework is another term for the exposure in pay studies"
OUTCOME_SIDES = [{"outcome": "satisfaction", "good": "up"}, {"outcome": "pay", "good": "up"}]
EXTRACT = [
    {
        "record_id": card_id(title).removeprefix("card-"),
        "kind": "cell",
        "reason": "Its estimate could inform the predicted direction of the exposure.",
    }
    for title in INCLUDED
]
FIRST_ROUND = {"reason": "the first round", "extract": EXTRACT}
TWO_ROUNDS = [
    [
        ("review_round", FIRST_ROUND),
        ("write_protocol", {**PROTOCOL, "exposures": TELEWORK, "amendment_reason": REASON}),
        ("lock_protocol", {}),
        ("review_round", {"queries": [ROUND_3], "reason": REASON}),
    ]
]

# contract item -> the tool calls of each turn of its repair task
SCRIPT: dict[str, list[list[tuple[str, dict[str, Any]]]]] = {
    "protocol": [[("write_protocol", PROTOCOL)], [("lock_protocol", {})]],
    # no queries: the first round searches the strings the locked protocol holds
    "search_log": [[("review_round", FIRST_ROUND)]],
    "evidence_map": [[("build_map", {"outcome_sides": OUTCOME_SIDES})]],
    "selected_gaps": [[("record_gap_choice", {"ids": ["G1"], "reason": "It is the top gap."})]],
    "hypotheses": [
        [("propose_hypothesis", H1)],
        [("propose_hypothesis", H2)],
        [("check_prior_art", {"hypothesis_id": "H1"})],
        [("write_rivals", {})],
        [("confirm_covariate_roles", {})],
        [("record_research_ideas", {"ideas": []})],  # nothing worth doing next: said, not skipped
    ],
    "selected_set": [
        [("write_rivals", {})],
        [("confirm_covariate_roles", {})],
        [("select_set", {"ids": ["H1", "H2"], "primary": "H1"})],
    ],
}


def unframed(text: str) -> str:
    """The text between the markers that frame text from outside (a title, an abstract)."""
    found = re.fullmatch(r"<<outside:(\w+)>>\n(.*)\n<<end:\1>>", text, re.DOTALL)
    return found.group(2) if found else text


class ScriptedReview:
    """One model for both roles. A repair task follows ``SCRIPT``; a structured call is answered
    from the task it is shown."""

    max_tokens = 1

    def __init__(self) -> None:
        self._ids = 0
        self.structured: Counter[str] = Counter()
        self.repair: RepairScript | None = None
        self.review: dict[str, Any] = {"findings": []}  # the answer of the independent review
        self.reviewed: list[str] = []
        self.protocol_answer: dict[str, Any] = {}  # the answer of the one call for the protocol
        self.anatomy_calls = 0
        self.bad_anatomy = 0  # how many explanations come back with a number in a sentence
        self.revise_tools: list[set[str]] = []  # the tools each revise task was offered

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], **_: Any):
        if "an independent reviewer" in messages[0]["content"]:
            self.reviewed.append(messages[1]["content"])
            answer = json.dumps(self.review)
            if tools:  # a review that may read answers by calling finish
                return Reply(tool_calls=[ToolCall("r", "finish", answer)], usage=Usage(10, 5))
            return Reply(content=answer, usage=Usage(10, 5))
        names = {t.get("function", t)["name"] for t in tools}
        if messages[1]["content"].startswith("An independent review found"):
            self.revise_tools.append(names)
            return self._reply(("finish", {"note": "nothing to change"}))
        if names == {"finish"}:
            return self._reply(
                ("finish", self._answer(messages[0]["content"], messages[1]["content"]))
            )
        return self._reply(*self._repair(messages))

    def _reply(self, *calls: tuple[str, dict[str, Any]]) -> Reply:
        built = []
        for name, args in calls:
            self._ids += 1
            built.append(ToolCall(f"call-{self._ids}", name, json.dumps(args)))
        return Reply(tool_calls=tuple(built), usage=Usage(10, 5))

    def _repair(self, messages: list[dict[str, Any]]) -> list[tuple[str, dict[str, Any]]]:
        if self.repair is None:  # every task of an item plays the same turns
            turns = {**SCRIPT}
            if "brief" in turns:
                turns["evidence_map"] = [*turns["evidence_map"], *turns["brief"]]
            self.repair = RepairScript({item: [plan] for item, plan in turns.items()})
        return self.repair.turn(messages)

    def _answer(self, system: str, task: str) -> dict[str, Any]:
        shown = json.loads(task)
        if "instruction" in shown and "review protocol" in shown["instruction"]:
            return self.protocol_answer  # by default no valid answer, so the agent task follows
        if system.startswith("You fill one evidence card"):
            return self._card(shown)
        if system.startswith("You appraise studies"):
            return {"appraisals": [self._appraisal(c) for c in shown["cards"]]}
        if system.startswith("You check whether quotes support claims"):
            return {"judgments": [self._judgment(item) for item in shown["items"]]}
        if system.startswith("You check whether a study measured the concepts"):
            return {
                "judgments": [
                    {"id": item["id"], "verdict": "same", "reason": "Both sides match."}
                    for item in shown["items"]
                ]
            }
        if system.startswith("You write two sentences"):
            return self._anatomy()
        if system.startswith("You name the explanations"):
            return self._rivals(shown)
        if system.startswith("You check one hypothesis for prior art"):
            first = shown["papers"][0]
            return {
                "paper_id": first["paper_id"],
                "quote": "Remote work was associated with higher job satisfaction",
            }
        stage = next(
            s
            for s, prefix in (
                ("first", "You are the first screener"),
                ("second", "You are an independent second screener"),
                ("third", "You settle a disagreement"),
            )
            if system.startswith(prefix)
        )
        self.structured[stage] += 1
        decisions = []
        for record in shown["records"]:
            include, score, reason = SCREENERS[unframed(record["title"])][stage]
            decisions.append(
                {
                    "record_id": record["record_id"],
                    "include": include,
                    "score": score,
                    "reason": reason,
                    # an included record names the cell it bears on
                    "cells": [shown["cells"][0]["id"]] if include else [],
                    "purpose": "It reports evidence on the work setting and outcome."
                    if include
                    else None,
                }
            )
        return {"decisions": decisions}

    def _anatomy(self) -> dict[str, Any]:
        self.anatomy_calls += 1
        needed = "A longitudinal study would fill it."
        if self.bad_anatomy > 0:
            self.bad_anatomy -= 1
            needed = "A study of 3 waves would fill it."
        return {
            "evidence_needed": needed,
            "assumption": "The gap assumes remote work is not chosen by satisfaction.",
        }

    @staticmethod
    def _rivals(shown: dict[str, Any]) -> dict[str, Any]:
        """For each hypothesis the reverse order of its own columns and the line no column
        measures: no rival adjusts for a column, so no check reads the exploration rows."""
        return {
            "entries": [
                {
                    "hypothesis_id": h["id"],
                    "rivals": [
                        {
                            "kind": "reverse_order",
                            "statement": "Satisfaction may shape the work setting.",
                            "columns": [*h["exposure_columns"], *h["outcome_columns"]],
                        },
                        {
                            "kind": "confounder",
                            "statement": "A cause of both that no column measures.",
                        },
                    ],
                }
                for h in shown["hypotheses"]
            ]
        }

    @staticmethod
    def _judgment(item: dict[str, Any]) -> dict[str, Any]:
        """A quote that says "lowered" reports a negative effect; it supports a claim of the same
        direction and contradicts the opposite one."""
        claimed = re.search(r"direction (\w+)", item["claim"]).group(1)
        reported = "negative" if "lowered" in unframed(item["quote"]) else "positive"
        verdict = "supports" if claimed == reported else "no"
        return {"id": item["id"], "verdict": verdict, "reason": f"the quote reports {reported}"}

    @staticmethod
    def _card(shown: dict[str, Any]) -> dict[str, Any]:
        _, effects, size_quote = STUDIES[unframed(shown["title"])]
        empty = {"value": None, "quote": None}
        return {
            "sample_size": {"value": size_quote.split()[2], "quote": size_quote}
            if size_quote
            else empty,
            "effects": [
                {
                    "exposure": "remote",
                    "outcome": outcome,
                    "measure": "correlation",
                    "value": value,
                    "direction": direction,
                    "quote": quote,
                    "exposure_text": quote,
                    "outcome_text": quote,
                    "exposure_column": "RemoteWork",
                    "kind": "association",
                    "outcome_good": "up",
                }
                for outcome, value, direction, quote in effects
            ],
        }

    @staticmethod
    def _appraisal(card: dict[str, Any]) -> dict[str, Any]:
        negative = any(e["direction"] == "negative" for e in card["effects"])
        return {
            "card_id": card["card_id"],
            "design": "cohort" if negative else "cross_sectional",
            "risk_of_bias": "some_concerns",
            "population_match": True,
            "reason": "the abstract reports little about the sample",
        }


# -- the runs -------------------------------------------------------------------------------------


def assessed_snapshot() -> dict[str, Any]:
    """The fixture of the dataset hand-off with a clear row of the dataset stage for each pair of
    the exposure: the fixture was written before the stage wrote these rows, and its bytes are
    pinned by a plan and a lock."""
    snapshot = json.loads(SNAPSHOT_FILE.read_text(encoding="utf-8"))
    clear = {"status": "ok", "reason": ""}
    sides = (
        "timing",
        "measurement",
        "sample_strength",
        "missing",
        "positivity",
        "cluster",
        "generalisation",
    )
    snapshot["pair_fitness"] = [
        {
            "exposure": "RemoteWork",
            "outcome": row["column"],
            "claim_ceiling": "association",
            **dict.fromkeys(sides, clear),
        }
        for row in snapshot["dictionary"]
        if row["column"] != "RemoteWork"
    ]
    return snapshot


def snapshot_bytes() -> bytes:
    return json.dumps(assessed_snapshot()).encode()


async def start(
    tmp_path: Path, settings: dict[str, Any] | None = None, model: ScriptedReview | None = None
) -> tuple[EngineHarness, ScriptedReview]:
    """The harness of a run; ``settings`` are added to the fixture's and ``model`` stands in for
    the scripted one. The fixture is a systematic review unless ``settings`` asks for a brief."""
    model = model or ScriptedReview()
    kit = Kit(literature=lambda _ctx, _settings: FixtureLiterature())
    h = EngineHarness(
        build_spec(kit),
        tmp_path / "runs",
        client_factory=lambda role, _config, _usage, _settings: model,
        # The fixture search finds a handful of papers, fewer than the deployed floor.
        settings={
            "literature_inter_query_delay_sec": 0,
            "min_screened": 1,
            "review_depth": "systematic",
            **(settings or {}),
        },
    )
    return await h.start(), model


def create_inputs(h: EngineHarness) -> dict[str, Any]:
    ref = h.platform.add_input("dataset.snapshot/v1", snapshot_bytes(), "in-snapshot")
    return {"params": {"case": CASE}, "artifacts": [ref]}


def uploaded(h: EngineHarness) -> dict[str, tuple[Any, Any]]:
    return {m.filename: (m, json.loads(c)) for m, c in h.platform.artifacts.values()}


def last_states(h: EngineHarness) -> dict[str, str]:
    return {e.payload["key"]: e.payload["state"] for e in h.platform.of_type("hypothesis.item")}


CLAIM_QUESTION = "State the claim you want tested"
GAP_QUESTION = "Choose which gaps"


async def next_gate(h: EngineHarness, run: str, after: dict[str, Any]) -> dict[str, Any]:
    pause = Backoff()
    async with asyncio.timeout(60):
        while True:
            gate = (await h.state(run)).get("open_gate")
            if gate and gate["gate_id"] != after["gate_id"]:
                return gate
            await pause()


async def gap_gate(h: EngineHarness, run: str) -> dict[str, Any]:
    """The gap question of a light run with a dataset. The run first asks for the student's claim;
    this answers it with a skip, checks the skip, and waits for the next question."""
    first = (await h.wait_phase(run, "awaiting_researcher", timeout=60))["open_gate"]
    assert CLAIM_QUESTION in first["prompt"]
    assert [o["option_id"] for o in first["options"]][:2] == ["state", "skip"]
    assert first["default_option_id"] == "skip"
    skipped = await h.answer(run, first["gate_id"], action="answer", option_id="skip")
    assert skipped.status_code == 200, skipped.text
    gate = await next_gate(h, run, first)
    # the researcher's checks of a round (screening, findings, certainty) come before the gaps;
    # agreeing with one keeps what the screeners, the extractor and code decided
    while GAP_QUESTION not in gate["prompt"] and "agree" in [
        o["option_id"] for o in gate["options"]
    ]:
        agreed = await h.answer(run, gate["gate_id"], action="answer", option_id="agree")
        assert agreed.status_code == 200, agreed.text
        gate = await next_gate(h, run, gate)
    assert GAP_QUESTION in gate["prompt"]
    # the agent proposed G1, so its proposal is the first option and the recommended one
    assert [o["option_id"] for o in gate["options"]][:2] == ["proposal", "choose"]
    assert gate["default_option_id"] == "proposal"
    return gate


async def selection_gate(
    h: EngineHarness, run: str, picked: list[str] | None = None
) -> dict[str, Any]:
    """The selection question: the claim is skipped and the gaps are answered first, with the ids
    in ``picked`` or else both gaps of the fixture map."""
    gate = await gap_gate(h, run)
    params = {"ids": picked or ["G1", "G2"]}
    answered = await h.answer(
        run, gate["gate_id"], action="answer", option_id="choose", params=params
    )
    assert answered.status_code == 200, answered.text
    after = await next_gate(h, run, gate)
    assert GAP_QUESTION not in after["prompt"]
    return after


async def run_light(h: EngineHarness, picked: list[str] | None = None) -> None:
    run = await h.create("light", inputs=create_inputs(h), permission_policy=POLICY)
    gate = await selection_gate(h, run, picked)
    if [o["option_id"] for o in gate["options"]][:2] == ["leave", "confirm"]:
        # the roles question comes first when the agent proposed a role for a third column; the
        # roles stay proposals, as these runs assert
        left = await h.answer(run, gate["gate_id"], action="answer", option_id="leave")
        assert left.status_code == 200, left.text
        gate = await next_gate(h, run, gate)
    answered = await h.answer(run, gate["gate_id"], action="answer", option_id="approve")
    assert answered.status_code == 200, answered.text
    await h.wait_phase(run, "published", timeout=60)
    await h.wait_delivered(run)


def assert_review(files: dict[str, tuple[Any, Any]]) -> None:
    """What every run must hold, whatever the mode."""
    base = LiteratureBase.model_validate(files["literature_base.json"][1])
    prisma = Prisma.model_validate(base.prisma_flow)
    assert (prisma.identified, prisma.duplicates_removed, prisma.screened) == (12, 4, 8)
    assert (prisma.included, prisma.excluded) == (4, 4)
    assert check_prisma(prisma, len(base.screening)) == []
    assert {k.value: v for k, v in prisma.excluded_by_reason.items()} == {
        "wrong_population": 2,
        "no_abstract": 1,
        "wrong_exposure": 1,
    }
    assert {e["round"] for e in base.search_log} == {1, 2}
    reasons = [s["reason"] for s in base.screening if not s["include"]]
    assert "no_abstract" in reasons and all(reasons)
    assert sum(1 for s in base.screening if len(s["decisions"]) == 3) == 1
    assert sorted(c["card_id"] for c in base.evidence_cards) == sorted(card_id(t) for t in INCLUDED)
    evidence_map = EvidenceMap.model_validate(base.evidence_map)
    assert [c.study_count for c in evidence_map.cells] == [2, 2]
    assert all(c.study_count == len(c.card_ids) and c.testable for c in evidence_map.cells)
    assert base.bibtex.count("@article{") == 4
    evidence = EvidenceArtifact.model_validate(files["evidence.json"][1])
    assert len(evidence.cards) == 4
    assert files["hypotheses.json"][0].primary is True
    assert {n: m.schema_id for n, (m, _) in files.items()} == {
        "hypotheses.json": "hypothesis.hypotheses/v2",
        "evidence.json": "hypothesis.evidence/v1",
        "literature_base.json": "hypothesis.literature_base/v1",
        "story.json": "stage.story/v1",
        # the stage's review, published for the Platform and the PI
        "review_findings.json": "review.findings/v1",
        "reviewed.json": "hypothesis.reviewed/v1",
        **({"hypothesis_set.json": "hypothesis.set/v1"} if "hypothesis_set.json" in files else {}),
    }


async def test_light_run_publishes_four_artifacts_with_every_contract_item_green(
    tmp_path, monkeypatch
):
    monkeypatch.setitem(SCRIPT, "search_log", TWO_ROUNDS)
    h, model = await start(tmp_path)
    async with h:
        await run_light(h)
        files = uploaded(h)
        assert set(files) == {
            "hypotheses.json",
            "evidence.json",
            "literature_base.json",
            "story.json",
            "hypothesis_set.json",
            "review_findings.json",
            "reviewed.json",
        }
        meta = files["hypotheses.json"][0]
        assert meta.metadata["gaps"] == []
        states = last_states(h)
        # a systematic review writes no brief; every other item is green
        assert states.pop("brief") == "not_applicable"
        # the run has no dataset, so no hypothesis can come from exploration rows
        assert states.pop("data_hypotheses") == "not_applicable"
        assert set(states.values()) == {"green"} and len(states) == 11
        assert_review(files)
        story = StageStory.model_validate(files["story.json"][1])
        assert story.decisions and {f.kind for f in story.figures} >= {
            "prisma_flow",
            "evidence_map",
        }
        artifact = HypothesesArtifact.model_validate(files["hypotheses.json"][1])
        assert [x.id for x in artifact.hypotheses] == ["H1", "H2"]
        selected = HypothesisSet.model_validate(files["hypothesis_set.json"][1])
        assert [(e.claim_key, e.primary) for e in selected.hypotheses] == [
            ("remote|satisfaction|>0", True),
            ("remote|pay|>0", False),
        ]
        assert selected.hypotheses[0].contribution_type.value == "replication"  # prior art found
        # A review this small is screened twice in full: the second screener reads every record
        # with an abstract (seven of the eight; one batch holds them) and settles one dispute.
        screening = files["literature_base.json"][1]["screening"]
        assert sum(1 for s in screening if len(s["decisions"]) >= 2) == 7
        assert (model.structured["second"], model.structured["third"]) == (1, 1)
        # the question for the student's claim, the researcher's checks of the round (screening,
        # findings, certainty), the gaps, then the selection
        assert h.platform.types().count("run.gate_opened") == 6
        assert [x.origin for x in artifact.hypotheses] == ["literature", "literature"]  # no claim


def tier(column: str, value: str, by: str) -> dict[str, Any]:
    """A record of the dataset stage placing ``column`` on the timeline."""
    status = "confirmed" if by == "researcher" else "proposed"
    return {
        "id": f"column_time:{column}#1",
        "kind": "column_time",
        "subject": column,
        "value": value,
        "by": by,
        "status": status,
        "stage": "dataset",
        "at": "2026-11-18",
    }


async def test_the_set_carries_the_snapshots_orders_and_an_argued_role_moves_none(
    tmp_path, monkeypatch
):
    """The agent argues two columns as common causes, whose order the dataset stage only proposed;
    the researcher confirmed a third as after the exposure, which the agent cannot argue as a
    common cause. The set carries every order as the snapshot held it, the researcher's still in
    force, the argued roles as the agent's proposal and the placed column as a mediator by
    code."""
    with_records = assessed_snapshot()
    with_records["decisions"] = [
        tier("Age", "concurrent", "agent"),
        tier("OrgSize", "before", "agent"),
        tier("YearsCode", "after", "researcher"),
    ]
    monkeypatch.setitem(globals(), "assessed_snapshot", lambda: with_records)
    columns = ("Age", "OrgSize")
    argued = {
        **H1,
        "direction_reason": "the cited cards report higher satisfaction",
        "confounders": [
            {"name": c.lower(), "column": c, "parts": common_cause_parts(c)} for c in columns
        ],
    }
    monkeypatch.setitem(SCRIPT, "hypotheses", [[("propose_hypothesis", h)] for h in (argued, H2)])
    h, _ = await start(tmp_path)
    async with h:
        await run_light(h)
        files = uploaded(h)
    records = HypothesisSet.model_validate(files["hypothesis_set.json"][1]).decisions

    def chain(subject: str) -> list[Any]:
        found = [r for r in records if (r.kind, r.subject) == ("column_time", subject)]
        return [(r.by, r.status, r.value, r.stage) for r in found]

    assert chain("Age") == [("agent", "proposed", "concurrent", "dataset")]
    assert chain("OrgSize") == [("agent", "proposed", "before", "dataset")]
    assert chain("YearsCode") == [("researcher", "confirmed", "after", "dataset")]
    for column in columns:
        held = in_force(records, "covariate_role", f"RemoteWork->JobSat:{column}")
        assert (held.value, held.by, held.status) == ("common_cause", "agent", "proposed")
    placed = in_force(records, "covariate_role", "RemoteWork->JobSat:YearsCode")
    assert (placed.value, placed.by) == ("mediator", "code")


def brief_of(exposure: str, outcome: str, third: list[dict[str, Any]], direction: dict[str, Any]):
    return {
        "exposure": exposure,
        "outcome": outcome,
        "third_variables": third,
        "direction": direction,
        "citable": direction["card_ids"],
    }


def common_cause_parts(name: str) -> dict[str, Any]:
    """The parts that make ``name`` a common cause of the pair."""
    said = f"{name} drives both the work setting and the outcome"
    answers = (
        ("exposure_changes_it", "no"),
        ("outcome_changes_it", "no"),
        ("it_changes_exposure", "yes"),
        ("it_changes_outcome", "yes"),
        ("fixed", "before"),
    )
    return {key: {"answer": answer, "sentence": said} for key, answer in answers}


def third(concept: str, column: str | None, title: str) -> dict[str, Any]:
    return {
        "concept": concept,
        "parts": common_cause_parts(concept),
        "column": column,
        "card_ids": [card_id(title)],
    }


#: The brief of both cells: age (fixed before the exposure on the timeline), organisation size
#: (fixed after it) and a rival no column measures for satisfaction, whose cards disagree; none
#: for pay, whose cards agree.
BRIEF = {
    "pairs": [
        brief_of(
            "remote",
            "satisfaction",
            [
                third("age", "Age", TITLES[0]),
                third("organisation size", "OrgSize", TITLES[1]),
                third("personality", None, TITLES[0]),
            ],
            {
                "expected": "> 0",
                "settled": "mixed",
                "card_ids": [card_id(TITLES[0]), card_id(TITLES[1])],
                "reason": "one card reports more satisfaction, one less",
            },
        ),
        brief_of(
            "remote",
            "pay",
            [],
            {
                "expected": "> 0",
                "settled": "settled",
                "card_ids": [card_id(TITLES[2]), card_id(TITLES[5])],
                "reason": "both cards report higher pay",
            },
        ),
    ]
}


async def test_a_brief_publishes_its_premises_with_their_cards_and_states_what_it_did_not_do(
    tmp_path, monkeypatch
):
    """The default depth: one round with strings aimed at each pair, one screener, and a brief.
    Each role and direction is a record with its cards; a common cause the timeline places before
    the exposure stands, the others and an unsettled direction are proposed. Code computes the size
    only where the cards agree in sign. The base says what the brief did not do."""
    with_timeline = assessed_snapshot()
    with_timeline["timeline"] = {"tiers": ["before", "concurrent", "after"], "columns": {}}
    with_timeline["decisions"] = [
        tier("Age", "before", "agent"),
        tier("RemoteWork", "concurrent", "agent"),
        tier("OrgSize", "after", "agent"),
        tier("JobSat", "after", "agent"),
        tier("ConvertedCompYearly", "after", "agent"),
    ]
    monkeypatch.setitem(globals(), "assessed_snapshot", lambda: with_timeline)
    monkeypatch.setitem(SCRIPT, "brief", [[("write_brief", BRIEF)]])
    # each cell of the scripted search holds two studies, so the stop rule asks for two
    h, model = await start(
        tmp_path, {"review_depth": "brief", "brief_search_rounds": 1, "min_studies_per_cell": 2}
    )
    async with h:
        await run_light(h)
        files = uploaded(h)
    states = last_states(h)
    assert (states["brief"], states["stopping"], states["screening"]) == ("green",) * 3
    base = LiteratureBase.model_validate(files["literature_base.json"][1])
    # one round, with the strings aimed at the confounding, mechanism and size of each pair
    assert {e["round"] for e in base.search_log} == {1}
    queries = {e["query"] for e in base.search_log}
    assert {f"Remote work Pay {aim}" for aim in ("confounding", "mechanism", "meta-analysis")} <= (
        queries
    )
    # one screener: no second or third decision, and the method says so
    assert (model.structured["second"], model.structured["third"]) == (0, 0)
    assert all(len(s["decisions"]) == 1 for s in base.screening)
    method = Prisma.model_validate(base.prisma_flow).method
    assert method is not None
    assert (method.depth, method.screeners, method.rounds_allowed, method.rounds_run) == (
        "brief",
        1,
        1,
        1,
    )
    assert method.sources_asked == ["openalex"] and method.sources_failed == {}
    assert method.not_done
    assert sorted(c["card_id"] for c in base.evidence_cards) == sorted(card_id(t) for t in INCLUDED)
    # the records of the brief, with their cards
    records = base.decisions

    def held(kind: str, subject: str) -> tuple[Any, ...]:
        found = in_force(records, kind, subject)
        assert found is not None, (kind, subject)
        return found.value, found.by, found.status, found.evidence_refs

    cards = {t: f"card:{card_id(t)}" for t in TITLES}
    roles = "covariate_role", "RemoteWork->JobSat:"
    # a role is a premise of the claim: a card speaks of other populations, so the agent's role
    # stays a proposal however well it is cited
    assert held(roles[0], roles[1] + "Age") == (
        "common_cause",
        "agent",
        "proposed",
        [cards[TITLES[0]]],
    )
    # the role is derived from the parts the agent stated, and the record carries them
    age = in_force(records, roles[0], roles[1] + "Age")
    assert age.parts is not None and age.parts.fixed.answer == "before"
    assert (
        age.parts.it_changes_outcome.answer == "yes" and age.parts.it_changes_outcome.source == ""
    )
    assert held(roles[0], roles[1] + "OrgSize")[2] == "proposed"
    assert held(roles[0], roles[1] + "personality")[2] == "proposed"
    assert held("direction", "RemoteWork->JobSat")[:3] == ("> 0", "agent", "proposed")
    assert held("direction", "RemoteWork->ConvertedCompYearly") == (
        "> 0",
        "agent",
        "standing",
        [cards[TITLES[2]], cards[TITLES[5]]],
    )
    # the size, computed by code: none where the cards disagree in sign, the smallest r where
    # they agree
    sizes = {(e["exposure"], e["outcome"]): e["effect_size"] for e in base.brief}
    assert sizes[("remote", "satisfaction")]["margin"]["value"] is None
    assert sizes[("remote", "satisfaction")]["margin"]["limitation"]
    assert sizes[("remote", "pay")]["margin"]["value"] == 0.08
    assert sizes[("remote", "pay")]["range"]["card_ids"] == sorted(
        [card_id(TITLES[2]), card_id(TITLES[5])]
    )
    # the set carries the brief's records
    selected = HypothesisSet.model_validate(files["hypothesis_set.json"][1])
    assert in_force(selected.decisions, roles[0], roles[1] + "Age").status == "proposed"


async def test_auto_run_keeps_the_agents_selection_as_its_assumption_with_no_gate(
    tmp_path, monkeypatch
):
    monkeypatch.setitem(SCRIPT, "search_log", TWO_ROUNDS)
    # the top gap alone is chosen: the first hypothesis sits on its cell, the second is a theory
    off_the_gap = {**H2, "basis": "theory", "mechanism": "Remote work widens the labour market."}
    monkeypatch.setitem(
        SCRIPT, "hypotheses", [[("propose_hypothesis", H1)], [("propose_hypothesis", off_the_gap)]]
    )
    h, _ = await start(tmp_path)
    async with h:
        run = await h.create("auto", inputs=create_inputs(h))
        await h.wait_phase(run, "published", timeout=60)
        await h.wait_delivered(run)
        files = uploaded(h)
        # the agent's selection stands: it is not a point the researcher answers in auto mode, so
        # the set is met and handed over with no gate and no gap that says it waits
        handed = HypothesisSet.model_validate(files["hypothesis_set.json"][1])
        assert [x.id for x in handed.hypotheses] == ["H1", "H2"]
        gaps = files["hypotheses.json"][0].metadata["gaps"]
        assert not any(g.startswith("selected_set:") for g in gaps)
        assert not any("handed over without a valid selection" in g for g in gaps)
        assert last_states(h)["selected_set"] == "green"
        # a systematic review writes no brief
        assert last_states(h)["brief"] == "not_applicable"
        other = ("selected_set", "brief", "data_hypotheses")
        assert last_states(h)["data_hypotheses"] == "not_applicable"  # no dataset
        assert {k: v for k, v in last_states(h).items() if k not in other} == {
            k: "green" for k in last_states(h) if k not in other
        }
        assert_review(files)
        artifact = HypothesesArtifact.model_validate(files["hypotheses.json"][1])
        assert [x.id for x in artifact.hypotheses] == ["H1", "H2"]  # all proposed ones
        assert h.platform.types().count("run.gate_opened") == 0
        # the away researcher states no claim, and the run records that it assumed so
        _, gap_choice, by_policy = h.platform.of_type("hypothesis.assumption")
        assert workspace_object(h, "student_claim")["status"] == "skipped"
        assert gap_choice.payload["question"].startswith("Which gaps")
        # and that the set it handed over was chosen by the policy, not approved by a researcher
        assert by_policy.payload["question"] == SET_BY_POLICY
        assert [x.origin for x in artifact.hypotheses] == ["literature", "literature"]


async def _first_of_a_set(tmp_path, monkeypatch, on_satisfaction):
    """The first hypothesis of a published set that holds ``on_satisfaction`` and H2. Two claims on
    one pair of columns are one claim, so a run holds one of H1 and H3."""
    monkeypatch.setitem(
        SCRIPT, "hypotheses", [[("propose_hypothesis", h)] for h in (on_satisfaction, H2)]
    )
    selection = {"ids": ["H1", "H2"], "primary": "H1"}
    monkeypatch.setitem(SCRIPT, "selected_set", [[("select_set", selection)]])
    h, _ = await start(tmp_path)
    async with h:
        await run_light(h)
        return HypothesisSet.model_validate(uploaded(h)["hypothesis_set.json"][1]).hypotheses[0]


async def test_a_hypothesis_whose_only_quote_contradicts_it_is_not_a_replication(
    tmp_path, monkeypatch
):
    """H3 expects less satisfaction and cites a card that reports more: code answers no for the
    quote, so the label is search_limited and no prior effect range is kept."""
    first = await _first_of_a_set(tmp_path, monkeypatch, H3)
    assert first.contribution_type.value == "search_limited"
    assert first.prior_effect_range is None


# The agent proposes the candidate of rank 1 of the scan below: pay goes with satisfaction.
DATA_CANDIDATE = {
    **hypothesis("Higher pay goes with higher satisfaction.", "satisfaction", [], "JobSat"),
    "exposure": "pay",
    "variables": {"exposure": ["ConvertedCompYearly"], "outcome": ["JobSat"], "covariates": []},
    "card_ids": [],
    "confounders": [{"name": "organisation size", "card_ids": [card_id(TITLES[0])]}],
    "scan_rank": 1,
}


def scanned_snapshot(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """The fixture snapshot with rows set aside for exploration, and a scan whose one pair that
    clears the rate is pay -> satisfaction; the arguments of each scan the run asks for are kept."""
    with_exploration = assessed_snapshot()
    with_exploration["split"]["fractions"] = {
        "exploration": 0.3,
        "confirmation": 0.55,
        "reserve": 0.15,
    }
    monkeypatch.setitem(globals(), "assessed_snapshot", lambda: with_exploration)
    asked: list[dict[str, Any]] = []

    def answer(_ctx: Any, _snapshot: Any, args: dict[str, Any]) -> dict[str, Any]:
        asked.append(args)
        tests = [
            {
                "exposure": exposure,
                "outcome": "JobSat",
                "estimate": {"abs": 0.4321, "negative": False},
                "se": 0.05,
                "p_value": 1e-6 if exposure == "ConvertedCompYearly" else 0.8,
                "n": 900,
                "effect": 0.2,
            }
            for exposure in args["exposures"]
        ]
        return {"exposure_scan": {"tests": tests, "skipped": 0, "n_rows": 900}}

    monkeypatch.setattr(exploration, "_answer", answer)
    return asked


async def test_a_candidate_of_the_scan_the_agent_proposes_reaches_the_set_with_its_trace(
    tmp_path, monkeypatch
):
    """Code reads the exploration rows in the prelude and stores nothing from them; the agent
    proposes the pair that clears the rate, and the hypothesis carries origin data and its trace."""
    asked = scanned_snapshot(monkeypatch)
    monkeypatch.setitem(
        SCRIPT, "hypotheses", [[("propose_hypothesis", h)] for h in (H1, H2, DATA_CANDIDATE)]
    )
    selection = {"ids": ["H1", "H2", "H3"], "primary": "H2"}
    monkeypatch.setitem(SCRIPT, "selected_set", [[("select_set", selection)]])
    h, _ = await start(tmp_path)
    async with h:
        await run_light(h)
        files = uploaded(h)
        (args,) = asked
        assert args["rows"]["parts"] == ["exploration"]
        stored = HypothesisSet.model_validate(files["hypothesis_set.json"][1]).hypotheses
        assert stored[0].origin.value != "data"  # the agent proposed first
        (first,) = [h for h in stored if h.origin.value == "data"]
        assert first.basis.value == "data"
        assert (first.exposure, first.outcome) == (["ConvertedCompYearly"], ["JobSat"])
        assert (first.exploration.rank, first.exploration.rows) == (1, 900)
        assert first.exploration.pairs_tested == len(args["exposures"])
        assert first.prior_effect_range is None
        published = HypothesesArtifact.model_validate(files["hypotheses.json"][1])
        assert [h.origin for h in published.hypotheses].count("data") == 1


async def test_the_paper_stage_reads_the_cards_with_findings_and_quotes_from_their_abstracts(
    tmp_path,
):
    """The published artifacts are read the way the writing stage reads them: the contract models. A
    card that failed to validate would be read as no card at all."""
    h, _ = await start(tmp_path)
    async with h:
        await run_light(h)
        files = uploaded(h)
        hypotheses = HypothesesArtifact.model_validate_json(json.dumps(files["hypotheses.json"][1]))
        cards = EvidenceArtifact.model_validate_json(json.dumps(files["evidence.json"][1])).cards
        assert len(cards) == len(INCLUDED)
        published = {x.id for x in hypotheses.hypotheses}
        assert published and {i for c in cards for i in c.hypothesis_ids} <= published
        assert {r for x in hypotheses.hypotheses for r in x.evidence_refs} <= {
            c.card_id for c in cards
        }
        for card in cards:
            assert card.abstract and card.doi and card.findings
            source = normalise_quote(card.abstract)
            assert normalise_quote("a sentence this abstract never says") not in source
            for quotes in card.quotes.values():
                assert all(normalise_quote(q) in source for q in quotes)
            for sentence in re.split(r"(?<=\.)\s+", card.findings):
                assert normalise_quote(sentence.removesuffix(".")) in source
        assert any(c.data for c in cards)


def workspace_object(h: EngineHarness, name: str) -> Any:
    """The latest version of a workspace object the run wrote."""
    paths = sorted(h.runs_root.rglob(f"{name}.v*.json"), key=lambda p: int(p.suffixes[0][2:]))
    return json.loads(paths[-1].read_text(encoding="utf-8"))


async def test_auto_run_takes_the_top_gap_and_records_that_nobody_confirmed_it(
    tmp_path, monkeypatch
):
    monkeypatch.setitem(
        SCRIPT, "hypotheses", [[("propose_hypothesis", H1)], [("propose_hypothesis", H3)]]
    )
    h, _ = await start(tmp_path)
    async with h:
        run = await h.create("auto", inputs=create_inputs(h))
        await h.wait_phase(run, "published", timeout=60)
        chosen = workspace_object(h, "selected_gaps")
        assert (chosen["ids"], chosen["confirmed"], chosen["by"]) == (["G1"], False, "code")
        assert [a["gap_id"] for a in workspace_object(h, "gap_anatomy")] == ["G1"]


class CostlyFirstScreen(ScriptedReview):
    """The first call of the first screener reports ``tokens``: more than the share of the stage's
    tokens that the search may use."""

    def __init__(self, tokens: int) -> None:
        super().__init__()
        self.tokens = tokens

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], **kw: Any):
        reply = super().complete(messages, tools, **kw)
        if messages[0]["content"].startswith("You are the first screener") and self.tokens:
            reply, self.tokens = dataclasses.replace(reply, usage=Usage(self.tokens, 0)), 0
        return reply


@pytest.mark.parametrize("tokens", [100_000, 0])
async def test_a_token_budget_that_ends_the_screening_is_stated_as_a_limit_of_the_review(
    tmp_path, monkeypatch, tokens
):
    """The run's budget is the only ceiling. When the first screening call uses all of it, the
    stage ends on what it holds and the review states why; with no such call (the control), the
    review is not cut and holds no limit."""
    monkeypatch.setitem(
        SCRIPT, "hypotheses", [[("propose_hypothesis", H1)], [("propose_hypothesis", H3)]]
    )
    h = budget_harness(tmp_path, CostlyFirstScreen(tokens))
    async with h:
        run = await h.create("auto", inputs=create_inputs(h))
        await h.wait_phase(run, "published", timeout=60)
        await h.wait_delivered(run)
        if tokens:
            limit = workspace_object(h, "review_limit")
            assert "token budget" in limit["reason"]
        else:
            assert not list(h.runs_root.rglob("review_limit.v*.json"))
            assert workspace_object(h, "cards")


class TimedOutSecondScreen(ScriptedReview):
    """The batch of the first screener that holds the fifth record always runs out of its
    deadline; the others answer."""

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], **kw: Any):
        if messages[0]["content"].startswith("You are the first screener") and (
            TITLES[4] in messages[1]["content"]
        ):
            raise CallDeadline("the call outlasted its limit")
        return super().complete(messages, tools, **kw)


async def test_a_screening_batch_that_runs_out_of_time_leaves_the_other_batches_and_the_cards(
    tmp_path, monkeypatch
):
    monkeypatch.setitem(SCRIPT, "hypotheses", [[("propose_hypothesis", H1)]])
    model = TimedOutSecondScreen()
    kit = Kit(literature=lambda _ctx, _settings: FixtureLiterature())
    h = EngineHarness(
        build_spec(kit),
        tmp_path / "runs",
        client_factory=lambda role, _config, _usage, _settings: model,
        token_cap=1_000_000,
        settings={
            "literature_inter_query_delay_sec": 0,
            "min_screened": 1,
            "review_depth": "systematic",
            "screening_batch": 2,
            "screening_concurrency": 1,
        },
    )
    async with h:
        run = await h.create("auto", inputs=create_inputs(h))
        await h.wait_phase(run, "published", timeout=60)
        screened = {s["record_id"] for s in workspace_object(h, "screening")}
        # the batch that cannot finish stays unscreened and pending; every other batch is kept
        assert len(screened) == 6
        assert workspace_object(h, "cards")


class CostlyFirstCard(ScriptedReview):
    """The first evidence card costs ``tokens``: the token budget ends the reading after it."""

    def __init__(self, tokens: int) -> None:
        super().__init__()
        self.tokens = tokens

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], **kw: Any):
        reply = super().complete(messages, tools, **kw)
        if messages[0]["content"].startswith("You fill one evidence card") and self.tokens:
            reply, self.tokens = dataclasses.replace(reply, usage=Usage(self.tokens, 0)), 0
        return reply


async def cards_read_before_a_cut(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, priority: list[str]
) -> tuple[list[str], dict[str, Any]]:
    """The cards stored when the reserve cuts the reading after its first part of two, and the
    limit the cut recorded."""
    monkeypatch.setitem(
        SCRIPT,
        "search_log",
        [[("review_round", {**FIRST_ROUND, "priority": priority})]],
    )
    monkeypatch.setitem(
        SCRIPT, "hypotheses", [[("propose_hypothesis", H1)], [("propose_hypothesis", H3)]]
    )
    model = CostlyFirstCard(100_000)
    kit = Kit(literature=lambda _ctx, _settings: FixtureLiterature())
    h = EngineHarness(
        build_spec(kit),
        tmp_path,
        client_factory=lambda role, _config, _usage, _settings: model,
        token_cap=100_000,
        settings={
            "literature_inter_query_delay_sec": 0,
            "min_screened": 1,
            "review_depth": "systematic",
            "card_concurrency": 1,
        },
    )
    async with h:
        run = await h.create("auto", inputs=create_inputs(h))
        await h.wait_phase(run, "published", timeout=60)
        await h.wait_delivered(run)
        limit = workspace_object(h, "review_limit")
        assert limit["reason"]
        return [c["card_id"] for c in workspace_object(h, "cards")], limit


async def test_a_cut_keeps_the_records_the_agent_put_first(tmp_path, monkeypatch):
    wanted = card_id(TITLES[2])
    first, plain = await cards_read_before_a_cut(tmp_path / "plain", monkeypatch, [])
    # control: without a priority the first record of the screening is read before the budget ends
    assert wanted[5:] not in [c[5:] for c in first] and len(first) == 1
    assert (plain["order"], plain["priority"]) == ("screening", None)
    second, chosen = await cards_read_before_a_cut(tmp_path / "chosen", monkeypatch, [wanted[5:]])
    assert wanted in second and len(second) == 1
    # the limit says whose order the reading followed, so the map can say it
    assert (chosen["order"], chosen["priority"]) == ("agent", {"listed": 1, "read": 1})


#: A review item that turns red only once the selection is stored, as the appraisals of dropped
#: cards did in a live run: it opens a repair task of the review after the approval.
LATE = "late_review"


def late_review_after_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    from logos_engine.harness import CheckResult, ContractItem

    def check(ws: Any) -> CheckResult:
        if ws.get("selected_set") is None:
            return CheckResult(True)
        return CheckResult(False, "the review changed after the selection")

    late = ContractItem(LATE, LATE, check, outcome=engine.REVIEW, label="a late review item")
    monkeypatch.setattr(engine, "CONTRACT", [*engine.CONTRACT, late])
    amended = {**PROTOCOL, "exposures": TELEWORK, "amendment_reason": REASON}
    monkeypatch.setitem(SCRIPT, LATE, [[("write_protocol", amended)], [("lock_protocol", {})]])


def budget_harness(tmp_path: Path, model: ScriptedReview) -> EngineHarness:
    kit = Kit(literature=lambda _ctx, _settings: FixtureLiterature())
    return EngineHarness(
        build_spec(kit),
        tmp_path / "runs",
        client_factory=lambda role, _config, _usage, _settings: model,
        token_cap=100_000,
        settings={
            "literature_inter_query_delay_sec": 0,
            "min_screened": 1,
            "review_depth": "systematic",
            "screening_batch": 2,
            "max_search_rounds": 1,
            "screening_concurrency": 1,
        },
    )


REVIEW_OBJECTS = ("protocol", "screening", "cards", "evidence_map")


async def test_after_the_approval_a_repair_task_cannot_rewrite_the_review_of_the_set(
    tmp_path, monkeypatch
):
    """The state of the live run: the search budget is spent, the stopping rule is unmet, the
    researcher approves the set, and a review item turns red after it. Its repair task tries to
    amend and lock the protocol: both calls are refused, the review the set rests on stays as it
    was, and the selection is not asked again."""
    late_review_after_selection(monkeypatch)
    monkeypatch.setitem(
        SCRIPT, "hypotheses", [[("propose_hypothesis", H1)], [("propose_hypothesis", H3)]]
    )
    h = budget_harness(tmp_path, ScriptedReview())
    async with h:
        run = await h.create("light", inputs=create_inputs(h), permission_policy=POLICY)
        gate = await selection_gate(h, run, ["G1"])
        before = {name: workspace_object(h, name) for name in REVIEW_OBJECTS}
        answered = await h.answer(run, gate["gate_id"], action="answer", option_id="approve")
        assert answered.status_code == 200, answered.text
        await h.wait_phase(run, "published", timeout=60)
        await h.wait_delivered(run)
        refused = [
            e.payload
            for e in h.platform.of_type("hypothesis.action")
            if e.payload["outcome"] == "refused"
            and e.payload["action"] in (DRAFT_PROTOCOL.name, ACCEPT_PROTOCOL)
        ]
        assert refused and all(p["reason"] == FROZEN for p in refused)
        assert {name: workspace_object(h, name) for name in REVIEW_OBJECTS} == before
        asked = [
            e
            for e in h.platform.of_type("hypothesis.ask_user")
            if "Choose which hypotheses" in json.dumps(e.payload)
        ]
        assert len(asked) == 1
        assert last_states(h)["selected_set"] == "green"


async def test_positive_control_before_the_approval_with_budget_left_the_protocol_is_amended(
    tmp_path, monkeypatch
):
    """The agent can amend, lock and search again before the selection is approved."""
    monkeypatch.setitem(SCRIPT, "search_log", TWO_ROUNDS)
    h, _ = await start(tmp_path)
    async with h:
        await run_light(h)
        protocol = workspace_object(h, "protocol")
        assert protocol["version"] == 2 and protocol["locked"]
        assert not [
            e
            for e in h.platform.of_type("hypothesis.action")
            if e.payload["outcome"] == "refused"
            and e.payload["action"] in (DRAFT_PROTOCOL.name, ACCEPT_PROTOCOL)
        ]


async def test_a_draft_hypothesis_comes_before_the_second_round_which_names_it(
    tmp_path, monkeypatch
):
    """A draft is proposed in the review task, the next round says which hypothesis it serves, the
    revision keeps the earlier version, and a judgement cites cards outside the claim's own cell."""
    revised = {
        **H1,
        "statement": "Remote developers are somewhat more satisfied.",
        "changed_because": "the second round added no study that points the other way",
    }
    outside = {"H1": card_id(TITLES[2]), "H2": card_id(TITLES[0])}  # the other claim's cell
    judged = [
        ("H1", "unsupported", "the pay study does not bear on satisfaction"),
        ("H2", "mixed", "only the satisfaction study speaks to the mechanism"),
    ]
    monkeypatch.setitem(
        SCRIPT,
        "search_log",
        [
            [("review_round", FIRST_ROUND)],
            [("propose_hypothesis", H1)],
            [("review_round", {"serves": ["H1"], "queries": [ROUND_2], "reason": REASON})],
            [("propose_hypothesis", revised)],
            [("propose_hypothesis", H2)],
            [
                (
                    "judge_prior_support",
                    {
                        "hypothesis_id": hid,
                        "judgement": judgement,
                        "reason": reason,
                        "card_ids": [outside[hid]],
                    },
                )
                for hid, judgement, reason in judged
            ],
            [("read_object", {"name": "cards", "keys": list(outside.values())})],
        ],
    )
    h, _ = await start(tmp_path)
    async with h:
        await run_light(h)
        calls = [
            (e.payload["tool"], e.payload["ok"])
            for e in h.platform.of_type("hypothesis.agent.tool")
        ]
        draft = calls.index(("propose_hypothesis", True))
        rounds = [i for i, (tool, ok) in enumerate(calls) if tool == "review_round" and ok]
        assert rounds[0] < draft < rounds[1]
        assert ("read_object", True) in calls
        assert all(ok for tool, ok in calls if tool == "judge_prior_support")
        kept = workspace_object(h, "hypothesis_history")
        assert [(v["id"], v["version"], v["replaced_because"]) for v in kept] == [
            ("H1", 1, revised["changed_because"])
        ]
        said = workspace_object(h, "prior_support")
        assert {k: (v["judgement"], v["card_ids"]) for k, v in said.items()} == {
            "H1": ("unsupported", [outside["H1"]]),
            "H2": ("mixed", [outside["H2"]]),
        }


async def test_a_stage_past_its_time_limit_ends_on_its_best_output_and_names_the_limit(
    tmp_path, monkeypatch
):
    """With no active time left no repair task starts: the red items stay gaps that say the time
    limit ended them, and the run still hands over."""
    monkeypatch.setattr(engine, "BUDGETS", Budgets(stage_s=0, call_s=120, task_s=300))
    h, model = await start(tmp_path)
    async with h:
        run = await h.create("light", inputs=create_inputs(h), permission_policy=POLICY)
        first = (await h.wait_phase(run, "awaiting_researcher", timeout=60))["open_gate"]
        assert CLAIM_QUESTION in first["prompt"]
        answered = await h.answer(run, first["gate_id"], action="answer", option_id="skip")
        assert answered.status_code == 200, answered.text
        await h.wait_phase(run, "published", timeout=60)
        await h.wait_delivered(run)
        gaps = uploaded(h)["hypotheses.json"][0].metadata["gaps"]
    assert any(TIME_LIMIT.format(seconds=0) in g for g in gaps), gaps
    assert model.repair is None  # no repair task ever started


STUDENT_WORDS = "Developers who work remotely are more satisfied with their jobs than office staff."


def entry_inputs(h: EngineHarness, **case: Any) -> dict[str, Any]:
    inputs = create_inputs(h)
    inputs["params"]["case"] = {**CASE, **case}
    return inputs


def by_code_calls(h: EngineHarness) -> list[str]:
    """The names of the calls code made, in the order the run made them."""
    spans = h.platform.of_type("hypothesis.span")
    return [e.payload["name"] for e in spans if e.payload["kind"] == "by_code"]


@pytest.mark.parametrize(
    ("kind", "drafted"),
    [("test", True), ("explain", False)],  # explain: the positive control, nothing is drafted
)
async def test_a_claim_is_h1_in_the_students_words_before_the_review_and_a_brief_follows(
    tmp_path, kind, drafted
):
    # the fixture is a systematic review unless the intent says test, and a brief of one round
    h, _ = await start(tmp_path, {"brief_search_rounds": 1})
    async with h:
        case = {
            "intent": {"kind": kind, "text": "Check what I believe about remote work"},
            "problem": {"text": STUDENT_WORDS},
        }
        run = await h.create("light", inputs=entry_inputs(h, **case), permission_policy=POLICY)
        await gap_gate(h, run)
        calls = by_code_calls(h)
        limits = workspace_object(h, "limits")
        assert ("record_case_claim" in calls) is drafted
        assert (limits["review_depth"], limits["max_search_rounds"]) == (
            ("brief", 1) if drafted else ("systematic", 2)
        )
        if drafted:
            # code drafted it before the first search round and before the first agent task
            types = h.platform.types()
            assert calls[0] == "record_case_claim"
            first = next(
                i
                for i, e in enumerate(h.platform.events)
                if e.type == "hypothesis.span" and e.payload["name"] == "record_case_claim"
            )
            assert first < types.index("hypothesis.search_progress")
            assert first < types.index("hypothesis.agent.turn")
            h1 = workspace_object(h, "hypotheses")[0]
            assert (h1["id"], h1["origin"], h1["basis"]) == ("H1", "student", "question")
            assert h1["statement"] == STUDENT_WORDS
            assert h1["student_words"]["claim"] == STUDENT_WORDS
        else:
            assert not list(h.runs_root.rglob("hypotheses.v*.json"))


@pytest.mark.parametrize("refused", [False, True])
async def test_a_stated_claim_is_not_put_as_a_set_alone_before_the_hypotheses_are_weighed(
    tmp_path, monkeypatch, refused
):
    """H1 is written by code from the researcher's words, and the literature review is settled
    with it standing: the set is still the agent's to propose, so the one question about the set
    comes after the task of the hypotheses, offers H2 beside H1, and is asked once. A set they
    refuse with no words is answered: code puts its own set once, and no set twice."""
    monkeypatch.setitem(SCRIPT, "brief", [[("write_brief", BRIEF)]])
    # the claim is H1, so the task of the hypotheses proposes the second before it selects both
    monkeypatch.setitem(
        SCRIPT,
        "literature_hypotheses",
        [
            [("propose_hypothesis", H2)],
            [("propose_hypothesis", {**H1, "basis": "question"})],
            [("write_rivals", {})],
            [("confirm_covariate_roles", {})],
            [
                (
                    "select_set",
                    {
                        "ids": ["H1", "H2", "H3"],
                        "primary": "H3",
                    },
                )
            ],
        ],
    )
    h, _ = await start(tmp_path, {"brief_search_rounds": 1, "min_studies_per_cell": 2})
    async with h:
        case = {
            "intent": {"kind": "test", "text": "Check what I believe about remote work"},
            "problem": {"text": STUDENT_WORDS},
        }
        run = await h.create("light", inputs=entry_inputs(h, **case), permission_policy=POLICY)
        gate = await selection_gate(h, run)
        if [o["option_id"] for o in gate["options"]][:2] == ["leave", "confirm"]:
            left = await h.answer(run, gate["gate_id"], action="answer", option_id="leave")
            assert left.status_code == 200, left.text
            gate = await next_gate(h, run, gate)
        assert gate["action"] == SELECT_SET
        calls = by_code_calls(h)
        assert "record_case_claim" in calls and "select_set" not in calls
        if refused:
            # the agent's set is refused: code puts its own once, which is refused too, and the
            # stage ends with the set it holds instead of asking a third time
            for turn in range(2):
                no = await h.answer(run, gate["gate_id"], action="answer", option_id="reject")
                assert no.status_code == 200, no.text
                if turn == 0:
                    gate = await next_gate(h, run, gate)
                    assert gate["action"] == SELECT_SET
            await h.wait_phase(run, "published", timeout=60)
        else:
            answered = await h.answer(run, gate["gate_id"], action="answer", option_id="approve")
            assert answered.status_code == 200, answered.text
            await h.wait_phase(run, "published", timeout=60)
            # the set the researcher approved holds H2 beside the claim they stated
            assert {"H1", "H2"} <= set(workspace_object(h, "selected_set")["ids"])
        asked = [
            e
            for e in h.platform.of_type("run.gate_opened")
            if e.payload.get("action") == SELECT_SET
        ]
        assert len(asked) == (2 if refused else 1)


class LookupLiterature(FixtureLiterature):
    """The fixture literature, with a lookup that knows one DOI."""

    def __init__(self) -> None:
        super().__init__()
        self.asked: list[list[str]] = []

    async def lookup(self, dois: list[str]) -> SearchReport:
        self.asked.append(list(dois))
        return SearchReport(papers=[paper(TITLES[1])] if paper(TITLES[1]).doi in dois else [])


async def test_a_reference_with_a_doi_is_the_first_record_of_the_search_from_the_researcher(
    tmp_path,
):
    literature = LookupLiterature()
    model = ScriptedReview()
    h = EngineHarness(
        build_spec(Kit(literature=lambda _ctx, _settings: literature)),
        tmp_path / "runs",
        client_factory=lambda role, _config, _usage, _settings: model,
        settings={"literature_inter_query_delay_sec": 0, "min_screened": 1},
    )
    await h.start()
    seed, gone = paper(TITLES[1]).doi, "10.1000/not.there"
    async with h:
        refs = [
            {"citation": f"Doe 2020, doi:{seed}."},
            {"citation": gone},
            {"citation": "A title"},
            # the record of the run's own dataset: Writing cites it, the literature search skips it
            {"citation": "10.1000/the.dataset", "role": "data"},
        ]
        run = await h.create(
            "light", inputs=entry_inputs(h, references=refs), permission_policy=POLICY
        )
        await gap_gate(h, run)
        log = workspace_object(h, "search_log")
        records = workspace_object(h, "records")
        lookup = workspace_object(h, "reference_lookup")
    assert literature.asked[0] == [seed, gone]  # screening looks up its own records later
    assert lookup == {"asked": [seed, gone], "missing": [gone]}
    assert (log[0]["source"], log[0]["query"], log[0]["round"]) == ("researcher", f"doi:{seed}", 1)
    assert log[0]["record_ids"] == [records[0]["record_id"]]
    assert records[0]["doi"] == seed


async def test_a_record_is_read_deeply_only_for_a_reason_the_agent_states(tmp_path, monkeypatch):
    named = card_id(TITLES[0])[5:]
    monkeypatch.setitem(
        SCRIPT,
        "search_log",
        [
            [
                (
                    "review_round",
                    {
                        "reason": "the first round",
                        "screen": [named, EXTRACT[1]["record_id"]],
                        "extract": [EXTRACT[1]],
                        "deep": [
                            {
                                "record_id": named,
                                "kind": "mechanism",
                                "reason": "its methods may show how the exposure acts",
                            }
                        ],
                    },
                )
            ]
        ],
    )
    related = {
        **H2,
        "card_ids": [card_id(TITLES[0])],
        "confounders": H1["confounders"],
        "basis": "theory",
        "mechanism": "Remote work widens the labour market.",
    }
    monkeypatch.setitem(
        SCRIPT, "hypotheses", [[("propose_hypothesis", H1)], [("propose_hypothesis", related)]]
    )
    h, _ = await start(tmp_path)
    async with h:
        run = await h.create("auto", inputs=create_inputs(h))
        await h.wait_phase(run, "published", timeout=60)
        await h.wait_delivered(run)
        cards = {c["record_id"]: c for c in workspace_object(h, "cards")}
        base = LiteratureBase.model_validate(uploaded(h)["literature_base.json"][1])
        assert base.prisma_flow["not_screened_by_reason"]["deferred"] > 0
        assert {s["record_id"] for s in base.screening} == {named, EXTRACT[1]["record_id"]}
        assert any(
            gap["outcome"] == "pay" and gap["study_count"] == 0 and gap["status"] == "evidence_gap"
            for gap in base.prisma_flow["method"]["coverage_gaps"]
        )
        handed = HypothesisSet.model_validate(uploaded(h)["hypothesis_set.json"][1])
        pay = next(h for h in handed.hypotheses if h.outcome == ["ConvertedCompYearly"])
        assert pay.evidence_trail[0]["card_ids"] == [card_id(TITLES[0])]
        assert pay.prior_effect_range is None
        assert (
            cards[named]["deep_reason"] == "mechanism: its methods may show how the exposure acts"
        )
        abstract_only = EXTRACT[1]["record_id"]
        assert cards.keys() == {named, abstract_only}
        assert cards[abstract_only]["extraction_reason"] == f"cell: {EXTRACT[1]['reason']}"
        assert "deep_reason" not in cards[abstract_only]
        unread = workspace_object(h, "fulltext_unread")
        assert named not in unread or unread[named] != "no_deep_reading_stated"
        assert unread[abstract_only] == "no_deep_reading_stated"


async def test_a_revision_of_a_review_the_budget_cut_goes_on_from_its_workspace(
    tmp_path, monkeypatch
):
    """The first run ends on its token budget with the review cut short. The revision starts from
    that workspace: the record and one event say so, no search runs again and the protocol is the
    one the first run locked."""
    monkeypatch.setitem(
        SCRIPT, "hypotheses", [[("propose_hypothesis", H1)], [("propose_hypothesis", H3)]]
    )
    h = budget_harness(tmp_path, CostlyFirstScreen(100_000))
    async with h:
        first = await h.create("auto", inputs=create_inputs(h))
        await h.wait_phase(first, "published", timeout=60)
        await h.wait_delivered(first)
        searched = len(workspace_object(h, "search_log"))
        feedback = [
            {
                "source_stage_key": "experiment_design",
                "note": "go on",
                "findings": [
                    {
                        "finding_id": "f1",
                        "anchor": {"locator": "section 1"},
                        "severity": "major",
                        "issue": "problem 1",
                        "author": "pi",
                    }
                ],
            }
        ]
        inputs = {
            **create_inputs(h),
            "prior_engine_run_id": first,
            "revision": True,
            "feedback": feedback,
        }
        second = await h.create("auto", stage_run_id="sr-2", inputs=inputs)
        await h.wait_phase(second, "published", timeout=60)
        events = await h.events(second)
        record = h.manager.runs[second].store.record
        revising = [e for e in events if e["type"] == "hypothesis.run_revising"]
        assert record.revision_reused
        (said,) = revising
        assert said["payload"]["workspace_objects"] > 0 and said["payload"]["findings"] == 1
        # the earlier search stands: the revision runs none again
        assert len(workspace_object(h, "search_log")) == searched

        def actions(found: list[dict[str, Any]]) -> set[str]:
            return {e["payload"]["action"] for e in found if e["type"] == "hypothesis.action"}

        # control: the first run locked a protocol and searched; the revision goes on to the
        # hypotheses and does neither again
        assert "hypothesis.accept_protocol" in actions(await h.events(first))
        assert not {"hypothesis.review_round", "hypothesis.accept_protocol"} & actions(events)
        assert "hypothesis.propose" in actions(events)


@pytest.mark.parametrize("revision", [False, True])
async def test_a_stopped_run_reuses_its_literature_workspace(tmp_path, revision):
    h, _ = await start(tmp_path)
    async with h:
        inputs = {**create_inputs(h), "revision": revision}
        first = await h.create("light", inputs=inputs, permission_policy=POLICY)
        gate = await selection_gate(h, first)
        assert gate["action"] == SELECT_SET
        first_events = await h.events(first)
        literature = {
            "hypothesis.search_progress",
            "hypothesis.screen_progress",
            "hypothesis.cards_progress",
        }
        assert literature <= {e["type"] for e in first_events}
        assert (await h.cancel(first)).status_code == 200
        second = await h.create(
            "light",
            stage_run_id="sr-2",
            permission_policy=POLICY,
            inputs={**inputs, "prior_engine_run_id": first},
        )
        await h.wait_phase(second, "awaiting_researcher", timeout=60)
        assert (await h.state(second))["open_gate"]["action"] == SELECT_SET
        assert literature.isdisjoint(e["type"] for e in await h.events(second))
        assert (await h.pause(second)).status_code == 200
        await h.wait_phase(second, "paused")
        assert (await h.resume(second)).status_code == 200
        resumed = await h.wait_phase(second, "awaiting_researcher")
        resumed_gate = resumed["open_gate"]
        assert resumed_gate["action"] == SELECT_SET
        approved = await h.answer(
            second, resumed_gate["gate_id"], action="answer", option_id="approve"
        )
        assert approved.status_code == 200, approved.text
        await h.wait_phase(second, "published", timeout=20)
        await h.wait_delivered(second)
        assert literature.isdisjoint(e["type"] for e in await h.events(second))
        assert LiteratureBase.model_validate(uploaded(h)["literature_base.json"][1]).evidence_cards

        fresh = await h.create(
            "light", stage_run_id="sr-3", inputs=inputs, permission_policy=POLICY
        )
        await h.wait_phase(fresh, "awaiting_researcher", timeout=60)
        assert (await h.state(fresh))["open_gate"]["action"] != SELECT_SET


@pytest.mark.parametrize("failure", ["timeout", "length"])
async def test_an_unfinished_skeptic_is_reported_without_a_pause(tmp_path, monkeypatch, failure):
    class FailingReview(ScriptedReview):
        def complete(self, messages, tools, **kwargs):
            if "an independent reviewer" in messages[0]["content"]:
                if failure == "timeout":
                    raise ProviderUnavailable("model call outlasted its deadline: timed out")
                return Reply(content='{"findings": [', usage=Usage(10, 5), finish_reason="length")
            return super().complete(messages, tools, **kwargs)

    build_harness = engine.build_harness
    # The pre-selection path already treats outages as gaps. Exercise the final reviewer here.
    monkeypatch.setattr(
        engine,
        "build_harness",
        lambda kit: dataclasses.replace(build_harness(kit), reviewed_actions={}),
    )
    monkeypatch.setitem(
        SCRIPT, "hypotheses", [[("propose_hypothesis", H1)], [("propose_hypothesis", H3)]]
    )
    h, _ = await start(tmp_path, model=FailingReview())
    async with h:
        run = await h.create("auto", inputs=create_inputs(h))
        await h.wait_phase(run, "published", timeout=20)
        await h.wait_delivered(run)
        events = await h.events(run)
        events += await h.events(run, after=events[-1]["source_seq"])
        assert not any(e["type"] == "hypothesis.provider_unavailable" for e in events)
        reviews = [e["payload"] for e in events if e["type"] == "hypothesis.review"]
        assert reviews and all(r["review_complete"] is False for r in reviews)
