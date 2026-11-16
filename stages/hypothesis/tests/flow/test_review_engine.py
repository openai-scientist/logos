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
from logos_engine.harness import Budgets, CheckResult
from logos_engine.harness.clock import StageClock
from logos_engine.harness.loop import TIME_LIMIT
from logos_engine.quotes import normalise_quote
from logos_engine.testing import EngineHarness, RepairScript
from logos_engine.testing.backoff import Backoff

from logos_hypothesis import engine, exploration, hypotheses
from logos_hypothesis.engine import build_spec
from logos_hypothesis.evidence.models import EvidenceMap, Prisma
from logos_hypothesis.evidence.protocol import ACCEPT_PROTOCOL, DRAFT_PROTOCOL, FROZEN
from logos_hypothesis.evidence.search import check_prisma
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
POLICY = {"presets": {"hypothesis": "autopilot"}, "presence": "present"}
# The search strings code composes from the concepts of PROTOCOL; the third round comes from a
# term added to the exposure.
ROUND_1 = "Remote work Job satisfaction"
ROUND_2 = "Remote work Pay"
ROUND_3 = "telework Pay"
TELEWORK = [
    {"key": "remote", "label": "Remote work", "columns": ["RemoteWork"], "terms": ["telework"]}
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
    return Paper(paper_id="", title=title, year=2021, abstract=STUDIES[title][0], doi=doi)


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
    "exposures": [{"key": "remote", "label": "Remote work", "columns": ["RemoteWork"]}],
    "outcomes": [
        {"key": "satisfaction", "label": "Job satisfaction", "columns": ["JobSat"]},
        {"key": "pay", "label": "Pay", "columns": ["ConvertedCompYearly"]},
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

REASON = "the stopping rule asks for another round"

# contract item -> the tool calls of each turn of its repair task
SCRIPT: dict[str, list[list[tuple[str, dict[str, Any]]]]] = {
    "protocol": [[("write_protocol", PROTOCOL)], [("lock_protocol", {})]],
    "search_log": [[("run_search", {"queries": [ROUND_1]})]],
    "stopping": [
        [("screen", {})],
        [
            (
                "write_protocol",
                {
                    **PROTOCOL,
                    "exposures": TELEWORK,
                    "amendment_reason": REASON,
                },
            )
        ],
        [("lock_protocol", {})],
        [("run_search", {"queries": [ROUND_3]})],
        [("screen", {})],
    ],
    "cards": [[("extract_cards", {})]],
    "appraisal": [[("appraise", {})]],
    "evidence_map": [[("build_map", {})]],
    "hypotheses": [
        [("propose_hypothesis", H1)],
        [("propose_hypothesis", H2)],
        [("check_prior_art", {"hypothesis_id": "H1"})],
    ],
    "selected_set": [[("select_set", {"ids": ["H1", "H2"], "primary": "H1"})]],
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
            self.repair = RepairScript({item: [turns] for item, turns in SCRIPT.items()})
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


def agent_selects(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the selection with the agent, for a test about what the agent writes or what happens
    before a question exists: with a pool at the floor, code would make the call first."""
    items = [
        dataclasses.replace(i, by_code=None) if i.key == "selected_set" else i
        for i in engine.CONTRACT
    ]
    monkeypatch.setattr(engine, "CONTRACT", items)


def snapshot_bytes() -> bytes:
    return json.dumps(assessed_snapshot()).encode()


async def start(
    tmp_path: Path, settings: dict[str, Any] | None = None, model: ScriptedReview | None = None
) -> tuple[EngineHarness, ScriptedReview]:
    """The harness of a run; ``settings`` are added to the fixture's and ``model`` stands in for
    the scripted one."""
    model = model or ScriptedReview()
    kit = Kit(literature=lambda _ctx, _settings: FixtureLiterature())
    h = EngineHarness(
        build_spec(kit),
        tmp_path / "runs",
        client_factory=lambda role, _config, _usage, _settings: model,
        # The fixture search finds a handful of papers, fewer than the deployed floor.
        settings={"literature_inter_query_delay_sec": 0, "min_screened": 1, **(settings or {})},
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
    assert GAP_QUESTION in gate["prompt"]
    assert [o["option_id"] for o in gate["options"]][:2] == ["choose", "top"]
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


async def test_light_run_publishes_four_artifacts_with_every_contract_item_green(tmp_path):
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
        assert set(states.values()) == {"green"} and len(states) == 10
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
        # the question for the student's claim, the gaps, then the selection
        assert h.platform.types().count("run.gate_opened") == 3
        assert [x.origin for x in artifact.hypotheses] == ["literature", "literature"]  # no claim


async def test_the_skeptic_reviews_the_candidates_once_and_a_quoted_finding_is_confirmed(
    tmp_path,
):
    h, model = await start(tmp_path)
    model.review = {
        "findings": [
            {
                "category": "overclaim",
                "severity": "major",
                "anchor": "[candidates.0.statement]",
                "evidence": "Remote developers are more satisfied.",
                "failure_scenario": "the cards report an association, not a cause",
                "fix": "say 'report higher satisfaction'",
            },
            {
                "category": "testability",
                "severity": "minor",
                "anchor": "candidates.1.falsify.text",
                "evidence": "a quote the text does not hold",
                "failure_scenario": "the zone cannot fail",
                "fix": "narrow the zone",
            },
        ]
    }
    async with h:
        await run_light(h)
    [path] = list(h.runs_root.rglob("review.json"))
    review = json.loads(path.read_text(encoding="utf-8"))
    assert [(f["anchor"], f["verification"]) for f in review["findings"]] == [
        ("hypotheses.candidates.0.statement", "confirmed"),
        ("hypotheses.candidates.1.falsify.text", "plausible"),
    ]
    [shown] = model.reviewed
    assert "[evidence_cards.0.card_id] " in shown and "[candidates.0.statement] " in shown


async def test_auto_run_ends_with_the_selection_waiting_for_the_researcher(tmp_path, monkeypatch):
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
        # no selection was made, so the stage hands over every hypothesis and records why
        handed = HypothesisSet.model_validate(files["hypothesis_set.json"][1])
        assert [x.id for x in handed.hypotheses] == ["H1", "H2"]
        gaps = files["hypotheses.json"][0].metadata["gaps"]
        assert "ready_to_select_set" in gaps
        assert any(g.startswith("selected_set:") for g in gaps)
        assert any("handed over without a valid selection" in g for g in gaps)
        # it waits for the away researcher: one repair task, then no more
        assert last_states(h)["selected_set"] == "red"
        assert {k: v for k, v in last_states(h).items() if k != "selected_set"} == {
            k: "green" for k in last_states(h) if k != "selected_set"
        }
        assert_review(files)
        artifact = HypothesesArtifact.model_validate(files["hypotheses.json"][1])
        assert [x.id for x in artifact.hypotheses] == ["H1", "H2"]  # all proposed ones
        assert h.platform.types().count("run.gate_opened") == 0
        # the away researcher states no claim, and the run records that it assumed so
        claim, gap_choice = h.platform.of_type("hypothesis.assumption")
        assert claim.payload["question"].startswith("Does the student state a claim")
        assert gap_choice.payload["question"].startswith("Which gaps")
        assert [x.origin for x in artifact.hypotheses] == ["literature", "literature"]


async def test_candidates_are_reviewed_before_the_question_and_a_blocking_finding_reaches_it(
    tmp_path,
):
    h, model = await start(tmp_path)
    model.review = {
        "findings": [
            {
                "category": "overclaim",
                "severity": "blocking",
                "anchor": "candidates.0.statement",
                "evidence": "Remote developers are more satisfied.",
                "failure_scenario": "THE-CARDS-REPORT-AN-ASSOCIATION-ONLY",
                "fix": "say 'report higher satisfaction'",
            }
        ]
    }
    async with h:
        run = await h.create("light", inputs=create_inputs(h), permission_policy=POLICY)
        gate = await selection_gate(h, run)
        assert "THE-CARDS-REPORT-AN-ASSOCIATION-ONLY" in gate["prompt"]
        types = h.platform.types()
        selection = len(types) - 1 - types[::-1].index("run.gate_opened")
        assert types.index("hypothesis.review") < selection
        [event] = h.platform.of_type("hypothesis.review")
        assert event.payload["object"] == "hypotheses" and event.payload["blocking"] == 1
        await h.answer(run, gate["gate_id"], action="answer", option_id="approve")
        await h.wait_phase(run, "published", timeout=60)
        await h.wait_delivered(run)
        gaps = uploaded(h)["hypotheses.json"][0].metadata["gaps"]
        assert gaps == [
            "known risk at hypotheses.candidates.0.statement: THE-CARDS-REPORT-AN-ASSOCIATION-ONLY"
        ]
        assert (
            len(model.reviewed) == 1
        )  # the final review step does not read the same version again


def _two_proposals(monkeypatch) -> None:
    """A review with three testable cells in which the agent proposes on two of them."""
    wide = {
        **PROTOCOL,
        "outcomes": [
            *PROTOCOL["outcomes"],
            {"key": "country", "label": "Country of work", "columns": ["Country"]},
        ],
    }
    longer = {
        **wide,
        "exposures": TELEWORK,
        "amendment_reason": REASON,
    }
    monkeypatch.setitem(SCRIPT, "protocol", [[("write_protocol", wide)], [("lock_protocol", {})]])
    monkeypatch.setitem(
        SCRIPT,
        "stopping",
        [
            [("screen", {})],
            [("write_protocol", longer)],
            [("lock_protocol", {})],
            [("run_search", {"queries": [ROUND_3]})],
            [("screen", {})],
        ],
    )
    monkeypatch.setitem(
        SCRIPT,
        "hypotheses",
        [
            [("propose_hypothesis", H1)],
            [("propose_hypothesis", H2)],
        ],
    )
    left = [{"target": "Remote work x Country of work", "reason": "the question does not ask"}]
    monkeypatch.setitem(
        SCRIPT,
        "selected_set",
        [[("select_set", {"ids": ["H1", "H2"], "primary": "H1", "not_studied": left})]],
    )


async def test_a_pool_on_every_chosen_gap_is_green_and_the_agent_is_asked_for_no_more(
    tmp_path, monkeypatch
):
    # hypotheses_min suggests four pairs; the two chosen gaps hold one each, and nothing asks the
    # agent to invent a pair to reach the suggestion
    _two_proposals(monkeypatch)
    h, _ = await start(tmp_path)
    async with h:
        await run_light(h, ["G1", "G2"])
        files = uploaded(h)
        assert files["hypotheses.json"][0].metadata["gaps"] == []
        assert last_states(h)["hypotheses"] == "green"
        selected = HypothesisSet.model_validate(files["hypothesis_set.json"][1])
        assert len(selected.hypotheses) == 2


async def test_a_gap_the_researcher_chose_and_no_hypothesis_holds_is_a_named_gap_of_the_stage(
    tmp_path, monkeypatch
):
    # the same review with a third gap chosen: the agent proposes on two and leaves the third
    # with a reason of its own, which used to keep the item green
    _two_proposals(monkeypatch)
    h, _ = await start(tmp_path)
    async with h:
        await run_light(h, ["G1", "G2", "G3"])
        files = uploaded(h)
        gaps = files["hypotheses.json"][0].metadata["gaps"]
        assert any(
            g.startswith("hypotheses: no hypothesis sits on the chosen gaps RemoteWork x Country")
            for g in gaps
        ), gaps
        assert last_states(h)["hypotheses"] == "needs_you"
        # the run ends on its best output: the set is still published, with what it leaves out
        selected = HypothesisSet.model_validate(files["hypothesis_set.json"][1])
        assert len(selected.hypotheses) == 2
        assert any(n["target"] == "Remote work x Country of work" for n in selected.not_studied)


async def test_a_selection_must_account_for_every_testable_column_before_it_is_published(
    tmp_path, monkeypatch
):
    """Age is a dictionary column that could be an exposure and is in no concept: the selection
    names it in not_studied with a reason, and the published set carries both."""
    snapshot = assessed_snapshot()
    for row in snapshot["dictionary"]:
        if row["column"] == "Age":
            row["role"] = "covariate"
    monkeypatch.setitem(globals(), "snapshot_bytes", lambda: json.dumps(snapshot).encode())
    agent_selects(monkeypatch)
    reason = "no card links age to satisfaction or pay"
    selection = {
        "ids": ["H1", "H2"],
        "primary": "H1",
        "not_studied": [{"target": "Age", "reason": reason}],
    }
    monkeypatch.setitem(SCRIPT, "selected_set", [[("select_set", selection)]])
    h, _ = await start(tmp_path)
    async with h:
        await run_light(h)
        files = uploaded(h)
        selected = HypothesisSet.model_validate(files["hypothesis_set.json"][1])
        assert selected.not_studied == [{"target": "Age", "reason": reason}]
        assert last_states(h)["selected_set"] == "green"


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


async def test_a_candidate_the_agent_leaves_out_is_no_hypothesis_but_the_question_lists_it(
    tmp_path, monkeypatch
):
    """The control of the test above: the agent proposes H1 and H2 only, so no hypothesis has
    origin data, and the question that asks for the set names the pair the scan found."""
    scanned_snapshot(monkeypatch)
    h, _ = await start(tmp_path)
    async with h:
        run = await h.create("light", inputs=create_inputs(h), permission_policy=POLICY)
        gate = await selection_gate(h, run)
        assert "data candidate, rank 1: ConvertedCompYearly -> JobSat" in gate["prompt"]
        answered = await h.answer(run, gate["gate_id"], action="answer", option_id="approve")
        assert answered.status_code == 200, answered.text
        await h.wait_phase(run, "published", timeout=60)
        await h.wait_delivered(run)
        stored = HypothesisSet.model_validate(uploaded(h)["hypothesis_set.json"][1]).hypotheses
    assert [x.origin.value for x in stored] == ["literature", "literature"]


async def test_a_hypothesis_keeps_the_range_of_the_quote_that_supports_it(tmp_path, monkeypatch):
    """H1 keeps the range of the quote that supports it and drops the one that contradicts it."""
    first = await _first_of_a_set(tmp_path, monkeypatch, H1)
    assert first.contribution_type.value != "search_limited"
    assert first.prior_effect_range["low"] == first.prior_effect_range["high"] == 0.21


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


def wide_protocol(monkeypatch) -> list[dict[str, str]]:
    """A third outcome with no study: three gaps. Returns the not_studied entry that accounts for
    it."""
    wide = {
        **PROTOCOL,
        "outcomes": [
            *PROTOCOL["outcomes"],
            {"key": "country", "label": "Country of work", "columns": ["Country"]},
        ],
    }
    longer = {**wide, "exposures": TELEWORK}
    longer["amendment_reason"] = REASON
    monkeypatch.setitem(SCRIPT, "protocol", [[("write_protocol", wide)], [("lock_protocol", {})]])
    monkeypatch.setitem(
        SCRIPT,
        "stopping",
        [
            [("screen", {})],
            [("write_protocol", longer)],
            [("lock_protocol", {})],
            [("run_search", {"queries": [ROUND_3]})],
            [("screen", {})],
        ],
    )
    return [{"target": "Remote work x Country of work", "reason": "the researcher chose others"}]


async def test_a_researcher_picks_two_of_three_gaps_and_only_they_get_hypotheses_and_anatomy(
    tmp_path, monkeypatch
):
    left = wide_protocol(monkeypatch)
    selection = {"ids": ["H1", "H2"], "primary": "H1", "not_studied": left}
    monkeypatch.setitem(SCRIPT, "selected_set", [[("select_set", selection)]])
    h, model = await start(tmp_path)
    async with h:
        await run_light(h, ["G1", "G2"])
        candidates = workspace_object(h, "gap_candidates")
        # a conflict first, and a search too narrow to tell last
        assert [(g["label"], g["kind"]) for g in candidates["ranked"]] == [
            ("Remote work x Job satisfaction", "conflict_resolution"),
            ("Remote work x Pay", "extension"),
            ("Remote work x Country of work", "search_limited"),
        ]
        chosen = workspace_object(h, "selected_gaps")
        assert (chosen["ids"], chosen["confirmed"], chosen["by"]) == (
            ["G1", "G2"],
            True,
            "researcher",
        )
        anatomy = workspace_object(h, "gap_anatomy")
        assert [a["gap_id"] for a in anatomy] == ["G1", "G2"]
        assert all(len(a["sentences"]) == 6 and a["findings"] == [] for a in anatomy)
        assert model.anatomy_calls == 2
        assert {x["outcome"] for x in workspace_object(h, "hypotheses")} == {"satisfaction", "pay"}
        assert last_states(h)["selected_gaps"] == "green"
        assert uploaded(h)["hypotheses.json"][0].metadata["gaps"] == []


async def test_one_call_writes_and_locks_the_protocol_with_no_agent_task(tmp_path, monkeypatch):
    # an agent task for the protocol would find no script, and the item would stay red
    monkeypatch.setitem(SCRIPT, "protocol", [])
    h, model = await start(tmp_path)
    model.protocol_answer = PROTOCOL
    async with h:
        await run_light(h)
        assert workspace_object(h, "protocol")["locked"] is True
        assert workspace_object(h, "protocol_draft")["question"] == PROTOCOL["question"]
        assert last_states(h)["protocol"] == "green"


async def test_a_failed_anatomy_check_is_retried_once_then_kept_as_a_finding(tmp_path):
    h, model = await start(tmp_path)
    model.bad_anatomy = 2  # both tries for the first gap write a number
    async with h:
        await run_light(h)
        first, second = workspace_object(h, "gap_anatomy")
        assert first["findings"] == ["evidence_needed holds a number; write it without one"]
        assert second["findings"] == []
        assert model.anatomy_calls == 3
        gaps = uploaded(h)["hypotheses.json"][0].metadata["gaps"]
        assert gaps == [
            "gap Remote work x Job satisfaction: evidence_needed holds a number; write it "
            "without one"
        ]
        assert last_states(h)["selected_gaps"] == "green"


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


async def test_the_revise_agent_gets_the_stage_tools_and_the_two_read_only_looks(
    tmp_path, monkeypatch
):
    """A blocking finding on the candidates goes to the revise agent of an auto run. It holds the
    tools of the repair tasks that can change the review and the looks that read its objects, and
    not cannot_repair."""
    agent_selects(monkeypatch)
    h, model = await start(tmp_path)
    model.review = {
        "findings": [
            {
                "category": "overclaim",
                "severity": "blocking",
                "anchor": "candidates.0.statement",
                "evidence": "Remote developers are more satisfied.",
                "failure_scenario": "the cards report an association, not a cause",
                "fix": "say 'report higher satisfaction'",
            }
        ]
    }
    async with h:
        run = await h.create("auto", inputs=create_inputs(h))
        await h.wait_phase(run, "published", timeout=60)
    [offered] = model.revise_tools
    assert {"read_object", "contract_status", "propose_hypothesis", "select_set"} <= offered
    assert "cannot_repair" not in offered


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


async def test_a_budget_stop_in_the_middle_of_screening_still_reaches_cards_and_publishes(
    tmp_path, monkeypatch
):
    monkeypatch.setitem(
        SCRIPT, "hypotheses", [[("propose_hypothesis", H1)], [("propose_hypothesis", H3)]]
    )
    model = CostlyFirstScreen(60_000)
    kit = Kit(literature=lambda _ctx, _settings: FixtureLiterature())
    h = EngineHarness(
        build_spec(kit),
        tmp_path / "runs",
        client_factory=lambda role, _config, _usage, _settings: model,
        token_cap=100_000,
        settings={
            "literature_inter_query_delay_sec": 0,
            "min_screened": 1,
            "screening_batch": 2,
            "screening_concurrency": 1,
            "search_budget_share": 0.5,
        },
    )
    async with h:
        run = await h.create("auto", inputs=create_inputs(h))
        await h.wait_phase(run, "published", timeout=60)
        await h.wait_delivered(run)
        files = uploaded(h)
        # the first batch (the first two studies) is screened and kept; the other six records
        # of the round are counted as not screened, and the stage goes on with what it has
        cards = workspace_object(h, "cards")
        assert sorted(c["card_id"] for c in cards) == sorted(card_id(t) for t in TITLES[:2])
        assert [n["reason"] for n in workspace_object(h, "not_screened")] == ["budget"] * 6
        base = LiteratureBase.model_validate(files["literature_base.json"][1])
        prisma = Prisma.model_validate(base.prisma_flow)
        assert (prisma.screened, prisma.not_screened, prisma.included) == (2, 6, 2)
        assert prisma.identified - prisma.duplicates_removed == 8
        assert check_prisma(prisma, 8) == []
        gaps = files["hypotheses.json"][0].metadata["gaps"]
        assert any(g.startswith("Not screened: 6 of the 8") for g in gaps)
        assert "hypothesis_set.json" in files


async def test_a_spent_search_budget_leaves_the_stopping_rule_a_gap_and_the_set_asked_once(
    tmp_path, monkeypatch
):
    """The search budget is spent after the first round, so the stopping rule cannot be met: it
    opens no repair task, the protocol keeps its first version, and the researcher approves the
    selection once."""
    monkeypatch.setitem(
        SCRIPT, "hypotheses", [[("propose_hypothesis", H1)], [("propose_hypothesis", H3)]]
    )
    model = CostlyFirstScreen(60_000)
    kit = Kit(literature=lambda _ctx, _settings: FixtureLiterature())
    h = EngineHarness(
        build_spec(kit),
        tmp_path / "runs",
        client_factory=lambda role, _config, _usage, _settings: model,
        token_cap=100_000,
        settings={
            "literature_inter_query_delay_sec": 0,
            "min_screened": 1,
            "screening_batch": 2,
            "screening_concurrency": 1,
            "search_budget_share": 0.5,
        },
    )
    async with h:
        await run_light(h, ["G1"])
        assert last_states(h)["stopping"] == "not_applicable"
        protocol = workspace_object(h, "protocol")
        assert (protocol["version"], protocol["locked"]) == (1, True)
        asked = [
            e
            for e in h.platform.of_type("hypothesis.ask_user")
            if "Choose which hypotheses" in json.dumps(e.payload)
        ]
        assert len(asked) == 1
        cards = workspace_object(h, "cards")
        assert sorted(c["card_id"] for c in cards) == sorted(card_id(t) for t in TITLES[:2])
        gaps = uploaded(h)["hypotheses.json"][0].metadata["gaps"]
        assert any(g.startswith("stopping: ") and engine.STOPPING_GAP in g for g in gaps)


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
            "screening_batch": 2,
            "screening_concurrency": 1,
            "search_budget_share": 0.5,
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
    h = budget_harness(tmp_path, CostlyFirstScreen(60_000))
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
        assert last_states(h)["stopping"] == "not_applicable"
        asked = [
            e
            for e in h.platform.of_type("hypothesis.ask_user")
            if "Choose which hypotheses" in json.dumps(e.payload)
        ]
        assert len(asked) == 1
        assert last_states(h)["selected_set"] == "green"


async def test_positive_control_before_the_approval_with_budget_left_the_protocol_is_amended(
    tmp_path,
):
    """The same review with tokens left and no selection yet: the stopping rule asks for a
    second round, and its repair task amends, locks and searches again."""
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


# -- the switches of the model roles --------------------------------------------------------------

#: Each setting that turns off a model role, with the name its calls are counted under: the
#: independent review, the quote-support judge (a card's effects and a hypothesis's claim), the
#: concept judge and the repair agent.
ROLE_SWITCHES = [
    ("review_enabled", "skeptic"),
    ("check_quote_support", "quote_support"),
    ("check_concept_match", "concept_judge"),
    ("repair_enabled", "agent"),
]
ROLES = {role for _, role in ROLE_SWITCHES}


class RoleCountingReview(ScriptedReview):
    """The scripted model, counting the calls of each role of ``ROLES``. A judge or the reviewer
    is known by the opening words of its prompt; a call that offers a tool of the stage beside
    finish is the agent's."""

    PROMPTS = {
        "skeptic": "an independent reviewer",
        "quote_support": "You check whether quotes support claims",
        "concept_judge": "You check whether a study measured the concepts",
    }

    def __init__(self) -> None:
        super().__init__()
        self.roles: Counter[str] = Counter()

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], **kw: Any):
        system = messages[0]["content"]
        named = [role for role, words in self.PROMPTS.items() if words in system]
        if not named and {t.get("function", t)["name"] for t in tools} - {"finish"}:
            named = ["agent"]
        self.roles.update(named)
        return super().complete(messages, tools, **kw)


@pytest.mark.parametrize(("setting", "role"), ROLE_SWITCHES, ids=[s for s, _ in ROLE_SWITCHES])
async def test_a_run_with_one_model_role_switched_off_still_ends_with_artifacts_that_validate(
    tmp_path, setting, role
):
    """A setting that turns off a model role leaves a run that ends and publishes the artifacts
    the contract models accept. The role makes no call and no other role is lost with it; a review
    that did not run says so in the gaps."""
    model = RoleCountingReview()
    h, _ = await start(tmp_path, {setting: False}, model)
    async with h:
        run = await h.create("auto", inputs=create_inputs(h))
        await h.wait_phase(run, "published", timeout=60)
        await h.wait_delivered(run)
        files = uploaded(h)
    ran = {r for r in ROLES if model.roles[r]}
    # Without the agent nothing stores a card or a hypothesis, so no judge or reviewer has work.
    assert ran == (set() if role == "agent" else ROLES - {role})
    meta, hypotheses = files["hypotheses.json"]
    published = HypothesesArtifact.model_validate(hypotheses)
    EvidenceArtifact.model_validate(files["evidence.json"][1])
    LiteratureBase.model_validate(files["literature_base.json"][1])
    StageStory.model_validate(files["story.json"][1])
    gaps = meta.metadata["gaps"]
    assert any("switched off" in g for g in gaps) == (role == "skeptic")
    if role == "agent":
        assert published.hypotheses == [] and gaps
        assert "hypothesis_set.json" not in files
    else:
        assert HypothesisSet.model_validate(files["hypothesis_set.json"][1]).hypotheses


async def test_a_snapshot_with_no_split_reaches_the_handoff_with_one_no_exploration_rows_gap(
    tmp_path, monkeypatch
):
    """The dataset stage stated no split, as it does for a small table: the run goes on as a table
    with no exploration part, reads no row, and says so once."""
    unsplit = assessed_snapshot()
    unsplit["split"] = {}
    monkeypatch.setitem(globals(), "assessed_snapshot", lambda: unsplit)
    h, _ = await start(tmp_path)
    async with h:
        await run_light(h)
        files = uploaded(h)
        gaps = files["hypotheses.json"][0].metadata["gaps"]
        assert [g for g in gaps if "no_exploration_rows" in g] == [exploration.NO_EXPLORATION_GAP]
        assert "hypothesis_set.json" in files
        assert not [g for g in gaps if "SNAPSHOT_WITHOUT_SPLIT" in g]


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


def time_runs_out_after_two_hypotheses(monkeypatch: pytest.MonkeyPatch) -> None:
    """The stage limit is reached once the agent has stored its second hypothesis, with the
    literature review red again: the stage ends on time with a pool, a review that is not
    settled, and so no call of code that would ask for the set."""
    spent = {"time": False}
    stored = hypotheses.record_hypothesis

    def record(ws: Any, *args: Any, **kwargs: Any) -> dict[str, Any]:
        made = stored(ws, *args, **kwargs)
        spent["time"] = len(ws.get("hypotheses") or []) >= 2
        return made

    def red_after(item: Any) -> Any:
        if item.key != "appraisal":
            return item
        return dataclasses.replace(
            item,
            check=lambda ws: (
                CheckResult(False, "the quality rating is not finished")
                if spent["time"]
                else item.check(ws)
            ),
        )

    monkeypatch.setattr(hypotheses, "record_hypothesis", record)
    monkeypatch.setattr(
        StageClock, "over", lambda _self, limit: limit is not None and spent["time"]
    )
    monkeypatch.setattr(engine, "CONTRACT", [red_after(i) for i in engine.CONTRACT])


async def test_a_stage_that_ends_on_time_with_two_hypotheses_still_asks_for_the_set(
    tmp_path, monkeypatch
):
    """The time limit ends the repairs, not the researcher's choice: the question that asks for the
    set is put once, on the evidence held, with the pair the exploration scan found listed."""
    scanned_snapshot(monkeypatch)
    time_runs_out_after_two_hypotheses(monkeypatch)
    h, _ = await start(tmp_path)
    async with h:
        run = await h.create("light", inputs=create_inputs(h), permission_policy=POLICY)
        gate = await selection_gate(h, run)
        assert "Selected (2)" in gate["prompt"]
        assert "data candidate, rank 1: ConvertedCompYearly -> JobSat" in gate["prompt"]
        answered = await h.answer(run, gate["gate_id"], action="answer", option_id="approve")
        assert answered.status_code == 200, answered.text
        await h.wait_phase(run, "published", timeout=60)
        await h.wait_delivered(run)
        files = uploaded(h)
        chosen = HypothesisSet.model_validate(files["hypothesis_set.json"][1])
        gaps = files["hypotheses.json"][0].metadata["gaps"]
        asked = h.platform.types().count("run.gate_opened")
    assert [x.id for x in chosen.hypotheses] == ["H1", "H2"]
    assert any(TIME_LIMIT.format(seconds=1500) in g for g in gaps), gaps
    assert not any("handed over without a valid selection" in g for g in gaps), gaps
    assert asked == 3  # the claim, the gaps, the set: the set was asked once


async def test_a_stage_that_ends_on_time_for_an_away_researcher_hands_over_the_set_as_code_s(
    tmp_path, monkeypatch
):
    """The control: nobody is there to choose, so the stage hands over every hypothesis and says
    the set was handed over without a valid selection; no question opens."""
    time_runs_out_after_two_hypotheses(monkeypatch)
    # an away run takes only the top gap, so the second claim rests on a theory
    theory = {**H2, "basis": "theory", "mechanism": "Remote work lets developers bargain for pay."}
    monkeypatch.setitem(SCRIPT, "hypotheses", [[("propose_hypothesis", x)] for x in (H1, theory)])
    h, _ = await start(tmp_path)
    async with h:
        run = await h.create("auto", inputs=create_inputs(h))
        await h.wait_phase(run, "published", timeout=60)
        await h.wait_delivered(run)
        files = uploaded(h)
        gaps = files["hypotheses.json"][0].metadata["gaps"]
        chosen = HypothesisSet.model_validate(files["hypothesis_set.json"][1])
        assert h.platform.types().count("run.gate_opened") == 0
    assert [x.id for x in chosen.hypotheses] == ["H1", "H2"]
    assert any("handed over without a valid selection" in g for g in gaps), gaps
    assert any(TIME_LIMIT.format(seconds=1500) in g for g in gaps), gaps


async def test_a_stage_within_its_time_limit_has_no_time_limit_gap(tmp_path):
    """The control of the test above: the deployed limit does not end the same run."""
    h, _ = await start(tmp_path)
    async with h:
        await run_light(h)
        gaps = uploaded(h)["hypotheses.json"][0].metadata["gaps"]
    assert not [g for g in gaps if "time limit" in g], gaps
