"""The rapid review with real models and real literature sources, on the Stack Overflow 2025
snapshot. Opt in with ``LOGOS_STAGE_*`` and ``LOGOS_REVIEW_*`` (suffixes BASE_URL, MODEL and
API_KEY; PROVIDER is optional), the names ``deploy/.env`` uses. The run request refuses a review
model equal to the stage model. ``OPENALEX_API_KEY`` and ``SEMANTIC_SCHOLAR_API_KEY``, when set,
travel as the run's literature integrations. Keys go into the run request only."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any

import pytest
from logos_contract import ModelRole
from logos_contract.artifacts.hypothesis import EvidenceArtifact
from logos_contract.events import LIFECYCLE_TYPES
from logos_contract.handoff import HypothesisSet, LiteratureBase
from logos_engine import UsageMeter, model_client
from logos_engine.testing import EngineHarness

from logos_hypothesis.engine import build_spec
from logos_hypothesis.evidence.cards import card_problems
from logos_hypothesis.evidence.models import Card, EvidenceMap, ExclusionReason, Prisma
from logos_hypothesis.evidence.screening import cohen_kappa
from logos_hypothesis.evidence.search import check_prisma
from logos_hypothesis.kit import Kit

_ROLES = ("STAGE", "REVIEW")
_VARIABLES = [f"LOGOS_{r}_{s}" for r in _ROLES for s in ("BASE_URL", "MODEL", "API_KEY")]

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(
        any(name not in os.environ for name in _VARIABLES),
        reason="the LOGOS_STAGE_* and LOGOS_REVIEW_* model variables are not set",
    ),
]

SNAPSHOT_FILE = Path(__file__).parents[4] / "eval" / "fixtures" / "so2025" / "dataset_snapshot.json"
CASE = {
    "status": "settled",
    "intent": {"kind": "explain", "text": "Understand how work setting relates to satisfaction"},
    "problem": {
        "text": "How do work setting and yearly pay relate to job satisfaction among employed "
        "professional developers?"
    },
    "domains": ["software engineering", "organisational psychology"],
}
# Asks only for the pinned selection; every other action runs.
POLICY = {"presets": {"hypothesis": "autopilot"}, "presence": "present"}
TIMEOUT = 3600
MIN_SCREENED = 20


def _model(role: str) -> dict:
    return {
        "provider": os.environ.get(f"LOGOS_{role}_PROVIDER", "openai_compatible"),
        "base_url": os.environ[f"LOGOS_{role}_BASE_URL"],
        "model": os.environ[f"LOGOS_{role}_MODEL"],
        "api_key": os.environ[f"LOGOS_{role}_API_KEY"],
    }


def _integrations() -> dict[str, str]:
    names = {"openalex": "OPENALEX_API_KEY", "semantic_scholar": "SEMANTIC_SCHOLAR_API_KEY"}
    return {name: os.environ[var] for name, var in names.items() if os.environ.get(var)}


def _real_client(role: ModelRole, config, usage: UsageMeter, settings=None):
    return model_client(role, config, usage)


async def _run_to_the_end(h: EngineHarness, run_id: str) -> None:
    """Approve the selection when the engine asks, until the run is published. The question for
    the student's claim has no approve option: it takes its default, which is to skip."""
    async with asyncio.timeout(TIMEOUT):
        while True:
            state = await h.state(run_id)
            if state["phase"] == "published":
                break
            if state["phase"] in ("failed", "cancelled"):
                pytest.fail(f"the run ended {state['phase']}: {state.get('failure')}")
            gate = state.get("open_gate")
            if gate:
                offered = {o["option_id"] for o in gate["options"]}
                option = "approve" if "approve" in offered else gate["default_option_id"]
                answered = await h.answer(
                    run_id, gate["gate_id"], action="answer", option_id=option
                )
                assert answered.status_code == 200, answered.text
            await asyncio.sleep(2)
    await h.wait_delivered(run_id)


def _versions(h: EngineHarness, run_id: str, name: str) -> list[Any]:
    """Every saved version of a workspace object, oldest first."""
    found = list((h.runs_root / run_id / "steps").glob(f"*/{name}.v*.json"))
    found.sort(key=lambda p: int(p.stem.rsplit(".v", 1)[1]))
    return [json.loads(p.read_text(encoding="utf-8")) for p in found]


async def test_rapid_review_meets_the_hard_checks_of_the_stage(tmp_path):
    spec = build_spec(Kit())
    settings = {"literature_cache_dir": str(tmp_path / "cache")}
    async with EngineHarness(
        spec, tmp_path / "runs", client_factory=_real_client, settings=settings
    ) as h:
        ref = h.platform.add_input("dataset.snapshot/v1", SNAPSHOT_FILE.read_bytes(), "in-snap")
        run_id = await h.create(
            "light",
            models={"stage": _model("STAGE"), "review": _model("REVIEW")},
            inputs={"params": {"case": CASE}, "artifacts": [ref]},
            permission_policy=POLICY,
            integrations=_integrations(),
        )
        await _run_to_the_end(h, run_id)

        files = {m.filename: json.loads(c) for m, c in h.platform.artifacts.values()}
        snapshot = json.loads(SNAPSHOT_FILE.read_text("utf-8"))
        dictionary = {row["column"] for row in snapshot["dictionary"]}
        base = LiteratureBase.model_validate(files["literature_base.json"])
        protocol = base.protocol_versions[-1]

        # PRISMA adds up at every search round and every screening, each version against the
        # records of a saved version.
        prismas, recordss = _versions(h, run_id, "prisma"), _versions(h, run_id, "records")
        counts = {len(records) for records in recordss}
        assert prismas
        for raw in prismas:
            flow = Prisma.model_validate(raw)
            unique = flow.identified - flow.duplicates_removed
            assert unique in counts and check_prisma(flow, unique) == []
        assert check_prisma(Prisma.model_validate(prismas[-1]), len(recordss[-1])) == []
        assert check_prisma(Prisma.model_validate(base.prisma_flow), len(base.screening)) == []

        # Screening: enough records, fixed reasons, kappa when two screeners ran.
        assert len(base.screening) >= MIN_SCREENED
        reasons = {s["reason"] for s in base.screening if not s["include"]}
        assert reasons <= {r.value for r in ExclusionReason} and None not in reasons
        pairs = [
            (
                next(d["include"] for d in s["decisions"] if d["screener"] == "first"),
                next(d["include"] for d in s["decisions"] if d["screener"] == "second"),
            )
            for s in base.screening
            if {"first", "second"} <= {d["screener"] for d in s["decisions"]}
        ]
        if pairs:
            assert _versions(h, run_id, "kappa")[-1] == cohen_kappa(pairs)

        # Every effect number is in its quote; the cards are backed by their abstracts.
        evidence = EvidenceArtifact.model_validate(files["evidence.json"])
        abstracts = {c.paper_id: c.abstract or "" for c in evidence.cards}
        exposures = {c["key"] for c in protocol["exposures"]}
        outcomes = {c["key"] for c in protocol["outcomes"]}
        assert base.evidence_cards
        for raw in base.evidence_cards:
            card = Card.model_validate(raw)
            assert card_problems(card, abstracts[card.record_id], exposures, outcomes) == []

        # The evidence map: counts come from the card lists; the data can test a cell.
        evidence_map = EvidenceMap.model_validate(base.evidence_map)
        assert any(cell.testable for cell in evidence_map.cells)
        assert all(cell.study_count == len(cell.card_ids) for cell in evidence_map.cells)

        # Hypotheses: complete, sourced and tied to the dictionary of the fixture.
        selected = HypothesisSet.model_validate(files["hypothesis_set.json"])
        assert len(selected.hypotheses) >= 2
        for entry in selected.hypotheses:
            assert entry.contribution_type and entry.draft_estimand and entry.falsification
            assert any(c.get("card_ids") for c in entry.confounders)
            assert entry.variables and set(entry.variables) <= dictionary

        # The stage emitted only its own activity and the lifecycle events of the contract.
        assert all(t in LIFECYCLE_TYPES or t.startswith("hypothesis.") for t in h.platform.types())
