"""The hypothesis engine: what it does, step by step. Read this file to know the whole flow.

    understand -> search -> screen -> extract -> synthesize -> explore -> hypothesize
                                                                              |
                          critique <-> critique  (revise while the review finds flaws)
                                                                              |
                                       verify -> lock                         v

``explore`` runs only in a dataset run whose card has a split: one runner job screens the
variable pairs on the exploration rows and ``hypothesize`` shows the model what it found.

Gates (opened in ``light`` mode only; ``auto`` opens none):

    shortlist    after screen       light    approve, drop papers, or search again
    hypotheses   after verify       light    approve (drop/keep) or comment (revise)

The science of each step is in ``steps/``; the files the steps share are described in
``workspace.py``. Wire names are in ``names.py``.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from logos_contract import (
    REVIEW_FINDINGS,
    REVISION_DIFF,
    REVISION_RESPONSE,
    SELECTION_HYPOTHESIS_IDS,
    GateAnswer,
    GateKind,
    GateOption,
    GateSelection,
    InteractionMode,
    Phase,
)
from logos_contract.artifacts import (
    DATASET_BRIEF,
    DATASET_DATA_CARD,
    DATASET_DATA_SUGGESTIONS,
    EVIDENCE_RECORDS,
)
from logos_engine import (
    REVIEW_FINDINGS_FILE,
    REVISION_DIFF_FILE,
    REVISION_RESPONSE_FILE,
    EngineSpec,
    GateSpec,
    RunContext,
    Step,
    StepError,
    StepResult,
)

from logos_hypothesis import __version__, names
from logos_hypothesis.kit import Kit
from logos_hypothesis.pipeline import gates
from logos_hypothesis.settings import HypothesisSettings
from logos_hypothesis.steps import (
    CRITIQUE,
    EXPLORE,
    EXTRACT,
    HYPOTHESIZE,
    LOCK,
    SCREEN,
    SEARCH,
    SYNTHESIZE,
    UNDERSTAND,
    VERIFY,
    critique,
    explore,
    extract,
    hypothesize,
    lock,
    screen,
    search,
    synthesize,
    understand,
    verify,
)
from logos_hypothesis.workspace import (
    FEEDBACK,
    SCREEN_DECISION,
    feedback_findings,
    read_doc,
    read_rows,
    replay,
)

ENGINE_KEY = names.ENGINE_KEY
GATE_SHORTLIST, GATE_HYPOTHESES = "shortlist", "hypotheses"

#: Passes through each back edge (an exhausted edge continues with the current
#: result; the run ends, incomplete).
#: The review revises at most ``review_policy.max_auto_revisions`` (default 2) times.
MAX_REVISIONS = 2
MAX_RESEARCHER_ROUNDS = 3

ANSWER = frozenset({InteractionMode.light})


# -- gates --------------------------------------------------------------------------------


def _ids(value: Any) -> list[str]:
    return [v for v in value if isinstance(v, str)] if isinstance(value, list) else []


def _send_back(ctx: RunContext, **fields: Any) -> None:
    """Tell the rerun why: ``gate_feedback`` shows it only to the pass right after this one."""
    ctx.write(FEEDBACK, {"attempt": ctx.attempt, **fields})


def _shortlist_payload(ctx: RunContext) -> tuple[str, list[GateOption]]:
    prompt = gates.screen_prompt(read_rows(ctx, SCREEN, 5, "shortlist.jsonl"))
    options = [
        GateOption(option_id=gates.APPROVE, label="Approve"),
        GateOption(option_id=gates.DROP, label="Drop selected papers"),
    ]
    if ctx.passes_left(SEARCH):  # past the last pass a reject would go forward unseen
        options.append(GateOption(option_id=gates.REJECT, label="Reject"))
    return prompt, options


def _shortlist_selection(ctx: RunContext) -> GateSelection:
    papers = read_rows(ctx, SCREEN, 5, "shortlist.jsonl")
    return GateSelection(
        key="paper_ids",
        noun_singular="paper",
        noun_plural="papers",
        valid_ids=[str(r["paper_id"]) for r in papers],
    )


def _shortlist_apply(ctx: RunContext, answer: GateAnswer) -> str | None:
    if answer.option_id == gates.REJECT:
        summary = read_doc(ctx, SCREEN, 5, "review.json")["summary"]
        queries = read_doc(ctx, SEARCH, 3, "queries.json")["queries"]
        _send_back(ctx, text=gates.screen_feedback(answer.text or "", summary, queries))
        return SEARCH
    known = {str(r["paper_id"]) for r in read_rows(ctx, SCREEN, 5, "shortlist.jsonl")}
    asked = _ids(answer.params.get("dropped"))
    dropped = [d for d in asked if d in known]
    if len(dropped) < len(asked):
        text = f"dropped papers are not in the shortlist: {sorted(set(asked) - known)}"
        ctx.emit(names.WARNING, {"stage": 5, "text": text}, summary=text[:240])
    if dropped and len(set(dropped)) == len(known):
        raise StepError("EMPTY_SHORTLIST", "the reviewer dropped every shortlisted paper")
    ctx.write(SCREEN_DECISION, {"dropped": dropped, "note": answer.text or ""})
    return None


def _hypotheses_payload(ctx: RunContext) -> tuple[str, list[str]]:
    return gates.HYPOTHESES_PROMPT, [names.HYPOTHESES_FILE]


def _hypotheses_selection(ctx: RunContext) -> GateSelection:
    shown = ctx.read_json(VERIFY, names.HYPOTHESES_FILE)["hypotheses"]
    return GateSelection(
        key=SELECTION_HYPOTHESIS_IDS,
        noun_singular="hypothesis",
        noun_plural="hypotheses",
        valid_ids=[str(h["id"]) for h in shown],
    )


def _final_selection(ctx: RunContext) -> GateSelection:
    """What the Platform accepts: the published set, with a kept candidate under its new id."""
    published = ctx.read_json(LOCK, names.HYPOTHESES_FILE)["hypotheses"]
    return GateSelection(
        key=SELECTION_HYPOTHESIS_IDS,
        noun_singular="hypothesis",
        noun_plural="hypotheses",
        valid_ids=[str(h["id"]) for h in published],
    )


def _hypotheses_apply(ctx: RunContext, answer: GateAnswer) -> str | None:
    if answer.action == "approve":
        ctx.write(
            lock.DECISION,
            {
                "dropped": _ids(answer.params.get("dropped")),
                "kept": _ids(answer.params.get("kept")),
                "note": answer.text or "",
            },
        )
        return None
    _send_back(ctx, findings=feedback_findings(answer.findings), note=answer.text or "")
    return CRITIQUE


# -- the engine ---------------------------------------------------------------------------


def build_spec(kit: Kit) -> EngineSpec:
    """The engine spec; ``kit`` carries the test seams into every step."""

    def bind(
        label: str, key: str, phase: Phase, run: Callable[[RunContext, Kit], Awaitable[StepResult]]
    ) -> Step:
        async def step(ctx: RunContext) -> StepResult:
            return await run(ctx, kit)

        return Step(key, label, phase, step)

    return EngineSpec(
        engine_key=ENGINE_KEY,
        version=__version__,
        steps=[
            bind("Understand", UNDERSTAND, Phase.drafting, understand.run),
            bind("Search", SEARCH, Phase.drafting, search.run),
            bind("Screen", SCREEN, Phase.drafting, screen.run),
            bind("Extract", EXTRACT, Phase.drafting, extract.run),
            bind("Synthesize", SYNTHESIZE, Phase.drafting, synthesize.run),
            bind("Explore the data", EXPLORE, Phase.drafting, explore.run),
            bind("Hypothesize", HYPOTHESIZE, Phase.drafting, hypothesize.run),
            bind("Critique & Refine", CRITIQUE, Phase.reviewing, critique.run),
            bind("Novelty & argument map", VERIFY, Phase.reviewing, verify.run),
            bind("Lock", LOCK, Phase.drafting, lock.run),
        ],
        edges={
            SCREEN: [SEARCH],
            CRITIQUE: [CRITIQUE],
            VERIFY: [CRITIQUE],
        },
        max_loops={
            (SCREEN, SEARCH): MAX_RESEARCHER_ROUNDS,
            (CRITIQUE, CRITIQUE): MAX_REVISIONS,
            (VERIFY, CRITIQUE): MAX_RESEARCHER_ROUNDS,
        },
        gates=[
            GateSpec(
                GATE_SHORTLIST,
                GateKind.question,
                SCREEN,
                ANSWER,
                _shortlist_payload,
                _shortlist_apply,
                _shortlist_selection,
            ),  # fmt: skip
            GateSpec(
                GATE_HYPOTHESES,
                GateKind.artifact_review,
                VERIFY,
                ANSWER,
                _hypotheses_payload,
                _hypotheses_apply,
                _hypotheses_selection,
            ),  # fmt: skip
        ],
        # All are optional: only a dataset run sends them, the records only after a send-back
        # (read in ``dataset_inputs``).
        input_schemas=[
            DATASET_BRIEF,
            DATASET_DATA_CARD,
            DATASET_DATA_SUGGESTIONS,
            EVIDENCE_RECORDS,
        ],
        primary_artifact=names.HYPOTHESES_FILE,
        output_schemas={
            names.HYPOTHESES_FILE: names.HYPOTHESES,
            names.EVIDENCE_FILE: names.EVIDENCE,
            names.ARGUMENT_MAP_FILE: names.ARGUMENT_MAP,
            REVIEW_FINDINGS_FILE: REVIEW_FINDINGS,
            REVISION_DIFF_FILE: REVISION_DIFF,
            REVISION_RESPONSE_FILE: REVISION_RESPONSE,
        },
        optional_integrations=["semantic_scholar", "openalex", "typesafe"],
        activity_types=[
            names.PROGRESS,
            names.WARNING,
            names.ADVISORY,
            names.REVIEW_FINDING,
            names.DECISION,
            names.DECISION_USAGE_ASSUMED,
            names.USAGE_ASSUMED,
            *names.CONTENT,
        ],
        auto_revision=True,
        reuses_prior_run=True,
        revise_entry=CRITIQUE,
        settings_model=HypothesisSettings,
        final_selection=_final_selection,
        replay=lambda ctx, step_key: replay(ctx, kit, step_key),
    )
