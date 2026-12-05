"""The experiment design engine: turn the selected hypotheses into an analysis plan whose program
already ran on a twin of the data, on the common stage harness. Read this file to know the whole
flow.

    snapshot + hypothesis set -> prelude -> design built by code (estimand, protocol, causal
         diagram, program, golden output on a twin, first answer on the exploration rows)
         -> the agent and the researcher change parts of it -> lock

Code runs the prelude (``prelude.py``, then ``workbench/prelude.py``): it reads the dataset snapshot
and the hypothesis set, has the model pick a family for each hypothesis, and builds a complete
first design. The agent judges and improves that design with the tools of ``tools/``; code keeps
each choice and builds the design again with it. The lock stands on three things only: an estimand
of each hypothesis, a program the registry accepts with a golden output on the twin
(``items.py``), and the researcher's approval with a teach-back sentence. Every other part that is
missing is a named gap of the plan (``AnalysisPlan.open_gaps``), which the lock question and the
result state as a limit.

The program of a hypothesis is a row of the analysis registry. Its golden output runs on a twin
built only from aggregates the data host releases through one table job (``releases.py``); no
aggregate that relates a variable to an outcome is ever asked, so the result stays open until the
plan is locked. Code builds the family structure, the interpretation table and the renders
(``plan.py``, ``report/``).

``handoff.py`` builds the published files: ``exp_plan.md`` (the statistical analysis plan, the
primary artifact), the experiment index, the analysis plan, the lock when locked and the story.
"""

from __future__ import annotations

from importlib import metadata

from logos_contract import PLATFORM_DATASET
from logos_engine import EngineSpec
from logos_engine.harness import Budgets, HarnessSpec, no_fix, to_engine_spec

from logos_experiment_design import handoff, live_events, names, story  # noqa: F401
from logos_experiment_design.checkpoints import CHECKPOINTS
from logos_experiment_design.guards import GUARDS
from logos_experiment_design.items import CONTRACT, OUTCOMES, locked
from logos_experiment_design.ledger import records, statement_frame
from logos_experiment_design.prelude import PRELUDE
from logos_experiment_design.review import METHODOLOGIST, OBJECT, snapshot_guard
from logos_experiment_design.settings import ExperimentDesignSettings
from logos_experiment_design.tools import ACTIONS, agent_tools
from logos_experiment_design.tools.aside import aside_gaps
from logos_experiment_design.tools.lock import LOCK_PLAN, REOPEN_LOCK
from logos_experiment_design.workbench import build
from logos_experiment_design.workbench import state as workbench
from logos_experiment_design.workbench.prelude import prelude_workbench
from logos_experiment_design.workbench.prompt import WORKBENCH_PROMPT
from logos_experiment_design.workspace import AGENT_VIEWS, hypotheses_of, mapping

ENGINE_KEY = names.ENGINE_KEY


def _version() -> str:
    try:
        return metadata.version("logos-experiment-design")
    except metadata.PackageNotFoundError:
        return "0+unknown"


#: Only a model call is bounded in time: the stage and its tasks end by the agent's own finish or
#: by the run's token budget, not by a clock.
BUDGETS = Budgets(call_s=120)


def _gaps(ws) -> list[str]:
    """The gaps of the stage: the hypotheses set aside, and each part of the design that stays
    open."""
    return aside_gaps(ws) + [workbench.gap_line(g) for g in workbench.gaps_of(ws)]


def _ask_context(ws) -> dict:
    """What an answer to a question the researcher typed at a gate may read: every hypothesis of
    the plan and the design as it stands for it, not only the one the gate asks about."""
    programs = mapping(ws, "programs")
    return {
        "hypotheses": [
            {
                "id": h["id"],
                "statement": h.get("statement"),
                "primary": h.get("primary"),
                "exposure": h.get("exposure"),
                "outcome": h.get("outcome"),
                "claim_type": h.get("claim_type"),
                "family": (programs.get(h["id"]) or {}).get("family"),
                "adjusts_for": (programs.get(h["id"]) or {}).get("covariates") or [],
            }
            for h in hypotheses_of(ws)
        ],
    }


def harness_spec() -> HarnessSpec:
    return HarnessSpec(
        engine_key=ENGINE_KEY,
        # the answers of the releases: read by code only, so no agent reads an aggregate directly
        hidden=frozenset({"release_answers"}),
        agent_views=AGENT_VIEWS,
        ask_context=_ask_context,
        views_only=True,
        budgets=BUDGETS,
        activity_types=[build.PROGRESS, live_events.LIVE_VIEW],
        version=_version(),
        contract=CONTRACT,
        outcomes=OUTCOMES,
        prelude=[*PRELUDE, prelude_workbench],
        tools=agent_tools(),
        actions=ACTIONS,
        checkpoints=CHECKPOINTS,
        researcher_decisions=frozenset({LOCK_PLAN, REOPEN_LOCK}),
        # the snapshot guard runs last: it saves the plan only for a lock the other guards allow
        guards=[*GUARDS, snapshot_guard],
        reviewers=[METHODOLOGIST],
        statements=statement_frame,
        system_prompt=WORKBENCH_PROMPT,
        keep_findings_as_risks=lambda ws: True,
        # The Platform seals the exact bytes of the plan; the experiment index names them by hash.
        handoff=(names.EXP_PLAN_FILE, names.EXP_PLAN),
        build_handoff=handoff.build_exp_plan,
        input_schemas=[
            names.SNAPSHOT,
            names.HYPOTHESIS_SET,
            names.HYPOTHESES,
            PLATFORM_DATASET,
            names.RESEARCH_TREE,
            # the Writing Bank's frame of the run, when the venue is chosen before the design:
            # its designs and their threats to validity, which the plan checks before the lock
            names.BANK_FRAME,
        ],
        required_input_schemas=[names.SNAPSHOT, names.HYPOTHESIS_SET],
        settings_model=ExperimentDesignSettings,
        review_object=OBJECT,
        reviewed_actions={LOCK_PLAN: OBJECT},
        repair_before_ask=True,
        gaps=_gaps,
        # see review.py: a confirmed finding is a challenge on the record it names, which the
        # agent answers before the lock question; a blocking finding is also kept as a known risk
        review_records=records,
        # the lock hashes the records with the plan: once it holds, no review writes to them
        records_pinned=locked,
        fix=no_fix,
        handoff_items={names.LOCK_FILE: "lock"},  # the execution stage cannot start without it
        outputs=[
            (names.EXPERIMENT_INDEX_FILE, names.EXPERIMENT_INDEX, handoff.build_experiment_index),
            (names.ANALYSIS_PLAN_FILE, names.ANALYSIS_PLAN, handoff.build_analysis_plan),
            (names.LOCK_FILE, names.LOCK, handoff.build_lock),
            (names.STORY_FILE, names.STORY, story.build_story),
        ],
    )


def build_spec() -> EngineSpec:
    return to_engine_spec(harness_spec())
