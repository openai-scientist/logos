"""The phases of the data Workspace, eight of the work and the handoff, on the phase engine
every kind shares, best done in order: each marks its minimum (``MINIMUM``).

The criteria are the data core's own (``handoff.EXITS``, read by ``handoff._rows``): this module
declares them on ``logos_data.phase_plan`` with what each phase is worth, who does what in it,
what it produces and, for each exit condition, what to do while it does not hold. The
platform's phase service serves the progress, the moves and the agent's phase text from it, the
same way as for every kind.
"""

from __future__ import annotations

from typing import Any

from logos_data.objects import DatasetVersion
from logos_data.phase_plan import Criterion, Exit, Output, Phase, PhasePlan, Roles, Row
from logos_dataset.handoff import EXITS, FIRST, GOALS, INTEGRITY, PHASE_EXIT, PHASES, WITH_DATA

#: Who does what in each phase.
ROLES: dict[str, Roles] = {
    "choose": Roles(
        code="lists the dataset versions the project holds",
        agent="explains what each version is and asks which one the study rests on",
        researcher="chooses the dataset version",
    ),
    "intake": Roles(
        code="reads the file as typed values, hashes it, records its source and checks the typed "
        "table rebuilds the file",
        agent="finds the official page of a public dataset and asks when the version is ambiguous",
        researcher="confirms it is the right file and version, and decides what to seal",
    ),
    "understand": Roles(
        code="guesses each column's type and flags identifiers, times and weights",
        agent="settles the unit of observation, proposes each column's meaning with a quote and "
        "names what is not known; settles in one call what the documents already say, and asks "
        "the researcher only what they leave open",
        researcher="confirms the meaning of the important columns and the outcome, if any",
    ),
    "survey": Roles(
        code="profiles every column, the keys, the duplicates and the relations between features",
        agent="reads the profile, says what stands out and looks past the checks with its own code",
        researcher="has nothing to decide; reads and asks",
    ),
    "diagnose": Roles(
        code="runs the standard checks on every dataset, every time",
        agent="re-checks each finding, rejects false alarms with evidence and classifies each as "
        "an error, a signal or unknown",
        researcher="has nothing to decide; reads and asks",
    ),
    "treat": Roles(
        code="applies each step, measures its impact and keeps the recipe versioned; refuses a "
        "step that learns parameters in layer 2",
        agent="proposes each step with its reason, an alternative and its impact for the purpose",
        researcher="approves the steps that rest on an assumption, drop or merge rows, or touch "
        "the "
        "outcome",
    ),
    "explore": Roles(
        code="computes the views, checks patterns against chance and keeps the look ledger",
        agent="chooses how to look, mines when it fits and writes each observation as a "
        "hypothesis, never a conclusion; tries to break the ones about the outcome with its own "
        "code",
        researcher="says what they expect before looking and picks what is worth pursuing",
    ),
    "verify": Roles(
        code="reruns the checks on layer 2, rebuilds from the raw file and reports before and "
        "after",
        agent="plays the critic: finds the cleaning choices that change a conclusion",
        researcher="reads the quality card",
    ),
    "handoff": Roles(
        code="freezes the version with its constraints, limits and facts in the handoff package",
        agent="explains what the next stage receives",
        researcher="publishes the version and hands it on through the manager's approval",
    ),
}
#: What each phase produces: (key, name, what it holds).
OUTPUTS: dict[str, tuple[str, str, str]] = {
    "choose": ("data_version", "Data version", "the dataset version the Workspace studies"),
    "intake": ("layers", "Raw and typed layers", "the raw file with its hash and source, the "
               "typed table that rebuilds it, and the rows sealed for confirmation"),
    "understand": ("biography", "Data biography", "the column dictionary, the unit of "
                   "observation, the context and the outcome, or none yet"),
    "survey": ("profile", "Data profile", "every check run over the table and the findings"),
    "diagnose": ("diagnosis", "Classified findings", "each finding as an error, a signal or "
                 "unknown, with its evidence"),
    "treat": ("recipe", "Cleaning recipe", "every decision on the findings, each step with its "
              "reason and approval"),
    "explore": ("observations", "Observations", "patterns labelled as hypotheses, checked "
                "against chance, and the look ledger"),
    "verify": ("quality_card", "Quality card", "the verified clean version and its independent "
               "critique"),
    "handoff": ("package", "Handoff package", "the published version with its constraints, "
                "limits and facts"),
}  # fmt: skip
#: What to do while an exit condition does not hold, in plain words.
HINTS: dict[str, str] = {
    "data_version": "Choose the dataset version this Workspace studies.",
    "layer_read": "Let the data be read again: the typed table must rebuild the file exactly.",
    "seal_decided": "Decide whether to keep some rows unseen for confirmation; the agent "
    "explains what each choice allows.",
    "order_read": "Say whether the rows follow time: seal by order, or say why another seal is "
    "right although the columns change along the file.",
    "timing_read": "Say, for each column a document times, whether it is known before the outcome.",
    "metric_settled": "Say how the class outcome is to be scored and against which baseline.",
    "columns_read": "Give each column a meaning, quoting the codebook where there is one.",
    "unit_settled": "Say what one row is: a person, a visit, a transaction. If nobody can tell, "
    "settle that it is not known: it is carried as a limitation.",
    "context_settled": "Understand the data on every topic (domain, environment, entity, "
    "observation unit, data generation, attribute semantics, provenance, potential problems), "
    "each with its evidence, confidence, what stays unknown and what it implies.",
    "outcome_decided": "Name the outcome, or say the data has none yet.",
    "checks_ran": "Run the checks over the whole table.",
    "coverage": "Check every kind of error the card shows unchecked (data_coverage) with code of "
    "your own when the library has no check for it, and add what your run found with covers set "
    "to that kind: a kind that does not apply to this table is shown so by your run.",
    "classified": "Classify each finding as an error, a signal or unknown, with its evidence.",
    "decided": "Decide what to do with each error, each code among the values and repeated rows.",
    "none_pending": "Approve or reject the steps waiting for you.",
    "rebuilt": "Verify the recipe (data_verify): it must rebuild from the original file and its "
    "steps hold before the data is explored.",
    "explored": "Explore the data with methods checked against chance.",
    "outcome_looked": "Look at the outcome with its chart, beside what the researcher "
    "already said they expect.",
    "patterns_checked": "Check each pattern against chance, or correct for the number of looks.",
    "patterns_assessed": "Assess each pattern in the candidate registry (data_assess_pattern): "
    "relevant, not relevant, unstable, a duplicate, rejected or a research opportunity, with "
    "the reason and the evidence.",
    "patterns_challenged": "Hand on what carries the outcome (or that nothing does, with the run "
    "that shows it), and try to break each pattern about the outcome with your own code: name "
    "the other explanation that fits best, test it on the exploration rows with their outcome "
    "(data_load_outcome), and record the pattern again with what came out.",
    "verified": "Verify the current recipe: it must rebuild and its steps hold; what stays "
    "unclean is carried to the handoff as a limitation.",
    "critique": "Have the independent critique run on this version.",
    "published": "Publish a version made from this recipe.",
}

#: The exit conditions each phase cannot be left forward without (``Exit.minimum``): the phases
#: are best done in order, and each leaves only with the work that gives it its value; every other
#: condition is carried as a limitation.
MINIMUM: dict[str, tuple[str, ...]] = {
    "choose": ("data_version",),
    "intake": ("layer_read", "seal_decided"),
    "understand": ("columns_read", "unit_settled", "outcome_decided"),
    "survey": ("checks_ran",),
    "diagnose": ("classified",),
    "treat": ("decided", "none_pending", "rebuilt"),
    # a pattern no run checked against chance keeps its label "exploratory, not corrected" and is
    # carried as a limitation: it never holds the study
    "explore": (),
    "verify": ("verified", "critique"),
    "handoff": ("published",),
}

PLAN = PhasePlan(
    name="data",
    # as in the other three: what cannot be met is told with its reason, and holds nobody back
    open_with_reasons=True,
    # a Workspace that holds a data version starts at its intake; before, at choosing one
    start=lambda record: WITH_DATA if any(True for _ in record.items(DatasetVersion)) else FIRST,
    phases=tuple(
        Phase(
            key,
            name,
            GOALS[key],
            ROLES[key],
            (Output(*OUTPUTS[key]),),
            tuple(
                Exit(
                    k,
                    OUTPUTS[key][0],
                    text,
                    HINTS[k],
                    integrity=k in INTEGRITY,
                    minimum=k in MINIMUM[key],
                )
                for k, text in EXITS[key]
            ),
        )
        for key, name in PHASES
    ),
)


def rows(
    found: dict[str, tuple[dict[str, Any], bool, dict[str, Any]]], work=None
) -> dict[str, Row]:
    """The data core's reading of each phase (``handoff._rows``: criteria, started, counts) as
    the engine's rows; ``work(phase)``: the work left in it (``worklist``), as items."""
    out = {}
    for key, (criteria, started, counts) in found.items():
        items = [] if work is None else work(key)
        out[key] = Row(
            {k: Criterion(c["state"], c["why"], c.get("evidence") or {})
             for k, c in criteria.items()},
            started,
            counts,
            work=[
                {"text": i["text"], "tool": i.get("tool"),
                 "ids": [str(x) for x in (i.get("columns") or [i.get("finding") or i.get("step")])
                         if x]}
                for i in items
            ],
        )  # fmt: skip
    return out


def carry(cleaning: Any, done: Any, entered: Any) -> list[Any]:
    """A move forward (``done``, ``entered``: its records): each exit condition not met becomes a
    limitation of the data version, carried to the handoff and its label."""
    target = dict(PHASES)[entered.phase]
    return [
        cleaning.add_limitation(PHASE_EXIT, f"{text} (not met when the study moved to {target})")
        for text in done.carried
    ]
