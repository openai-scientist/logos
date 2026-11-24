"""Where each move of a logos section sits among the bank's move steps (logos spec 11, WB-304,
Q-B3). Logos keeps its own moves, slots and paragraph contracts (WB-614); a bank step lends the
move its frames, rules and overclaims. The table is logos's: the bank does not know logos's moves.

Data is written by code from the record and draws on the Methods steps of the bank; Limitations
draws on the Discussion move that bounds the claims (``discussion.m4``, Q-B1).
"""

from __future__ import annotations

from typing import Any

from logos_writing.bank.data import Bank
from logos_writing.bank.wording import compute_wording, pick_frames

#: (logos section, logos move) -> bank steps, in the order the move draws on them.
MOVE_STEPS: dict[tuple[str, str], tuple[str, ...]] = {
    ("introduction", "territory"): (
        "introduction.m1.s1",
        "introduction.m1.s2",
        "introduction.m1.s3",
    ),
    ("introduction", "niche"): ("introduction.m2.s1", "introduction.m2.s2", "introduction.m2.s4"),
    ("introduction", "occupy"): ("introduction.m3.s1", "introduction.m3.s2"),
    ("introduction", "approach"): ("introduction.m3.s4",),
    ("introduction", "contributions"): ("introduction.m3.s5", "introduction.m3.s6"),
    ("related_work", "theme"): ("related_work.m1.s1", "related_work.m1.s2"),
    ("related_work", "comparison"): ("related_work.m2.s1", "related_work.m2.s2"),
    ("data", "source"): ("methods.m2.s2",),
    ("data", "population"): ("methods.m1.s3",),
    ("data", "outcome"): ("methods.m2.s3",),
    ("data", "exclusions"): ("methods.m3.s1",),
    ("data", "inputs"): ("methods.m2.s3",),
    ("methods", "design"): ("methods.m1.s1", "methods.m1.s5"),
    ("methods", "models"): ("methods.m2.s4",),
    ("methods", "evaluation"): ("methods.m2.s5", "methods.m2.s3"),
    ("methods", "analysis"): ("methods.m3.s2", "methods.m3.s4"),
    ("methods", "lock_and_deviations"): ("methods.m1.s4",),
    ("methods", "reproducibility"): ("methods.m3.s5",),
    ("results", "overview"): ("results.m1.s1", "results.m1.s2"),
    ("results", "hypotheses"): ("results.m2.s1", "results.m2.s3", "results.m2.s4"),
    ("results", "robustness"): ("results.m2.s2",),
    ("results", "exploratory"): ("results.m2.s2",),
    ("discussion", "answer"): ("discussion.m1.s2", "discussion.m2.s1", "discussion.m2.s2"),
    ("discussion", "comparison"): ("discussion.m3.s1", "discussion.m3.s2"),
    ("discussion", "implications"): ("discussion.m5.s1", "discussion.m5.s2"),
    ("discussion", "strengths"): ("discussion.m4.s3",),
    ("discussion", "open_questions"): ("discussion.m2.s4", "discussion.m5.s3"),
    ("discussion", "so_what"): ("discussion.m5.s1", "discussion.m5.s2"),
    ("limitations", "scope"): ("discussion.m4.s4",),
    ("limitations", "data"): ("discussion.m4.s1",),
    ("limitations", "design"): ("discussion.m4.s1", "discussion.m4.s2"),
    ("limitations", "conditions"): ("discussion.m4.s4",),
    # The planner's paragraph of the hypotheses the study deferred: what it did not test.
    ("limitations", "deferred"): ("discussion.m4.s1",),
    ("conclusion", "summary"): ("conclusion.m1.s1", "conclusion.m1.s2", "conclusion.m2.s1"),
    ("conclusion", "next_step"): ("conclusion.m3.s1",),
}


#: The bank steps the title and the abstract do, as logos's front writer is held to them
#: (``prompts.FRONT``; checked by ``front_problems`` and the verifier). The title names the
#: subject, the outcome and the setting, never the result (so never ``title.m1.s3``). The
#: abstract gives the context and the gap, the objective, the data and design, the main results
#: with their verdicts, the main limitation and the main point.
FRONT_STEPS: dict[str, tuple[str, ...]] = {
    "title": ("title.m1.s1", "title.m1.s4"),
    "abstract": (
        "abstract.m1.s1",
        "abstract.m1.s2",
        "abstract.m2.s1",
        "abstract.m3.s1",
        "abstract.m4.s1",
        "abstract.m5.s1",
    ),
}


def venue_steps(blueprint: dict[str, Any]) -> set[str]:
    """The steps the venue's outline places."""
    return {st["id"] for s in blueprint.get("sections") or [] for st in s.get("steps") or []}


def steps_of(section_id: str, move: str, blueprint: dict[str, Any]) -> list[str]:
    """The bank steps a logos move draws on that the venue's outline places. A section logos keeps
    where the venue has none of its kind (a Conclusion for Nature, Q-B16) draws on the table's
    steps as they are."""
    placed = venue_steps(blueprint)
    table = MOVE_STEPS.get((section_id, move), ())
    own = [s for s in table if s in placed]
    roles = {s.split(".", 1)[0] for s in placed}
    if not own and table and all(s.split(".", 1)[0] not in roles for s in table):
        return list(table)
    return own


def unplaced_moves(profile: Any, blueprint: dict[str, Any]) -> list[tuple[str, str]]:
    """The logos moves with no step in the venue's outline: told at the checklist, never dropped
    (WB-304)."""
    return [
        (s.section_id, move)
        for s in profile.sections
        for move in s.moves
        if not steps_of(s.section_id, move, blueprint)
    ]


def move_plan(
    bank: Bank, journal_id: str, section_id: str, move: str, blueprint: dict[str, Any]
) -> list[dict[str, Any]]:
    """What the bank lends one logos move, step by step: the step's name, its rules with where
    each comes from and its status, its overclaims, and the frames the blueprint would keep with
    no claim (a claim's cap narrows them, WB-303)."""
    out = []
    moves = {st["id"]: (m, st) for m in bank.entries("moves") for st in m.get("steps") or []}
    for step_id in steps_of(section_id, move, blueprint):
        wording = compute_wording(bank, {"step": step_id, "journal": journal_id})
        _, step = moves[step_id]
        out.append(
            {
                "step": step_id,
                "name": step.get("name"),
                "rules": wording["rules"],
                "overclaims": [o["id"] for o in wording["overclaims"]],
                "frames": pick_frames(wording["frames"], wording["frameCap"]),
            }
        )
    return out
