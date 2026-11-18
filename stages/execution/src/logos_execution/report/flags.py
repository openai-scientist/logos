"""Every flag a main verdict can carry, with what it costs and how each reader words it.

A flag never changes the verdict. ``points`` is what it costs the grade; ``reason`` is the grade's
line for it ("" when the flag brings its own, as ``adjustment_flips`` does with its note);
``robustness`` marks a failed robustness check or diagnostic, which the package's quality gate
reads; ``next_step`` and ``why`` replace a ``write_paper`` next step, strongest flag first (the
order of ``FLAGS``); ``words`` is the line of the report and of the package; ``plain`` is the line
for a reader who has not met the flag names ("" reuses ``words``).

A negative control outcome that the exposure should not touch is associated with it, so the design
carries a bias that a new test of the same design would repeat: the plan changes. A fork that
reaches another verdict shows that the answer depends on an analysis choice; choosing the choice by
its result would add a path, so the locked plan is tested again on new rows.
"""

from __future__ import annotations

from typing import NamedTuple, get_args

from logos_contract.artifacts.execution import Flag as WireFlag


class Flag(NamedTuple):
    points: int
    words: str
    reason: str = ""
    robustness: bool = False
    next_step: str = ""
    why: str = ""
    plain: str = ""


FLAGS: dict[str, Flag] = {
    "negative_control_associated": Flag(
        points=1,
        words="the negative control outcome is associated with the exposure",
        reason="the negative control outcome is associated with the exposure",
        robustness=True,
        next_step="revise_plan",
        why="the negative control outcome is associated with the exposure, so the design carries "
        "a bias that a new test of the same design would repeat",
    ),
    "bad_diagnostic": Flag(
        points=1,
        words="a model diagnostic is bad",
        reason="a model diagnostic is bad",
        robustness=True,
        next_step="revise_plan",
        why="a model diagnostic is bad, so the model of the plan does not fit these data and a new "
        "test of the same model would repeat the misfit",
    ),
    # the margin was converted from the scale the researcher stated it in; its reason is the note
    "scales_disagree": Flag(
        points=1,
        words="the scale the test reads and the scale the researcher stated the margin in place "
        "the effect differently against the margin",
        next_step="revise_plan",
        why="the margin was stated on one scale and tested on another, and the two place the "
        "effect differently against it, so the next plan tests the margin on the scale the "
        "researcher stated it in",
        plain="the answer about the size depends on the scale the margin is read on",
    ),
    "not_robust": Flag(
        points=1,
        words="a robustness fork reaches a different verdict",
        reason="not robust: a robustness fork reaches a different verdict",
        robustness=True,
        next_step="replicate",
        why="a robustness fork reaches another verdict, so the answer depends on an analysis "
        "choice that only a new test of the locked plan on new rows can settle",
        plain="another reasonable analysis reaches a different answer",
    ),
    "permutation_disagrees": Flag(
        points=1,
        words="the permutation p value and the model p value disagree",
        reason="the permutation p value and the model p value disagree",
        next_step="replicate",
        why="the permutation p value and the model p value reach different sides of alpha, so the "
        "model's p value is not trusted until new rows confirm it",
    ),
    # a declared, planned step
    "fallback_used": Flag(points=0, words="a declared fallback was used"),
    # a comparison with other adjustment sets, never the verdict
    "adjustment_dependent": Flag(
        points=0,
        words="this result depends on the adjustment set",
        plain="the answer changes with the variables adjusted for",
    ),
    # a diagnostic of the planned model outside the plan: it never changes a verdict or a grade
    "line_poor": Flag(
        points=0,
        words="the straight line of the planned model describes the exposure poorly",
        plain="one slope does not describe how the outcome changes along the exposure",
    ),
    # a comparison set places the effect elsewhere against the margin; its reason is the flip note
    "adjustment_flips": Flag(
        points=1,
        words="a comparison set places the effect elsewhere against the margin than the planned "
        "set",
    ),
}

# a flag the hand-off vocabulary does not hold would fail the bundle of the run that raises it,
# after the results are opened: the stage refuses to start with one
if _unknown := sorted(set(FLAGS) - set(get_args(WireFlag))):
    raise RuntimeError(f"flags outside the hand-off vocabulary: {', '.join(_unknown)}")


def words_of(flag: str) -> str:
    """The report's line for a flag; the flag's own name when the table does not hold it."""
    entry = FLAGS.get(flag)
    return entry.words if entry else flag


def plain_of(flag: str) -> str:
    """The plain line for a flag: its ``plain`` words, else its report line."""
    entry = FLAGS.get(flag)
    return (entry.plain or entry.words) if entry else flag


#: Flags that say a robustness check or a diagnostic of the result failed.
ROBUSTNESS_FLAGS = tuple(name for name, f in FLAGS.items() if f.robustness)
#: A flag that changes a ``write_paper`` next step, strongest first, with the step and the reason.
NEXT_STEP_FLAGS = tuple((name, f.next_step, f.why) for name, f in FLAGS.items() if f.next_step)
