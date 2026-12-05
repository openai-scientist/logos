"""The rule that turns an estimate into a row of an interpretation table.

A table row holds the facts that must be true for it; the first row, in table order, whose every
fact holds is the verdict, else the ``otherwise`` row. The rule reads no data and adjusts no p
value: the caller says whether the p value and the equivalence p value are below the level it
uses (a family of one, or a family adjusted by Holm).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from logos_analysis.equivalence import outside_p, ruled_out_p, tost_p

#: Rows that are never matched by their conditions: the first two are fallbacks, the third is the
#: row of a result without an estimate.
UNMATCHED_KEYS = ("never", "otherwise", "estimate_available")

#: The parts of the line an interval can reach against a margin, and against zero without one.
BELOW, INSIDE, ABOVE = "below", "inside", "above"


def direction_of(rule: Mapping[str, Any]) -> str:
    """The direction of a decision rule with its spaces removed and ``!=`` for the unequal sign."""
    return "".join(str(rule.get("direction") or "").split()).replace("≠", "!=")


def sign_fact(value: float, direction: str) -> str:
    """Whether the sign of ``value`` is the predicted one, the opposite one or neither."""
    sign = (value > 0) - (value < 0)
    if direction == ">0":
        return "predicted" if sign > 0 else "opposite" if sign < 0 else "none"
    if direction == "<0":
        return "predicted" if sign < 0 else "opposite" if sign > 0 else "none"
    if direction == "!=0":
        return "predicted" if sign != 0 else "none"
    return "none"


def tost_p_value(estimate: Mapping[str, Any], rule: Mapping[str, Any]) -> float | None:
    """The p value of the two one-sided tests against the margin of the rule, from the standard
    error of the estimate; None when the rule has no margin or the result has no standard error."""
    sesoi, se = rule.get("sesoi"), estimate.get("se")
    if sesoi is None or se is None:
        return None
    return tost_p(estimate["value"], se, sesoi, estimate.get("df"))


def outside_p_value(estimate: Mapping[str, Any], rule: Mapping[str, Any]) -> float | None:
    """The p value of the test that the effect lies outside the margin of the rule, from the
    standard error of the estimate; None when the rule has no margin or the result has no
    standard error."""
    sesoi, se = rule.get("sesoi"), estimate.get("se")
    if sesoi is None or se is None:
        return None
    return outside_p(estimate["value"], se, sesoi, estimate.get("df"))


#: The side of the line each direction predicts: the side of the margin whose size the data can
#: rule out.
_PREDICTED_SIDE = {">0": ABOVE, "<0": BELOW}
#: The directions ``rules_out`` reads: a sign, either sign, or no effect.
_DIRECTIONS = (">0", "<0", "!=0", "≈0")


@dataclass(frozen=True)
class RuledOut:
    """What an interval rules out against the margin. Every effect above ``above`` and below
    ``below`` is ruled out (the ends of the interval; at the level 1 - 2 alpha they are the
    one-sided bounds at alpha). ``sides`` are the sides on which an effect of the margin or more
    is ruled out, ``predicted`` the side the direction predicts (None for either sign or none)."""

    above: float
    below: float
    margin: float | None
    predicted: str | None

    @property
    def sides(self) -> tuple[str, ...]:
        if self.margin is None:
            return ()
        short = ((ABOVE, self.above < self.margin), (BELOW, self.below > -self.margin))
        return tuple(side for side, ruled in short if ruled)

    @property
    def predicted_size(self) -> bool:
        """Whether an effect of the margin or more on the predicted side is ruled out."""
        return self.predicted is not None and self.predicted in self.sides


def rules_out(
    direction: str, sesoi: float | None, ci90: tuple[float | None, float | None]
) -> RuledOut | None:
    """What the equivalence interval ``ci90`` (low, high) rules out against the margin ``sesoi``
    under ``direction``, the only place that says it; None for a direction that predicts no side
    this reads, or an interval that is missing or runs backwards. A rejection of the one-sided
    test at alpha that the effect reaches the margin is this interval ending short of it
    (Lakens 2017; Lakens, Scheel and Isager 2018)."""
    low, high = ci90
    spec = "".join(direction.split()).replace("≠", "!=")
    if spec not in _DIRECTIONS or low is None or high is None or low > high:
        return None
    return RuledOut(above=high, below=low, margin=sesoi, predicted=_PREDICTED_SIDE.get(spec))


def ruled_out_p_value(estimate: Mapping[str, Any], rule: Mapping[str, Any]) -> float | None:
    """The p value of the one-sided test that the effect reaches the margin on the predicted side,
    from the standard error of the estimate; None when the rule has no margin or no predicted
    side (a hypothesis of either sign or of no effect), or the result has no standard error."""
    sesoi, se = rule.get("sesoi"), estimate.get("se")
    side = _PREDICTED_SIDE.get(direction_of(rule))
    if sesoi is None or se is None or side is None:
        return None
    return ruled_out_p(estimate["value"], se, sesoi, 1 if side == ABOVE else -1, estimate.get("df"))


def facts(
    estimate: Mapping[str, Any],
    rule: Mapping[str, Any],
    p_below: bool,
    tost_below: bool | None = None,
    outside_below: bool | None = None,
    ruled_out_below: bool | None = None,
) -> dict[str, Any]:
    """The facts a table row can name. ``tost_below`` says whether the equivalence p value, adjusted
    for the family, is below alpha, ``outside_below`` whether the p value of the test that the
    effect lies outside the margin is, and ``ruled_out_below`` whether the p value of the test
    that the effect reaches the margin on the predicted side is; with none (the result has no
    standard error) the interval of level 1 - 2 alpha decides, which is the same test without the
    adjustment."""
    low, high = estimate["ci_low"], estimate["ci_high"]
    low90, high90 = estimate["ci90_low"], estimate["ci90_high"]
    sesoi = rule.get("sesoi")
    has_margin = sesoi is not None
    equivalence_within = has_margin and -sesoi < low90 and high90 < sesoi
    equivalence_outside = has_margin and (low90 > sesoi or high90 < -sesoi)
    found = rules_out(direction_of(rule), sesoi, (low90, high90))
    short_of_margin = found is not None and found.predicted_size
    return {
        "p_below_adjusted_alpha": p_below,
        "sign": sign_fact(estimate["value"], direction_of(rule)),
        "interval_within_sesoi": has_margin and -sesoi < low and high < sesoi,
        "equivalence_interval_within_sesoi": equivalence_within,
        "tost_p_below_adjusted_alpha": has_margin
        and (equivalence_within if tost_below is None else tost_below),
        "interval_outside_sesoi": has_margin and (low > sesoi or high < -sesoi),
        "equivalence_interval_outside_sesoi": has_margin
        and (equivalence_outside if outside_below is None else outside_below),
        "predicted_size_ruled_out": found is not None
        and found.predicted is not None
        and (short_of_margin if ruled_out_below is None else ruled_out_below),
    }


def row_index(table: Sequence[Mapping[str, Any]], held: Mapping[str, Any]) -> int | None:
    """The first row, in table order, whose every condition holds in ``held``; else the
    ``otherwise`` row."""
    for index, row in enumerate(table):
        condition = row.get("condition") or {}
        if any(key in condition for key in UNMATCHED_KEYS):
            continue
        if condition and all(held.get(key) == want for key, want in condition.items()):
            return index
    for index, row in enumerate(table):
        if (row.get("condition") or {}).get("otherwise"):
            return index
    return None


def verdict_at_alpha(
    estimate: Mapping[str, Any], table: Sequence[Mapping[str, Any]], rule: Mapping[str, Any]
) -> str:
    """The verdict of ``estimate`` at the level ``rule["alpha"]`` with no adjustment for a family
    (a family of one); ``inconclusive`` when no row holds, as the judge reads it."""
    alpha = rule["alpha"]
    tost, outside = tost_p_value(estimate, rule), outside_p_value(estimate, rule)
    ruled_out = ruled_out_p_value(estimate, rule)
    index = row_index(
        table,
        facts(
            estimate,
            rule,
            estimate["p_value"] < alpha,
            None if tost is None else tost < alpha,
            None if outside is None else outside < alpha,
            None if ruled_out is None else ruled_out < alpha,
        ),
    )
    return table[index]["verdict"] if index is not None else "inconclusive"


#: Where each verdict word places the effect against the margin. Two words with one place make the
#: same claim about the margin: ``trivial`` (differs from zero) and ``equivalent`` (does not) both
#: say the effect is smaller than the margin.
MARGIN_PLACE = {
    "supported": "beyond, predicted side",
    "contradicted": "beyond, other side",
    "trivial": "inside",
    "equivalent": "inside",
    "size_ruled_out": "short of the predicted size",
    "inconclusive": "crossing",
}


def same_margin_claim(first: str, second: str) -> bool:
    """Whether two verdict words place the effect at the same place against the margin; a word
    outside the table only agrees with itself."""
    return MARGIN_PLACE.get(first, first) == MARGIN_PLACE.get(second, second)


def margin_place(estimate: Mapping[str, Any], sesoi: float | None) -> frozenset[str]:
    """Where the interval of ``estimate`` places the effect: the parts of the line it reaches,
    below minus the margin, inside the margin and above the margin; without a margin, below and
    above zero. Two estimates with the same place make the same claim about the margin."""
    low, high = estimate["ci_low"], estimate["ci_high"]
    if not sesoi:
        reached = ((BELOW, low < 0), (ABOVE, high > 0))
    else:
        reached = (
            (BELOW, low < -sesoi),
            (INSIDE, low < sesoi and high > -sesoi),
            (ABOVE, high > sesoi),
        )
    return frozenset(part for part, hit in reached if hit)


#: The kinds of the comparison designs that move columns whose order with the exposure nobody
#: confirmed: the one that adds every such column to the planned set, and one that moves a single
#: column into or out of it.
UNCONFIRMED_SET = "unconfirmed_timing"
UNCONFIRMED_COLUMN = "unconfirmed_timing_column"
#: The kind of a comparison design that adds some, not all, of those columns (it names them in
#: ``columns``), so that every set of replies about their order has its own locked answer.
UNCONFIRMED_SUBSET = "unconfirmed_timing_subset"
#: The kinds above, which every reader of the order comparisons reads.
UNCONFIRMED_KINDS = (UNCONFIRMED_SET, UNCONFIRMED_COLUMN, UNCONFIRMED_SUBSET)


#: The states of a premise of the design, here the order of a column with the exposure: the
#: researcher said so; an agent stated it with a reason and the researcher has not objected;
#: nobody gave a reason either way.
CONFIRMED, STANDING, OPEN = "confirmed", "standing", "open"


def _premise(premises: Mapping[str, str], column: str) -> str:
    return premises.get(column, OPEN)


def _moves(main: str, comparisons: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """The comparisons that place the effect elsewhere against the margin than ``main``; one that
    computed nothing says nothing."""
    return [
        c
        for c in comparisons
        if c["verdict"] != "not_computed" and not same_margin_claim(c["verdict"], main)
    ]


def _names(columns: Sequence[str]) -> str:
    return ", ".join(columns)


#: The steps of ``NextStepKind`` the claim function decides between, by name.
WRITE_PAPER, CONFIRM_ORDER = "write_paper", "confirm_order"
#: The claim value of an answer that turns on a premise nobody gave a reason for.
CONDITIONAL = "conditional"
#: The id of the rule ``judge_claim`` applies; a change of the rule is a new id.
RULE_ID = "assessment/12"
#: The value and the code of a supported verdict read on every row with no part held back to test
#: it: the claim is consistent with the hypothesis and not confirmed.
EXPLORATORY, EXPLORATORY_ALL = "exploratory", "exploratory_all"
#: The code of a supported verdict held at ``exploratory`` because the confirmation part cannot
#: carry it (``weak_confirmation``).
WEAK_CONFIRMATION = "weak_confirmation"
#: The confirmation power under which a confirmation part cannot carry a claim.
POWER_FLOOR = 0.5
#: The reason ``weak_confirmation`` gives for confirmation rows an earlier run already unsealed.
WEAK_UNSEALED = "The confirmation rows were already unsealed by an earlier run"


def unsealed_before(verdict: Mapping[str, Any] | None) -> bool:
    """Whether earlier runs on the same file already unsealed its confirmation rows, from the
    ``not_fresh`` label of the verdict (``label_not_fresh``): the rows are the same whatever the
    claim, so any earlier unsealing run counts."""
    label = (verdict or {}).get("not_fresh") or {}
    return bool(label.get("seen_runs") or label.get("earlier_runs"))


def weak_confirmation(hypothesis: Mapping[str, Any], unsealed: bool = False) -> str | None:
    """Why the confirmation part of ``hypothesis`` (its item of the plan) cannot carry a supported
    or effect claim, or None: the researcher used every row with no confirmation part, looked at
    the data before the lock (``prior_knowledge`` recorded), an earlier run already unsealed the
    confirmation rows (``unsealed``, from ``unsealed_before``), or the measured confirmation power
    (``split_choice.power``) is under ``POWER_FLOOR``. The finding's claim kind and the
    assessment's value both read this one rule."""
    prior = hypothesis.get("prior_knowledge")
    choice = hypothesis.get("split_choice")
    prior = prior if isinstance(prior, Mapping) else {}
    choice = choice if isinstance(choice, Mapping) else {}
    power = choice.get("power")
    if choice.get("kind") == "exploratory_all":
        return "The researcher used every row with no confirmation part"
    if prior.get("status") == "recorded":
        return "The researcher looked at this data before the lock"
    if unsealed:
        return WEAK_UNSEALED
    if isinstance(power, int | float) and not isinstance(power, bool) and power < POWER_FLOOR:
        return f"The confirmation part has a power of {power:.2f}, under {POWER_FLOOR}"
    return None


#: The codes of the two ceilings on a supported verdict: no margin was stated, and a causal claim
#: has no diagram that holds (an exposure the records hold as assigned at random needs none:
#: ``logos_analysis.finding.diagram_holds``).
NO_MARGIN, NO_DIAGRAM = "no_margin", "no_diagram"
#: What a claim with no margin says: the direction was tested, the size was not judged.
SIZE_NOT_ASSESSED = (
    "no smallest effect that matters was stated, so the claim is about the direction only: "
    "whether the size matters in practice is not assessed"
)
#: The state of a second computation that agrees with the first.
AGREED = "equal"  # the status of a second computation that gives the same number
#: The side of the exposure each stated order puts a column on: one fixed before it belongs in
#: the adjustment set; one fixed at the same time or after it may carry its effect and does not.
SIDE_OF_ORDER = {"before": "in", "concurrent": "out", "after": "out"}
#: How strongly each state of a premise stands; an answer that contradicts a stronger one is
#: worse grounded.
_WEIGHT = {CONFIRMED: 0, STANDING: 1}


def misfits(
    covariates: Sequence[str] | frozenset[str],
    columns: Sequence[str],
    premises: Mapping[str, str],
    orders: Mapping[str, str],
) -> tuple[int, int]:
    """How far the adjustment set ``covariates`` of one locked answer contradicts the orders the
    records in force state for ``columns``: the number of confirmed orders it contradicts, then
    the number of standing ones. A column fixed before the exposure that the set leaves out, or
    one fixed after it that the set holds, is a contradiction; an open order is none."""
    found = [0, 0]
    held = set(covariates)
    for column in columns:
        state, order = premises.get(column, OPEN), orders.get(column)
        if state not in _WEIGHT or order not in SIDE_OF_ORDER:
            continue
        if (SIDE_OF_ORDER[order] == "in") != (column in held):
            found[_WEIGHT[state]] += 1
    return found[0], found[1]


#: Words for each part of the line an interval reaches against a margin.
_PART_WORDS = {
    BELOW: "below minus the margin",
    INSIDE: "inside the margin",
    ABOVE: "above the margin",
}


def place_words(estimate: Mapping[str, Any] | None, sesoi: float | None) -> str:
    """Where the 95% interval of ``estimate`` lies against the margin, in words read from the
    interval itself; empty without an interval."""
    if (
        not isinstance(estimate, Mapping)
        or estimate.get("ci_low") is None
        or estimate.get("ci_high") is None
    ):
        return ""
    place = margin_place(estimate, sesoi)
    if not sesoi:
        if place in ({BELOW}, {ABOVE}):
            return f"the 95% interval lies wholly {'below' if BELOW in place else 'above'} zero"
        return "the 95% interval reaches zero"
    parts = [_PART_WORDS[p] for p in (BELOW, INSIDE, ABOVE) if p in place]
    if len(parts) == 1:
        return f"the 95% interval lies wholly {parts[0]}"
    return f"the 95% interval reaches {' and '.join(parts)}"


def judge_claim(
    verdict: str,
    *,
    comparisons: Sequence[Mapping[str, Any]] = (),
    premises: Mapping[str, str] | None = None,
    status: Mapping[str, Any] | None = None,
    unproven: str | None = None,
    differs: str | None = None,
    graded: Sequence[str] = (),
    not_fresh: bool = False,
    open_rivals: Sequence[str] = (),
    planned_step: str = "",
    flag_steps: Sequence[tuple[str, str, str]] = (),
    failed: Sequence[tuple[str, str, str]] = (),
    premise: str = "the plan as locked",
    experiment_id: str | None = None,
    exposure: Sequence[str] = (),
    main_covariates: Sequence[str] = (),
    orders: Mapping[str, str] | None = None,
    estimate: Mapping[str, Any] | None = None,
    sesoi: float | None = None,
    margin: bool = True,
    diagram: bool = True,
    all_rows: bool = False,
    weak: str | None = None,
    lowered: Sequence[tuple[str, str]] = (),
) -> dict[str, Any]:
    """The claim a main verdict allows, and the step that would settle it: the one rule that the
    experiment design stage applies to the projected exploration estimates of each candidate
    design before the lock and the execution stage applies to the confirmation results after the
    unseal.

    ``verdict`` is the word the locked table gives the main estimate. ``comparisons`` are the
    comparison designs that move columns whose order with the exposure a premise holds, each with
    its ``verdict``, the ``columns`` it moves and ``second_path`` (``agree`` when a second
    computation agrees with it; a comparison that leads without one allows no claim);
    ``premises`` maps each such column to its state (``CONFIRMED``, ``STANDING``, ``OPEN``; a
    column it does not name is open). What only the confirmation rows can say comes in as
    inputs: ``status`` is layer 1 of the program (its ``state``, ``code`` and ``reason``; when
    None, read from the verdict), ``unproven`` and ``differs`` the state of the second
    computation of the main program, ``graded`` the flags that bear on the claim, ``not_fresh``
    an earlier unseal of the claim on these rows, ``open_rivals`` the rival explanations the
    design does not tell apart, in words.
    ``planned_step`` is the next step of the table row of the verdict, ``flag_steps`` the
    ``(flag, step, why)`` of each flag the verdict carries that changes a paper into another
    step, strongest first, ``failed`` the ``(kind, step, why)`` of each requirement of an earlier
    stage that failed. ``premise`` names the main design in a conditional answer, ``experiment_id``
    its program, ``exposure`` the exposure columns the question names; a comparison may carry its
    own ``premise`` and ``experiment_id``. ``main_covariates`` is the adjustment set of the main
    program, each comparison's ``covariates`` its own, and ``orders`` the order (``before``,
    ``concurrent``, ``after``) a confirmed or standing premise states for a column. ``estimate``
    (its ``ci_low`` and ``ci_high``) and ``sesoi`` place the leading answer's interval against
    the margin in the reason's words; a comparison may carry its own ``estimate``. ``margin`` is
    False when the plan states no smallest effect that matters, and ``diagram`` False for a causal
    claim whose diagram is missing or does not hold. ``all_rows`` is True when the researcher chose
    every row with no confirmation part: a ``supported`` verdict is then the claim ``exploratory``
    (code ``exploratory_all``), consistent with the hypothesis and not confirmed; every other
    verdict keeps its own value. ``weak`` is ``weak_confirmation``'s reason (the researcher looked
    at the data before the lock, or the confirmation power is under ``POWER_FLOOR``): a
    ``supported`` verdict is then also the claim ``exploratory`` (code ``weak_confirmation``).
    ``lowered`` holds the ``(code, reason)`` of each warning on this hypothesis that lowers its
    claim (a robustness fork that the sensitivity evidence does not carry, a negative control
    associated with the exposure, a comparison set that places the effect elsewhere): a
    ``supported`` verdict is then also the claim ``exploratory`` with those codes first, unless a
    weak confirmation already says so. The statistical verdict is never changed.

    Before row 4, the lead: every locked answer whose set is given is held against the orders
    the records state (``misfits``). When a computed comparison contradicts fewer of them than
    the main program, the main program's answer is not the claim: among the comparisons that fit
    best, the one closest to the planned set leads (``led_by``), the others that fit as well are
    its comparisons, and the rows below read its verdict. A number is never the claim while a
    locked answer on stronger grounds places the effect elsewhere.

    The value, read top-down, the first row that holds:

    1. Layer 1 is ``blind_end`` or ``control_failed``: ``invalid`` with that code.
    2. Layer 1 is ``not_computed``: ``inconclusive:not_computed``.
    3. The second computation did not run, or gave another number: ``inconclusive:not_computed``.
    4. A comparison that moves an open column places the effect elsewhere against the margin:
       ``conditional:timing``. The locked answers disagree, so no single verdict stands: the
       claim carries the main answer and each such comparison's, each under its premise, and the
       question that selects between them, which the researcher owns (``conditional``). Only an
       open column does this: an order a researcher confirmed, or an agent's that stands on
       evidence code checked (``logos_engine.decisions.grounded``), rules the other order out
       and is the plan's premise; an agent's reason alone leaves the order proposed, and so open.
       When every comparison that moves an open column places the effect where the main answer
       does, the claim holds under each open order: it keeps the main verdict, names those orders
       (``open_premises``) and says that they bound the size and not the claim. The answers were
       all locked before the unseal, so requiring them to agree adds no test.
    5. ``supported``: ``supported``, with the flags that bear on the claim, ``not_fresh`` and
       ``rivals_open``. Two notes lie on it and never block: with no margin it keeps its value
       with ``no_margin``, a claim about the direction whose practical size is not assessed; a
       causal claim with no diagram that holds keeps ``supported`` with ``no_diagram`` and goes
       no further than an association.
    6. ``trivial``: ``unsupported:trivial``; the effect lies inside the margin that matters,
       whatever direction the claim predicts.
    7. ``contradicted`` or ``equivalent``: ``unsupported``.
    8. ``inconclusive``: ``inconclusive``.

    The ceilings of row 5 hold both ways. An ``unsupported`` value (rows 6 and 7) read on every
    row with no part held back, with a weak confirmation or with a claim seen on these rows
    before carries the same code, and its reason says that it is an exploratory reading, not a
    confirmed refutation; the value stays ``unsupported``, because a verdict that found the
    effect on the other side is not turned into a claim that the effect is there. With no margin
    it carries ``no_margin``, as row 5 does.

    The reason places the interval against the margin from the numbers (``place_words``), not
    from the verdict word's reading, so a word and an interval never say two things.

    A requirement of an earlier stage that failed changes the next step (``failed``), not the
    value: it is not a condition of this computation.

    From row 5 on, the same for every verdict: the claim keeps its verdict and names each
    standing premise of its comparisons (``assumes``), saying that an agent stated it and nobody
    confirmed it; a comparison that takes a standing premise away and reads otherwise is named
    beside it and bears on the claim (``adjustment_flips``). A ``deviated`` program also carries
    ``deviated``.

    The next step is one decision and names what is missing: a conditional claim goes to
    ``confirm_order``, since an order and no data are missing; else a paper step changes to the
    step of the first flag, else to that of the first failed requirement; else the table's step
    stands. ``next_step_note`` says why when the step is not the table's."""
    premises = premises or {}
    state = (status or {}).get("state") or (
        "not_computed" if verdict == "not_computed" else "computed"
    )
    found: dict[str, Any] = {"assumes": []}

    def done(value: str, codes: list[str], reason: str, step: str = "", note: str = "") -> dict:
        step = step or _step(planned_step, flag_steps, failed)
        note = note or _step_note(planned_step, step, flag_steps, failed)
        return {
            **found,
            "value": value,
            "codes": codes,
            "reason": reason,
            "rule_id": RULE_ID,
            "next_step": step,
            **({"next_step_note": note} if note else {}),
        }

    if state in ("blind_end", "control_failed"):
        return done("invalid", [state], f"{state}: {(status or {}).get('reason')}")
    if state == "not_computed":
        return done(
            "inconclusive",
            ["not_computed"],
            f"no estimate ({(status or {}).get('code')}): {(status or {}).get('reason')}; a "
            "program that did not compute neither supports nor refutes the claim",
        )
    if unproven is not None:
        return done("inconclusive", ["not_computed"], f"computed once: {unproven}")
    if differs is not None:
        return done("inconclusive", ["not_computed"], f"the two computations differ: {differs}")
    led = _lead(verdict, comparisons, premises, orders or {}, main_covariates)
    led_words = ""
    if led is not None:
        lead, comparisons, against = led
        if lead.get("second_path") != AGREED:
            # The rule of two computations holds for the answer that leads, not only for the
            # main program: a comparison computed once allows no claim.
            found["led_by"] = lead.get("experiment_id")
            return done(
                "inconclusive",
                ["not_computed"],
                f"computed once: the locked answer {lead.get('experiment_id')} leads, since its "
                "set follows the stated orders, and it has no second computation that agrees",
            )
        main_verdict = verdict
        verdict, estimate = lead["verdict"], lead.get("estimate")
        premise = lead.get("premise") or premise
        experiment_id = lead.get("experiment_id")
        found["led_by"] = experiment_id
        led_words = (
            f"the planned set contradicts the order the records state for {_names(against)}, "
            f"and the locked answer {experiment_id}, whose set follows those orders, leads: it "
            f"reads {verdict}, where the planned set reads {main_verdict}"
        )
    value = claim_value(verdict)
    moving = _moves(verdict, comparisons)
    open_ = list(
        dict.fromkeys(
            c for m in moving for c in m.get("columns") or [] if _premise(premises, c) == OPEN
        )
    )
    if open_:
        exposures = " or ".join(exposure) or "the exposure"
        verb = "was" if len(open_) == 1 else "were"
        question = f"Was {_names(open_)} recorded before {exposures}?"
        answers = [
            {
                "premise": premise,
                "experiment_id": experiment_id,
                "verdict": verdict,
                "claim": value,
            },
            *(
                {
                    "premise": m.get("premise")
                    or f"{_names(m.get('columns') or [])} moved into or out of the planned set",
                    "experiment_id": m.get("experiment_id"),
                    "verdict": m["verdict"],
                    "claim": claim_value(m["verdict"]),
                }
                for m in moving
                if any(_premise(premises, c) == OPEN for c in m.get("columns") or [])
            ),
        ]
        said = "; ".join(f"{a['premise']}: {a['verdict']} ({a['claim']})" for a in answers)
        reason = (f"{led_words}; " if led_words else "") + (
            f"the answers locked before the unseal disagree, and what separates them is when "
            f"{_names(open_)} {verb} recorded, an order no record in force rules either way; the "
            f"answers are, {said}; no single verdict stands above them, and the researcher's "
            f'answer to "{question}" selects between them'
        )
        found["conditional"] = {
            "answers": answers,
            "question": question,
            "columns": open_,
            "owner": "researcher",
        }
        return done(
            CONDITIONAL,
            ["timing"],
            reason,
            CONFIRM_ORDER,
            f"changed from the locked plan ({planned_step or 'its step'} to {CONFIRM_ORDER}): no "
            f"data are missing, an order is: the researcher confirming when {_names(open_)} "
            f"{verb} recorded selects the locked answer",
        )
    standing = [
        c
        for c in dict.fromkeys(c for m in comparisons for c in m.get("columns") or [])
        if _premise(premises, c) == STANDING
    ]
    flipped = [
        c
        for c in dict.fromkeys(c for m in moving for c in m.get("columns") or [])
        if _premise(premises, c) == STANDING
    ]
    if verdict == "supported":
        codes = list(graded)
        parts = ["the verdict is supported"]
        if codes:
            parts.append(f"the flags {', '.join(codes)} bear on the claim")
        if not_fresh:
            codes.append("not_fresh")
            parts.append(
                "earlier runs already unsealed this claim on these rows, so this is a second look "
                "at seen rows: the data agree with the claim, but this run is not a new test of it"
            )
        if open_rivals:
            codes.append("rivals_open")
            parts.append(
                "the design does not tell these rival explanations apart, so the claim does not "
                f"go beyond an association; open: {'; '.join(open_rivals)}"
            )
        if not diagram:
            codes.append(NO_DIAGRAM)
            parts.append(
                "the causal diagram is missing or does not hold, so the claim does not go beyond "
                "an association"
            )
        if all_rows:
            value = EXPLORATORY
            codes.insert(0, EXPLORATORY_ALL)
            parts[0] = (
                "exploratory: consistent with the hypothesis on all rows, not confirmed; no part "
                "was held back to test it"
                + (f": {words}" if (words := place_words(estimate, sesoi)) else "")
            )
        elif weak:
            value = EXPLORATORY
            codes.insert(0, WEAK_CONFIRMATION)
            parts[0] = (
                f"exploratory: consistent with the hypothesis, not confirmed; {weak[:1].lower()}"
                f"{weak[1:]}" + (f": {words}" if (words := place_words(estimate, sesoi)) else "")
            )
        elif lowered:
            value = EXPLORATORY
            first = list(dict.fromkeys(code for code, _ in lowered))
            codes[:] = [*first, *(c for c in codes if c not in first)]
            parts[0] = (
                "exploratory: consistent with the hypothesis, not confirmed; "
                + "; ".join(why for _, why in lowered)
                + (f": {words}" if (words := place_words(estimate, sesoi)) else "")
            )
        if not margin:
            codes.append(NO_MARGIN)
            parts.append(SIZE_NOT_ASSESSED)
            if not (all_rows or weak or lowered) and (words := place_words(estimate, None)):
                parts.append(words)
    elif verdict == "trivial":
        codes = ["trivial"]
        parts = [
            f"the verdict is trivial: {place_words(estimate, sesoi) or VERDICT_READING['trivial']}"
            "; the effect that matters is smaller than the margin, so the claim of one is not "
            "supported"
        ]
    else:
        codes = [] if value == "unsupported" else [verdict]
        parts = [
            f"the verdict is {verdict}: {place_words(estimate, sesoi) or VERDICT_READING[verdict]}"
        ]
    if value == "unsupported":
        held_back = _held_back(all_rows, weak, not_fresh)
        codes += [code for code, _ in held_back]
        if held_back:
            parts.append(
                "an exploratory reading, not a confirmed refutation: "
                + "; ".join(why for _, why in held_back)
            )
        if not margin:
            codes.append(NO_MARGIN)
            parts.append(SIZE_NOT_ASSESSED)
    if (flipped or led_words) and FLIPS not in codes:
        codes.append(FLIPS)
    if led_words:
        parts.insert(0, led_words)
        standing = list(
            dict.fromkeys([*standing, *(c for c in against if premises.get(c) == STANDING)])
        )
    held_open = list(
        dict.fromkeys(
            c for m in comparisons for c in m.get("columns") or [] if _premise(premises, c) == OPEN
        )
    )
    if held_open:
        found["open_premises"] = held_open
        unknown = [
            _names(m.get("columns") or [])
            for m in comparisons
            if m["verdict"] == "not_computed"
            and any(_premise(premises, c) == OPEN for c in m.get("columns") or [])
        ]
        # an agreement of the locked answers under the open orders is no news; a disagreement is
        # the conditional claim above, and an answer never computed is a limit to say
        if unknown:
            parts.append(
                f"the answer with {'; '.join(unknown)} moved was not computed, so the claim is "
                "not shown to hold under it"
            )
    if standing:
        found["assumes"] = standing
        beside = [
            f"with {_names(m.get('columns') or [])} moved it reads {m['verdict']}"
            for m in moving
            if any(c in flipped for c in m.get("columns") or [])
        ]
        parts.append(
            f"under the order of {_names(standing)} before the exposure, stated by an agent with a "
            "reason and not confirmed"
            + (f"; {'; '.join(beside)}, which bears on the claim" if beside else "")
        )
    if state == "deviated":
        codes.append("deviated")
        parts.append(f"a deviation names the program: {(status or {}).get('reason')}")
    return done(value, codes, "; ".join(parts))


#: The flag a disagreement under a standing premise carries: a limit that bears on the claim.
FLIPS = "adjustment_flips"


def _held_back(all_rows: bool, weak: str | None, not_fresh: bool) -> list[tuple[str, str]]:
    """The ceilings that keep a claim from being a confirmed one, each as its code and its reason:
    every row used with no part held back, a confirmation that cannot carry the claim, and rows
    the claim was seen on before."""
    found: list[tuple[str, str]] = []
    if all_rows:
        found.append((EXPLORATORY_ALL, "no part was held back to test it"))
    if weak:
        found.append((WEAK_CONFIRMATION, weak[:1].lower() + weak[1:]))
    if not_fresh:
        found.append(
            (
                "not_fresh",
                "earlier runs already unsealed this claim on these rows, so this is a second "
                "look at seen rows",
            )
        )
    return found


def _lead(
    verdict: str,
    comparisons: Sequence[Mapping[str, Any]],
    premises: Mapping[str, str],
    orders: Mapping[str, str],
    main_covariates: Sequence[str],
) -> tuple[Mapping[str, Any], list[Mapping[str, Any]], list[str]] | None:
    """The locked answer that leads instead of the main program, the comparisons that fit the
    stated orders as well as it does, and the columns whose stated order the main program's set
    contradicts; None when the main program fits the orders at least as well as every computed
    comparison whose set is known (``misfits``)."""
    named = list(dict.fromkeys(c for m in comparisons for c in m.get("columns") or []))
    fitted = [
        (misfits(m["covariates"], named, premises, orders), m)
        for m in comparisons
        if m["verdict"] != "not_computed" and m.get("covariates") is not None
    ]
    main_fit = misfits(main_covariates, named, premises, orders)
    best = min((f for f, _ in fitted), default=None)
    if best is None or not best < main_fit:
        return None
    defensible = [m for f, m in fitted if f == best]
    main = set(main_covariates)
    lead = min(defensible, key=lambda m: len(set(m["covariates"]) ^ main))
    against = [
        c
        for c in named
        if premises.get(c) in _WEIGHT
        and orders.get(c) in SIDE_OF_ORDER
        and (SIDE_OF_ORDER[orders[c]] == "in") != (c in main)
    ]
    return lead, [m for m in defensible if m is not lead], against


VERDICT_READING = {
    "contradicted": "the effect lies beyond the margin on the other side than predicted",
    "equivalent": "the effect lies inside the margin, so the predicted effect is not there",
    "trivial": "the effect differs from zero but stays inside the margin",
    "size_ruled_out": "the data rule out an effect as large as the margin on the predicted side",
    "inconclusive": "the data do not settle where the effect lies against the margin",
}


def _step(
    planned: str,
    flag_steps: Sequence[tuple[str, str, str]],
    failed: Sequence[tuple[str, str, str]],
) -> str:
    if planned != WRITE_PAPER:
        return planned
    if flag_steps:
        return flag_steps[0][1]
    if failed:
        return failed[0][1]
    return planned


def _step_note(
    planned: str,
    step: str,
    flag_steps: Sequence[tuple[str, str, str]],
    failed: Sequence[tuple[str, str, str]],
) -> str:
    if step == planned:
        return ""
    if flag_steps:
        flag, _, why = flag_steps[0]
        return (
            f"changed from the locked plan ({planned} to {step}): the flag {flag} was raised, {why}"
        )
    kinds = ", ".join(kind for kind, _, _ in failed)
    return (
        f"changed from the locked plan ({planned} to {step}): the failed requirement {kinds} "
        "means the claim rests on a requirement of an earlier stage that was not met, and "
        f"{failed[0][2]}"
    )


def claim_value(verdict: str) -> str:
    """The value of the claim a computed verdict allows when every validity condition holds and
    two computations agree: ``supported`` for supported; ``unsupported`` for contradicted,
    equivalent, trivial and size_ruled_out, each of which places the effect that matters outside
    the predicted side of the margin; ``inconclusive`` for inconclusive. The same verdict gives the
    same value whatever direction the claim predicts."""
    if verdict == "supported":
        return "supported"
    if verdict in ("contradicted", "equivalent", "trivial", "size_ruled_out"):
        return "unsupported"
    if verdict == "inconclusive":
        return "inconclusive"
    raise ValueError(f"a computed program has no verdict {verdict!r}")
