"""The evidence grade of a verdict: the limits that bear on its claim, kept apart from the notes
that do not, and the letter the wire carries, read from the computation and those limits by one
mapping (``LETTERS``). No weakness costs a point and none is added to another."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from logos_analysis.registry.core import CI_LEVEL

from logos_execution.report.claims import FailedMust
from logos_execution.report.flags import FLAGS

#: The rule id the evidence records carry for this grade.
GRADE_RULE = "grade/8"
#: The one mapping from the dimensions to the letter that ``EvidenceRecord.grade`` and the
#: bundle's ``grade`` keep for the wire, read top-down: the first row whose computation state
#: and bearing (whether any limit bears on the claim; None for either) hold.
LETTERS: tuple[tuple[str, tuple[str, ...], bool | None], ...] = (
    ("D", ("not computed", "differs"), None),
    ("C", ("computed once",), None),
    ("B", ("agreed",), True),
    ("A", ("agreed",), False),
)
#: The rank of each letter, which the bundle's ``grade`` keeps under its old key ``points``.
RANK = {"A": 4, "B": 3, "C": 2, "D": 0}


def letter(computation: str, bearing: bool) -> str:
    """The letter of ``LETTERS`` for a computation state and whether a limit bears on the claim."""
    return next(
        found
        for found, states, bears in LETTERS
        if computation in states and bears in (None, bearing)
    )


#: The limit a computation that is not two agreeing ones states, by its state.
_UNCONFIRMED = {
    "not computed": "not computed: no estimate exists",
    "differs": "the two computations differ",
    "computed once": "computed once: the second, independent computation did not run",
}


#: The codes of a claim assessment (``logos_analysis.verdict.judge_claim``) that keep a claim below
#: a confirmed effect, each with the limit it puts on the grade. The other codes are a flag (a
#: limit of the grade already), the computation or the verdict itself.
CLAIM_LIMITS = {
    "rivals_open": "a rival explanation the design does not tell apart is open: the claim goes "
    "no further than an association",
    "no_diagram": "the causal diagram is missing or does not hold: the claim goes no further "
    "than an association",
    "no_margin": "no smallest effect that matters was stated: the estimate has an interval and "
    "no verdict of supported",
    "not_fresh": "earlier runs already unsealed this claim on these rows: this run is a second "
    "look, not a new test",
    "weak_confirmation": "the confirmation is weak: the claim is exploratory, not confirmed",
    "exploratory_all": "no part of the rows was held back to test the claim: it is exploratory, "
    "not confirmed",
}

#: Said once among the notes of a grade on observational data; it bears on no claim alone.
OBSERVATIONAL_NOTE = "observational data: the exposure was not assigned by the researcher"


UNCONFIRMED_LABEL_REASON = (
    "unconfirmed timing label: the adjustment variables are not confirmed as measured before "
    "the exposure; adding the unconfirmed columns changes the verdict"
)
#: The same label when no fork shows a different verdict: an assumption, a note on the grade.
UNCONFIRMED_LABEL_NOTE = (
    "unconfirmed timing label: the adjustment variables are not confirmed as measured before "
    "the exposure; adding the unconfirmed columns does not change the verdict"
)


ROBUST = "robust"
FRAGILE = "fragile"
NOT_ASSESSED = "not_assessed"
#: The claim whose grade an identification that is fragile lowers; an unmeasured confounder does
#: not make an association false, and a prediction has no exposure to confound.
_IDENTIFIED_CLAIM = "causal"


def _percent(share: float) -> str:
    """A share as a percentage with three significant digits."""
    return f"{100 * share:.3g}%"


def _not_assessed(reason: str) -> dict[str, Any]:
    return {"status": NOT_ASSESSED, "reason": f"not assessed: {reason}"}


def identification(
    block: Mapping[str, Any] | None,
    estimate: Mapping[str, Any] | None = None,
    se_method: str | None = None,
) -> dict[str, Any]:
    """Whether an unmeasured confounder as strong as the strongest measured covariate could
    remove the main effect, read from the sensitivity block of the verdict.

    Cinelli and Hazlett (2020): a confounder whose partial R2 with the exposure and with the
    outcome are both below the robustness value RV_q,alpha (q = 1) cannot bring the estimate to
    insignificance at alpha. The benchmark is each measured covariate's bound (kd = ky = 1); the
    strongest is the one with the largest of its two partial R2. ``robust`` when the robustness
    value is larger than that bound, ``fragile`` when it is not, ``not_assessed`` when the block
    gives no robustness value, no covariate bound, or a classical interval that already holds zero.

    The robustness value is derived from the classical least-squares t (sensemakr), while the
    estimate of a linear regression carries an HC3 interval; ``estimate`` and ``se_method`` let the
    reason say which standard error each reads and, when they disagree about zero, say that."""
    if not block or block.get("status") != "computed":
        return _not_assessed("the sensitivity block of the result was not computed")
    robustness = block.get("robustness") or {}
    if robustness.get("status") != "computed":
        reason = robustness.get("reason") or "no robustness value was recorded"
        return _not_assessed(f"the robustness value was not computed ({reason})")
    rv = robustness["rv_qa"]
    hc3 = se_method == "hc3"
    basis = (
        " The robustness value is computed on the classical least-squares fit, as in sensemakr, "
        "while the interval of the estimate uses HC3 standard errors."
        if hc3
        else ""
    )
    if not rv > 0:
        low, high = (estimate or {}).get("ci_low"), (estimate or {}).get("ci_high")
        if hc3 and low is not None and high is not None and (low > 0 or high < 0):
            return _not_assessed(
                "on the classical least-squares fit the interval holds zero (t "
                f"{robustness['t']:.3g}), robustness value 0; the interval of the estimate, with "
                "HC3 standard errors, does not hold zero"
            )
        return _not_assessed(
            "the interval of the classical least-squares fit holds zero"
            + (f".{basis}" if hc3 else "")
        )
    bounds = [b for b in robustness.get("bounds") or [] if "gap" not in b]
    if not bounds:
        return _not_assessed("no measured covariate gives a benchmark bound")
    strongest = max(bounds, key=lambda b: max(b["r2dz_x"], b["r2yz_dx"]))
    bound = max(strongest["r2dz_x"], strongest["r2yz_dx"])
    name = strongest["covariate"]
    exposure, outcome = _percent(strongest["r2dz_x"]), _percent(strongest["r2yz_dx"])
    status = ROBUST if rv > bound else FRAGILE
    reason = (
        f"{status}: robustness value {rv:.3g} ({_percent(rv)} of the remaining variance of both "
        f"the exposure and the outcome); the strongest adjusted column, {name}, has partial R2 "
        f"{exposure} with the exposure and {outcome} with the outcome"
    ) + basis
    low, high = (estimate or {}).get("ci_low"), (estimate or {}).get("ci_high")
    if hc3 and low is not None and high is not None and low <= 0 <= high:
        reason += (
            " On the classical fit the effect differs from zero, but the interval of the "
            "estimate with HC3 standard errors holds zero: the two disagree."
        )
    return {
        "status": status,
        "reason": reason,
        "covariate": name,
        "robustness_value": rv,
        "benchmark_r2": bound,
    }


def identification_reason(found: Mapping[str, Any] | None, claim_type: str) -> str | None:
    """The limit a fragile identification sets on a causal claim; None for any other claim or
    identification."""
    if claim_type != _IDENTIFIED_CLAIM or not found or found.get("status") != FRAGILE:
        return None
    return (
        f"fragile identification: robustness value {found['robustness_value']:.3g}, not larger "
        f"than the partial R2 bound {found['benchmark_r2']:.3g} of {found['covariate']}"
    )


def imprecision_reason(
    estimate: Mapping[str, Any], sesoi: float, direction: str = ""
) -> str | None:
    """The reason that the interval of the main estimate crosses the margin on the side the
    hypothesis predicts (``sesoi`` for ``>0``, ``-sesoi`` for ``<0``, either for any other
    direction); None when it does not. The margin is printed with its sign."""
    low, high = estimate["ci_low"], estimate["ci_high"]
    margins = {">0": (sesoi,), "<0": (-sesoi,)}.get(direction, (sesoi, -sesoi))
    crossed = next((m for m in margins if low < m < high), None)
    if crossed is None:
        return None
    return (
        f"imprecise: the {CI_LEVEL:.0%} interval [{low:.3g}, {high:.3g}] crosses the margin "
        f"{crossed:+.3g}"
    )


def grade(
    verdict: str,
    computation: str,
    flags: Sequence[str],
    observational: bool,
    exploratory: bool,
    limitations: Sequence[str] = (),
    failed_musts: Sequence[FailedMust] = (),
    notes: Sequence[str] = (),
    flag_reasons: Mapping[str, str] | None = None,
    weaknesses: Sequence[str] = (),
    claim_codes: Sequence[str] = (),
) -> dict[str, Any]:
    """The grade of one verdict: its computation state (``computation_state`` of its result),
    each limit that bears on its claim once (``bearing``, by kind, and their texts as
    ``reasons``), the notes that bear on none, and the letter ``letter`` reads from the
    computation and whether any limit bears. Nothing is counted: two limits weigh what one does.

    A limit bears on the claim when it changes what the number can claim against what the data
    could have given: a program that is not a main program of the plan (``exploratory``: a fork
    or a validation); a flag whose row in ``FLAGS`` has points (``fallback_used`` and
    ``adjustment_dependent`` have none), or one the table does not hold, with ``flag_reasons``
    in place of the standard reason; a recorded limitation of the missing-data sensitivity
    analysis; a failed requirement of an earlier stage (listed again under ``failed_musts``); and
    each of ``weaknesses`` (imprecision against the margin, an unconfirmed timing label whose
    fork reaches another verdict, a fragile identification of a causal claim); and each of
    ``claim_codes`` that ``CLAIM_LIMITS`` holds, the codes of the claim assessment that keep the
    claim below a supported effect (kind ``claim``: the finding states them from the codes, not
    from the grade). Observational data
    is a fact of every claim of the table: it is the first note. A limit of the data that fails
    no requirement is a note. A verdict that is not computed has no computation."""
    if verdict == "not_computed":
        computation = "not computed"
    bearing: list[tuple[str, str]] = []
    if computation in _UNCONFIRMED:
        bearing.append(("computation", _UNCONFIRMED[computation]))
    if observational:
        notes = [OBSERVATIONAL_NOTE, *notes]
    if exploratory:
        bearing.append(("role", "exploratory: not a confirmatory test"))
    for flag in flags:
        entry = FLAGS.get(flag)
        if entry is not None and entry.points == 0:
            continue
        standard = entry.reason if entry is not None and entry.reason else f"flag raised: {flag}"
        bearing.append(("flag", (flag_reasons or {}).get(flag) or standard))
    for limitation in limitations:
        bearing.append(("limitation", f"missing-data sensitivity: {limitation}"))
    for must in failed_musts:
        bearing.append(
            ("must", f"required step not met ({must.kind}, {must.source}): {must.reason}")
        )
    for weakness in weaknesses:
        bearing.append(("weakness", weakness))
    for code in claim_codes:
        if code in CLAIM_LIMITS:
            bearing.append(("claim", CLAIM_LIMITS[code]))
    found = letter(computation, bool(bearing))
    result: dict[str, Any] = {
        "grade": found,
        "points": RANK[found],
        "rule": GRADE_RULE,
        "computation": computation,
        "reasons": [text for _, text in bearing],
        "bearing": [{"kind": kind, "text": text} for kind, text in bearing],
    }
    if notes:
        result["notes"] = list(notes)
    if failed_musts:
        result["failed_musts"] = [must.as_dict() for must in failed_musts]
    return result
