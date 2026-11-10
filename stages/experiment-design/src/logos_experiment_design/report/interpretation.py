"""The interpretation table: what each outcome of the test means, fixed before the data."""

import re
from typing import Any

from logos_contract.handoff import NextStepKind

VERDICTS = ("supported", "trivial", "contradicted", "equivalent", "inconclusive", "not_computed")

_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_REF = re.compile(r"\{\{ref:[^}]*\}\}")
_NEXT_STEPS = {step.value for step in NextStepKind}

_NEXT_STEP = {
    "supported": NextStepKind.write_paper,
    "trivial": NextStepKind.write_paper,
    "contradicted": NextStepKind.write_paper,
    "equivalent": NextStepKind.write_paper,
    "inconclusive": NextStepKind.collect_more_data,
    "not_computed": NextStepKind.revise_plan,
}


#: Closes the statement of the inconclusive row, which also holds for a result that the other
#: adjustment sets of the plan do not bear out (the execution stage applies the limit).
LIMIT_SENTENCE = (
    " This verdict also holds when a supported, equivalent or trivial result is not borne out by "
    "the other adjustment sets of the plan; the reason then names each set."
)


def _ref(hid: str, field: str) -> str:
    return "{{ref:" + f"{hid}.{field}" + "}}"


def _equivalence_rows(
    hid: str, lead: str, exploratory: bool, margin_kind: str, thing: str
) -> list[dict[str, Any]]:
    """The table of a hypothesis that predicts no effect beyond the SESOI (direction "≈ 0"). The
    six verdicts keep their names: ``supported`` is equivalence, ``contradicted`` is an effect
    beyond the margin, ``trivial`` and ``equivalent`` have no separate meaning. Equivalence is the
    p value of the two one-sided tests, Holm-adjusted over the family, below alpha; the interval
    of level 1 - 2 alpha is the one those tests use at alpha, and it is the one the rows print."""
    estimate, interval, sesoi = _ref(hid, "estimate"), _ref(hid, "interval90"), _ref(hid, "sesoi")
    never = {"never": True}
    return [
        {
            "verdict": "supported",
            "condition": {"tost_p_below_adjusted_alpha": True},
            "statement": (
                f"{lead}The data support the hypothesis: the estimate is {estimate} with "
                f"equivalence interval {interval}, and the equivalence test, adjusted for the "
                f"family, shows the {thing} inside the margin of {sesoi} around zero, so the "
                "estimate is within the margin the plan set. "
                "This is an association not adjusted for unmeasured causes, not proof of no "
                f"effect.{margin_kind}"
            ),
            "next_step": (NextStepKind.replicate if exploratory else _NEXT_STEP["supported"]).value,
        },
        {
            "verdict": "trivial",
            "condition": never,
            "statement": (
                f"{lead}This verdict does not apply: the hypothesis predicts no effect beyond the "
                "margin, so a small effect inside the margin is the supported case."
            ),
            "next_step": _NEXT_STEP["trivial"].value,
        },
        {
            "verdict": "contradicted",
            "condition": {"equivalence_interval_outside_sesoi": True},
            "statement": (
                f"{lead}The data contradict the hypothesis: the estimate is {estimate} with "
                f"equivalence interval {interval}, and the whole interval lies outside the margin "
                f"of {sesoi} "
                f"around zero, so the {thing} is beyond the margin."
            ),
            "next_step": _NEXT_STEP["contradicted"].value,
        },
        {
            "verdict": "equivalent",
            "condition": never,
            "statement": (
                f"{lead}This verdict does not apply: equivalence is the supported verdict of a "
                "hypothesis that predicts no effect beyond the margin."
            ),
            "next_step": _NEXT_STEP["equivalent"].value,
        },
        {
            "verdict": "inconclusive",
            "condition": {"otherwise": True},
            "statement": (
                f"{lead}The data do not settle the question: the estimate is {estimate} with "
                f"equivalence interval {interval}, and the interval is neither inside nor outside "
                "the margin "
                f"of {sesoi} around zero.{LIMIT_SENTENCE}"
            ),
            "next_step": _NEXT_STEP["inconclusive"].value,
        },
        _not_computed(lead),
    ]


def _not_computed(lead: str) -> dict[str, Any]:
    return {
        "verdict": "not_computed",
        "condition": {"estimate_available": False},
        "statement": (
            f"{lead}No estimate exists: the program and its declared fallbacks gave no "
            "result, so the plan must be revised before the question can be answered."
        ),
        "next_step": _NEXT_STEP["not_computed"].value,
    }


def interpretation(
    hid: str, rule: dict[str, Any], label: str, emulation_held: bool = True
) -> list[dict[str, Any]]:
    """One row per verdict. Statements name values only through ``{{ref:...}}`` placeholders. When
    the target trial emulation does not hold, the rows say association where they would say effect
    and a verdict that favours the hypothesis states that the estimate is an adjusted
    association."""
    thing = "effect" if emulation_held else "association"
    adjusted = (
        ""
        if emulation_held
        else " This is an adjusted association, not the effect a randomised trial would give."
    )
    estimate, interval = _ref(hid, "estimate"), _ref(hid, "interval")
    interval90 = _ref(hid, "interval90")
    sesoi, p_value = _ref(hid, "sesoi"), _ref(hid, "p_value")
    direction = rule.get("direction", "> 0")
    exploratory = label == "exploratory"
    lead = "This result is exploratory. " if exploratory else ""
    margin_kind = (
        " The margin is a generic convention for a small effect, not a value from the field."
        if rule.get("sesoi_source_kind") == "convention"
        else ""
    )
    if direction == "≈ 0":
        return _equivalence_rows(hid, lead, exploratory, margin_kind, thing)
    predicted = {"> 0": "positive", "< 0": "negative"}.get(direction, "either")
    opposite = {"positive": "negative", "negative": "positive"}.get(predicted)

    supported_step = NextStepKind.replicate if exploratory else _NEXT_STEP["supported"]
    sign_clause = (
        f"the sign is {predicted} as predicted"
        if opposite
        else "the hypothesis predicts a difference of either sign"
    )
    rows: list[dict[str, Any]] = [
        {
            "verdict": "supported",
            "condition": {
                "p_below_adjusted_alpha": True,
                "sign": "predicted",
                "tost_p_below_adjusted_alpha": False,
            },
            "statement": (
                f"{lead}The data support the hypothesis: the estimate is {estimate} with interval "
                f"{interval}, the p value is {p_value}, below the adjusted level, {sign_clause}, "
                f"and the equivalence test does not show the {thing} inside the margin of {sesoi} "
                f"around zero.{adjusted}"
            ),
            "next_step": supported_step.value,
        },
        {
            "verdict": "trivial",
            "condition": {"p_below_adjusted_alpha": True, "tost_p_below_adjusted_alpha": True},
            "statement": (
                f"{lead}The estimate is {estimate} with interval {interval}. It differs from "
                f"zero, but the equivalence test, adjusted for the family, shows the {thing} "
                f"inside the margin of {sesoi} around zero (equivalence interval {interval90}), "
                f"so the difference is smaller than the margin the plan set.{adjusted}{margin_kind}"
            ),
            "next_step": _NEXT_STEP["trivial"].value,
        },
    ]
    if opposite is None:
        contradicted: dict[str, Any] = {
            "verdict": "contradicted",
            "condition": {"never": True},
            "statement": (
                f"{lead}This verdict does not apply: the hypothesis predicts a difference of "
                "either sign, so no sign can contradict it."
            ),
        }
    else:
        contradicted = {
            "verdict": "contradicted",
            "condition": {"p_below_adjusted_alpha": True, "sign": "opposite"},
            "statement": (
                f"{lead}The data contradict the hypothesis: the estimate is {estimate} with "
                f"interval {interval}, the p value is {p_value}, below the adjusted level, and the "
                f"sign is {opposite} while the hypothesis predicted a {predicted} sign.{adjusted}"
            ),
        }
    contradicted["next_step"] = _NEXT_STEP["contradicted"].value
    rows.append(contradicted)
    rows += [
        {
            "verdict": "equivalent",
            "condition": {
                "p_below_adjusted_alpha": False,
                "tost_p_below_adjusted_alpha": True,
            },
            "statement": (
                f"{lead}The estimate lies within the margin the plan set: the p value is "
                f"{p_value}, not below the adjusted level, and the equivalence test, adjusted "
                f"for the family, shows the {thing} inside the margin of {sesoi} around zero "
                f"(estimate {estimate}, equivalence interval {interval90}). This is an "
                "association not adjusted for unmeasured "
                f"causes, not proof of no effect.{margin_kind}"
            ),
            "next_step": _NEXT_STEP["equivalent"].value,
        },
        {
            "verdict": "inconclusive",
            "condition": {"otherwise": True},
            "statement": (
                f"{lead}The data do not settle the question: the estimate is {estimate} with "
                f"interval {interval} and the p value is {p_value}, and none of the other "
                f"verdicts holds.{LIMIT_SENTENCE}"
            ),
            "next_step": _NEXT_STEP["inconclusive"].value,
        },
        _not_computed(lead),
    ]
    return rows


def interpretation_problems(rows: list[dict[str, Any]], hid: str) -> list[str]:
    problems: list[str] = []
    seen = [row.get("verdict") for row in rows]
    for verdict in VERDICTS:
        count = seen.count(verdict)
        if count != 1:
            problems.append(f"{hid}: verdict {verdict} appears {count} times, it must appear once")
    for row in rows:
        verdict = row.get("verdict")
        if verdict not in VERDICTS:
            problems.append(f"{hid}: unknown verdict {verdict}")
        statement = str(row.get("statement", ""))
        if not statement.strip():
            problems.append(f"{hid}: the statement of {verdict} is empty")
        numbers = _NUMBER.findall(_REF.sub(" ", statement))
        if numbers:
            problems.append(
                f"{hid}: the statement of {verdict} has number {numbers[0]} outside a placeholder"
            )
        if row.get("next_step") not in _NEXT_STEPS:
            problems.append(f"{hid}: the next step of {verdict} is not a valid next step")
        if not isinstance(row.get("condition"), dict) or not row.get("condition"):
            problems.append(f"{hid}: the condition of {verdict} is missing")
    return problems
