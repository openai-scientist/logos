"""The interpretation table: what each outcome of the test means, fixed before the data."""

import re
from typing import Any

from logos_contract.handoff import NextStepKind

_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_REF = re.compile(r"\{\{ref:[^}]*\}\}")

_NEXT_STEP = {
    "supported": NextStepKind.write_paper,
    "trivial": NextStepKind.write_paper,
    "contradicted": NextStepKind.write_paper,
    "equivalent": NextStepKind.write_paper,
    "size_ruled_out": NextStepKind.write_paper,
    "inconclusive": NextStepKind.collect_more_data,
    "not_computed": NextStepKind.revise_plan,
}


#: The effect measures that cannot be negative: a hypothesis of a difference has no sign to name.
_NO_SIGN = frozenset({"eta_squared", "epsilon_squared", "cramers_v"})


def _either(rule: dict[str, Any]) -> str:
    """What a hypothesis of a difference with no side predicted says of the sign of its measure."""
    if rule.get("metric") in _NO_SIGN:
        return "the hypothesis predicts a difference, and this measure has no sign"
    return "the hypothesis predicts a difference of either sign"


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
                f"of {sesoi} around zero."
            ),
            "next_step": _NEXT_STEP["inconclusive"].value,
        },
        _not_computed(lead),
    ]


def _no_margin_rows(
    hid: str, lead: str, exploratory: bool, direction: str, adjusted: str, either: str
) -> list[dict[str, Any]]:
    """The table of a hypothesis whose plan sets no smallest effect that matters. The test can
    say a direction and nothing about size, so ``trivial`` and ``equivalent`` never hold, and the
    supported row says that it does not show an effect large enough to matter."""
    if direction == "≈ 0":
        return _no_margin_equivalence_rows(hid, lead)
    estimate, interval, p_value = _ref(hid, "estimate"), _ref(hid, "interval"), _ref(hid, "p_value")
    predicted = {"> 0": "positive", "< 0": "negative"}.get(direction, "either")
    opposite = {"positive": "negative", "negative": "positive"}.get(predicted)
    sign_clause = f"the sign is {predicted} as predicted" if opposite else either
    no_margin = (
        " The plan set no smallest effect that matters, so this says the direction and not "
        "whether the difference is large enough to matter."
    )
    never = {"never": True}
    not_applicable = (
        f"{lead}This verdict does not apply: the plan set no smallest effect that matters, so no "
        "difference can be called smaller than it."
    )
    contradicted: dict[str, Any] = (
        {
            "verdict": "contradicted",
            "condition": {"p_below_adjusted_alpha": True, "sign": "opposite"},
            "statement": (
                f"{lead}The data contradict the hypothesis: the estimate is {estimate} with "
                f"interval {interval}, the p value is {p_value}, below the adjusted level, and "
                f"the sign is {opposite} while the hypothesis predicted a {predicted} sign."
                f"{adjusted}{no_margin}"
            ),
        }
        if opposite
        else {
            "verdict": "contradicted",
            "condition": never,
            "statement": (
                f"{lead}This verdict does not apply: {either}, so no sign can contradict it."
            ),
        }
    )
    contradicted["next_step"] = _NEXT_STEP["contradicted"].value
    return [
        {
            "verdict": "supported",
            "condition": {"p_below_adjusted_alpha": True, "sign": "predicted"},
            "statement": (
                f"{lead}The data support the direction of the hypothesis: the estimate is "
                f"{estimate} with interval {interval}, the p value is {p_value}, below the "
                f"adjusted level, and {sign_clause}.{adjusted}{no_margin}"
            ),
            "next_step": (NextStepKind.replicate if exploratory else _NEXT_STEP["supported"]).value,
        },
        {
            "verdict": "trivial",
            "condition": never,
            "statement": not_applicable,
            "next_step": _NEXT_STEP["trivial"].value,
        },
        contradicted,
        {
            "verdict": "equivalent",
            "condition": never,
            "statement": not_applicable,
            "next_step": _NEXT_STEP["equivalent"].value,
        },
        {
            "verdict": "inconclusive",
            "condition": {"otherwise": True},
            "statement": (
                f"{lead}The data do not settle the question: the estimate is {estimate} with "
                f"interval {interval} and the p value is {p_value}, not below the adjusted "
                f"level.{no_margin}"
            ),
            "next_step": _NEXT_STEP["inconclusive"].value,
        },
        _not_computed(lead),
    ]


def _no_margin_equivalence_rows(hid: str, lead: str) -> list[dict[str, Any]]:
    reason = "The plan set no equivalence margin, so the equivalence hypothesis cannot be tested."
    return [
        *(
            {
                "verdict": verdict,
                "condition": {"never": True},
                "statement": f"{lead}{reason}",
                "next_step": NextStepKind.revise_plan.value,
            }
            for verdict in ("supported", "trivial", "contradicted", "equivalent")
        ),
        {
            "verdict": "inconclusive",
            "condition": {"otherwise": True},
            "statement": (
                f"{lead}{reason} The estimate is {_ref(hid, 'estimate')} with interval "
                f"{_ref(hid, 'interval')}. Set a justified margin before testing on fresh rows."
            ),
            "next_step": NextStepKind.revise_plan.value,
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
    hid: str,
    rule: dict[str, Any],
    label: str,
    emulation_held: bool = True,
    unadjusted: bool = False,
    why: str = "",
) -> list[dict[str, Any]]:
    """One row per verdict. Statements name values only through ``{{ref:...}}`` placeholders.
    ``why`` says, with no digit, why an exploratory label holds for a test planned before the
    confirmation rows were opened; the statement then opens with it instead of the bare label. When
    the target trial emulation does not hold, the rows say association where they would say effect
    and a verdict that favours the hypothesis states that the estimate is an adjusted
    association. When ``unadjusted`` (a claim that is not causal whose family cannot adjust for its
    default covariates), they say association and that it is an unadjusted one."""
    thing = "effect" if emulation_held and not unadjusted else "association"
    adjusted = (
        ""
        if emulation_held
        else " This is an adjusted association, not the effect a randomised trial would give."
    )
    if unadjusted:
        adjusted = (
            " This is an unadjusted association: the estimate is not adjusted for the default "
            "covariates."
        )
    estimate, interval = _ref(hid, "estimate"), _ref(hid, "interval")
    interval90 = _ref(hid, "interval90")
    sesoi, p_value = _ref(hid, "sesoi"), _ref(hid, "p_value")
    direction = rule.get("direction", "> 0")
    exploratory = label == "exploratory"
    lead = (
        (
            f"This test was planned before the confirmation rows were opened, but {why}, so this "
            "one result cannot confirm the claim. "
        )
        if exploratory and why
        else "This result is exploratory. "
        if exploratory
        else ""
    )
    margin_kind = (
        " The margin is a generic convention for a small effect, not a value from the field."
        if rule.get("sesoi_source_kind") == "convention"
        else ""
    )
    if rule.get("sesoi") is None:
        return _no_margin_rows(hid, lead, exploratory, direction, adjusted, _either(rule))
    if direction == "≈ 0":
        return _equivalence_rows(hid, lead, exploratory, margin_kind, thing)
    predicted = {"> 0": "positive", "< 0": "negative"}.get(direction, "either")
    opposite = {"positive": "negative", "negative": "positive"}.get(predicted)

    supported_step = NextStepKind.replicate if exploratory else _NEXT_STEP["supported"]
    sign_clause = f"the sign is {predicted} as predicted" if opposite else _either(rule)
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
            "condition": {
                "p_below_adjusted_alpha": True,
                "sign": "predicted",
                "tost_p_below_adjusted_alpha": True,
            },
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
                f"{lead}This verdict does not apply: {_either(rule)}, so no sign can contradict it."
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
        *(
            []
            if opposite is None
            else [
                {
                    "verdict": "size_ruled_out",
                    "condition": {"predicted_size_ruled_out": True},
                    "statement": (
                        f"{lead}The data rule out the predicted {predicted} {thing} of {sesoi} "
                        f"or more: the equivalence interval {interval90} "
                        f"{'ends below' if predicted == 'positive' else 'starts above minus'} "
                        f"{sesoi}. A smaller {thing}, or one in the other direction, is not "
                        f"ruled out.{adjusted}"
                    ),
                    "next_step": _NEXT_STEP["size_ruled_out"].value,
                }
            ]
        ),
        {
            "verdict": "inconclusive",
            "condition": {"otherwise": True},
            "statement": (
                f"{lead}The data do not settle the question: the estimate is {estimate} with "
                f"interval {interval} and the p value is {p_value}, and none of the other "
                "verdicts holds."
            ),
            "next_step": _NEXT_STEP["inconclusive"].value,
        },
        _not_computed(lead),
    ]
    return rows
