"""The rule step written out before any result: how every result the rule can meet will be read (the
inference criteria of a preregistration, Center for Open Science template; Lakens 2022 on
minimum-effect and equivalence tests), the figures the report will show, and how a hypothesis is
read with the others of its family (Rubin 2021: disjunction, conjunction and individual testing;
Berger 1982: the intersection-union test).

Pure: every text comes from the standard, every number from the Protocol."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from logos_design.model import (
    Diagnosis,
    FamilyCombine,
    FamilyPlan,
    FigurePlan,
    Fork,
    Protocol,
    QuestionFacts,
    Reading,
    Rival,
    Rule,
)
from logos_design.rules import text_of
from logos_design.standard import Standard

#: The conclusions a rule template can reach, in the order a reader meets them.
_CONCLUSIONS = {
    "comparison_min_effect_equivalence": (
        "better_meaningful",
        "better_size_unclear",
        "equivalent",
        "worse_meaningful",
        "worse",
        "inconclusive",
    ),
    "comparison_sign_only": ("better_size_unclear", "worse", "inconclusive"),
    "precision": ("precise_enough", "not_precise_enough"),
    "estimate": ("estimated",),
    "stability": ("stable", "not_stable"),
    "screen": ("screen_only",),
}

#: What each row of the plan says of a hypothesis, before any result and in the answer
#: (``says``). ``worse_meaningful``: "worse" by the size that matters. For one that
#: predicts a difference on the better side, one
#: on the worse side (a group predicted lower on a measure where higher reads "better"; a
#: component that matters in an ablation, where "worse" without it says it matters), one that
#: predicts a difference either way, and one that predicts none.
_FITS: dict[str, dict[str, str]] = {
    "better": {
        "better_meaningful": "fits",
        "better_size_unclear": "fits_side",
        "equivalent": "against",
        "worse_meaningful": "against",
        "worse": "against",
        "inconclusive": "not_settled",
    },
    "either": {
        "better_meaningful": "fits",
        "better_size_unclear": "fits_side",
        "equivalent": "against",
        "worse_meaningful": "fits",
        "worse": "fits_side",
        "inconclusive": "not_settled",
    },
    "none": {
        "better_meaningful": "against",
        "better_size_unclear": "not_settled",
        "equivalent": "fits",
        "worse_meaningful": "against",
        "worse": "not_settled",
        "inconclusive": "not_settled",
    },
    # short of the size that matters on one side, whatever the side of zero: a rule's inconclusive
    # result may still answer it (``one_side``)
    "short_better": {
        "one_side_fits": "fits",
        "one_side_against": "against",
        "worse_meaningful": "fits",
        "better_meaningful": "against",
        "better_size_unclear": "not_settled",
        "equivalent": "fits",
        "worse": "fits",
        "inconclusive": "not_settled",
    },
    "short_worse": {
        "one_side_fits": "fits",
        "one_side_against": "against",
        "worse_meaningful": "against",
        "better_meaningful": "fits",
        "better_size_unclear": "fits",
        "equivalent": "fits",
        "worse": "not_settled",
        "inconclusive": "not_settled",
    },
    "worse": {
        "better_meaningful": "against",
        "better_size_unclear": "against",
        "equivalent": "against",
        "worse_meaningful": "fits",
        "worse": "fits_side",
        "inconclusive": "not_settled",
    },
}


def predicts(question: QuestionFacts, rule: Rule) -> str:
    """Which side of the rule the hypothesis expects the comparison to land on."""
    direction = (question.hypothesis or {}).get("direction")
    if direction == "no_difference":
        return "none"
    if direction in ("below_size", "above_minus_size"):
        up = direction == "below_size"
        return "short_better" if up == rule.higher_is_better else "short_worse"
    if question.question_type == "ablation":
        return "worse"
    if question.question_type == "compare_groups":
        if direction in ("increase", "decrease"):
            # the rule reads the first group minus the second, signed so that "better" is the
            # side the measure prefers
            up = direction == "increase"
            return "better" if up == rule.higher_is_better else "worse"
        return "either"
    if direction == "differ":
        return "either"
    if direction == "decrease" and rule.higher_is_better:
        # a model predicted to score below its reference, on a measure where more is better
        return "worse"
    return "better"


def says(question: QuestionFacts, rule: Rule, row: str) -> str:
    """What a row of a comparison's readings says of the hypothesis."""
    return _FITS[predicts(question, rule)].get(row, "not_settled")


def _when(rule: Rule, text: str) -> str:
    """A condition written for models, as it reads of two groups of rows."""
    if not rule.groups:
        return text
    up, down = ("higher", "lower") if rule.higher_is_better else ("lower", "higher")
    return text.replace("better", up).replace("worse", down)


def readings(
    question: QuestionFacts,
    rule: Rule,
    level: str,
    *,
    compared: str,
    reference: str,
    diagnosis: Diagnosis | None,
    forks: list[Fork],
    rivals: list[Rival],
    family: FamilyPlan | None,
    s: Standard,
    science: dict[str, Any] | None = None,
) -> list[Reading]:
    """Every result the rule can meet and how it is read, then what qualifies any reading."""
    table: dict[str, Any] = s.data.get("readings", {})
    when, say, extra = table.get("when", {}), table.get("say", {}), table.get("extra", {})
    if not when:
        return []
    side = predicts(question, rule)
    fits = _FITS[side]
    sesoi = f"{rule.sesoi:g}" if rule.sesoi is not None else ""
    target = f"{rule.target:g}" if rule.target is not None else ""
    lead = level == "exploration"
    found: list[Reading] = []
    if side.startswith("short") and rule.sesoi is not None:
        below = (question.hypothesis or {}).get("direction") == "below_size"
        whole = f"The whole {s.interval} interval"
        limit, way, back = (sesoi, "below", "above") if below else (f"-{sesoi}", "above", "below")
        for name, when_text in (
            ("fits", f"{whole} lies {way} {limit}, whatever the rows below"),
            ("against", f"{whole} lies {back} {limit}"),
        ):
            found.append(
                Reading(
                    id=f"one_side_{name}",
                    when=when_text,
                    conclusion=f"The difference is {way if name == 'fits' else back} {limit}",
                    hypothesis=fits[f"one_side_{name}"],  # type: ignore[arg-type]
                    say=("As a lead only: " if lead else "")
                    + f"The difference of {compared} against {reference} is "
                    f"{way if name == 'fits' else back} {limit}.",
                )
            )
    for c in _CONCLUSIONS.get(rule.template, ()):
        key = c
        if rule.template == "comparison_min_effect_equivalence" and f"{c}_margin" in when:
            key = f"{c}_margin"
        words = say.get(f"{c}_groups", say[c]) if rule.groups else say[c]
        if rule.groups and not rule.higher_is_better:
            sides = ("higher", "lower")
            words = words.replace(*(sides[::-1] if c.startswith("worse") else sides))
        sentence = words.format(compared=compared, reference=reference)
        if lead and c not in ("screen_only",):
            sentence = f"As a lead only: {sentence}"
        comparison = rule.template.startswith("comparison")
        found.append(
            Reading(
                id=c,
                when=_when(rule, when[key]).format(sesoi=sesoi, target=target),
                conclusion=text_of(rule, c),
                hypothesis=fits.get(c, "not_settled") if comparison else "no_test",  # type: ignore[arg-type]
                say=sentence,
            )
        )
    comparison = rule.template.startswith("comparison")

    def add(key: str, when_text: str, **values: Any) -> None:
        if key in extra:
            found.append(
                Reading(
                    id=key,
                    when=when_text,
                    conclusion="Qualifies the reading",
                    hypothesis="qualifies",
                    say=extra[key].format(**values),
                )
            )

    if lead:
        add("exploration", "Any result")
    if comparison and diagnosis is not None:
        if diagnosis.method == "pending":
            add("power_pending", "The interval crosses zero")
        elif diagnosis.method == "twin_folds":
            add("not_estimated", "The interval crosses zero")
        elif diagnosis.power_at_sesoi is not None:
            power = f"{diagnosis.power_at_sesoi:.0%}"
            add("power_at_size", "The interval crosses zero", power=power)
    kept = [f for f in forks if f.kept]
    if kept and comparison:
        add("fragile", "The main result and the other analyses disagree", n=len(kept))
    open_rivals = [r for r in rivals if not r.testable]
    if open_rivals:
        n = len(open_rivals)
        add(
            "rivals_open",
            "Any result",
            n=n,
            rivals="rival explanation" if n == 1 else "rival explanations",
        )
    falsification = (question.hypothesis or {}).get("falsification")
    if falsification and comparison:
        add("falsified", "The result the hypothesis stage named", falsification=falsification)
    sci = science or {}
    missing = sci.get("missing")
    if missing is not None and missing.limit:
        add("missing_limit", "Values are missing", limit=missing.limit)
    claim = (question.hypothesis or {}).get("claim") or question.max_claim
    associational = claim in (None, "associational")
    if comparison and question.question_type == "compare_groups" and associational:
        add("population", "Any result")
    if sci.get("e_value") is not None and comparison:
        add("e_value", "Any result")
    size = sci.get("sample_size")
    if size is not None:
        add("sample_size", "Any result", n=size.n, required=size.required)
    subs = sci.get("subgroups")
    if subs is not None and subs.subgroups:
        add("subgroups", "Subgroup results")
    if family is not None and family.primary > 1 and (lead is False or family.combine != "holm"):
        add(
            f"family_{family.combine}",
            "The other hypotheses of the family",
            k=family.primary,
            alpha=f"{family.alpha:g}",
            base=f"{s.alpha:g}",
        )
    return found


def figures(
    question: QuestionFacts,
    outcome_kind: str,
    metric: str | None,
    rule: Rule,
    forks: list[Fork],
    s: Standard,
    *,
    adjusted: bool = False,
    subgroups: bool = False,
) -> list[FigurePlan]:
    """The figures the report will show, in order, each tied to what it lets a reader check."""
    table: dict[str, Any] = s.data.get("figures", {})
    sets: dict[str, list[str]] = s.data.get("figure_sets", {})
    qtype = question.question_type
    keys = list(sets.get(qtype, []))
    if qtype in ("predict", "compare_methods"):
        extra = "continuous"
        if outcome_kind == "binary":
            extra = "binary" if metric == "average_precision" else "binary_roc"
        place = keys.index("configs") + 1 if "configs" in keys else len(keys)
        keys[place:place] = sets.get(extra, [])
    if not rule.template.startswith("comparison") and "effect" in keys:
        keys.remove("effect")
    if not any(f.kept for f in forks) and "robustness" in keys:
        keys.remove("robustness")
    if not adjusted and "balance" in keys:
        keys.remove("balance")
    if subgroups:
        keys.append("subgroups")
    return [
        FigurePlan(
            id=f"F{i}",
            key=k,
            title=table[k]["title"],
            shows=table[k]["shows"],
            data=table[k]["data"],
            answers=table[k]["answers"],
        )
        for i, k in enumerate((k for k in dict.fromkeys(keys) if k in table), start=1)
    ]


def family_plan(
    question: QuestionFacts,
    level: str,
    combine: FamilyCombine | None,
    reason: str | None,
    s: Standard,
) -> FamilyPlan | None:
    """How this hypothesis is read with the others handed on with it; None when it came alone."""
    fam = question.family
    if fam is None or len(fam.members) < 2:
        return None
    this = str((question.hypothesis or {}).get("id") or "")
    tested = [m for m in fam.members if m.primary and m.claim != "exploratory"]
    rules_of: dict[str, Any] = s.data.get("family", {})
    chosen: FamilyCombine = combine or rules_of.get("default", "holm")
    base = s.alpha
    alpha = base
    me = next((m for m in fam.members if m.id == this), None)
    mine_tested = me is not None and me in tested
    if chosen == "holm" and level == "confirmation" and mine_tested and len(tested) > 1:
        # the first step of Holm is Bonferroni's level: the power of each test is planned at it
        alpha = round(base / len(tested), 6)
    return FamilyPlan(
        key=fam.key,
        this=this,
        members=list(fam.members),
        primary=len(tested),
        combine=chosen,
        combine_set_by="researcher" if combine else "standard",
        reason=reason,
        alpha=alpha,
        text=_family_text(rules_of, chosen, alpha == base and len(tested) > 1),
    )


def left_out(protocols: Iterable[Protocol]) -> str | None:
    """What limits a study whose locked plans leave hypotheses approved with them behind."""
    plans = [p.family for p in protocols if p.family is not None]
    handed = {f.this for f in plans}
    left = {m.id: m.statement for f in plans for m in f.members if m.primary}
    said = "; ".join(f"{i}: {text}" for i, text in left.items() if i not in handed)
    return said and (
        "Approved together with what is handed on, and left out because no plan of it is locked: "
        f"{said}. It still counts among the tests a shared level is corrected for. Rows set "
        "aside are read once, so a plan made later cannot be confirmed on them."
    ) or None


def _family_text(rules_of: dict[str, Any], chosen: str, unshared: bool) -> str:
    """How the family combines; Holm says when it shares no level (live run v5: the critic read
    Holm in the family part beside a rule judged at the full level)."""
    text = str(rules_of.get("combine", {}).get(chosen, chosen))
    note = rules_of.get("holm_exploration")
    return f"{text} {note}" if chosen == "holm" and unshared and note else text
