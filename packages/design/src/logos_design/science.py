"""The parts a statistical analysis plan needs beyond the nine steps' core, written before any
result and computed by code alone:

- missing data: how much, why, how the main analysis handles it, what is run the other way
  (Sterne et al. 2009; Gamble et al. 2017);
- balance of the two groups on the columns it may read (Austin 2009);
- unmeasured confounding: the E-value (VanderWeele & Ding 2017);
- the rows a prediction model needs (Riley et al. 2019; Riley et al. 2020);
- subgroups declared before any result (Wang et al. 2007; Schandelmaier et al. 2020);
- the tables the report will show (STROBE, von Elm et al. 2007).

Every number comes from the ``Aggregates`` the data host computed (counts, shares, means and
spreads: never the relation of the exposure to the outcome, never the sealed part) or from the
Protocol. Every text comes from the standard."""

from __future__ import annotations

import math
from typing import Any

from logos_design import own, survey
from logos_design.model import (
    Balance,
    BalanceRow,
    DataFacts,
    Decisions,
    Estimator,
    EValuePlan,
    EValuePoint,
    Fork,
    MissingPlan,
    MissingRow,
    QuestionFacts,
    SampleSize,
    SizeCriterion,
    Subgroup,
    SubgroupPlan,
    TablePlan,
)
from logos_design.parts import PREDICTIVE
from logos_design.standard import Standard


def _table(s: Standard, name: str) -> dict[str, Any]:
    return dict(s.data.get(name, {}))


# --- missing data ---------------------------------------------------------------------------------


def missing_plan(
    question: QuestionFacts,
    d: Decisions,
    uses: dict[str, str],
    shares: dict[str, float] | None,
    s: Standard,
    complete: float | None = None,
    sealed: bool = True,
) -> MissingPlan:
    """How missing values are handled. ``uses``: each column the plan reads and how (outcome,
    group, adjust, feature); ``shares``: the share missing of each, from the data host;
    ``complete``: the share of the rows compared with every column held equal (older
    counts: not kept, then the least the shares allow)."""
    t = _table(s, "missing")
    cap = float(t.get("complete_case_max", 0.05))
    texts: dict[str, str] = t.get("primary", {})
    least, draws = float(t.get("complete_rows_min", 0.95)), int(t.get("draws", 20))
    if shares is None:  # drawn, as no count says that the full rows are enough
        held = "adjust" in uses.values() and question.question_type not in PREDICTIVE
        said = texts.get("pending", "")
        if not held:
            return MissingPlan(primary="pending", primary_text=said)
        return MissingPlan(primary="multiple_imputation", draws=draws,
                           primary_text=f"{said} {texts.get('uncounted', '')}".strip())  # fmt: skip
    rows = [
        MissingRow(column=c, use=u, share=round(float(shares.get(c, 0.0)), 4))
        for c, u in uses.items()
        if c in shares
    ]
    rows.sort(key=lambda r: -r.share)
    largest = rows[0].share if rows else 0.0
    mechanism = d.missing_mechanism
    sensitivity: list[str] = []
    limit = None
    held = [r.share for r in rows if r.use == "adjust"]
    if complete is None:
        complete = max(0.0, 1 - sum(held))
    text = None
    if largest == 0:
        primary = "none"
    elif question.question_type in PREDICTIVE:
        primary = "impute_in_fold"
        if sealed:  # two models are compared apart there alone
            sensitivity.append(texts.get("sens_blank_rows", ""))
    elif any(held):
        # a filled value holds its column equal only in part, and the difference left over is
        # read as an effect of the group: 95% of studies with none found one (20% blank, 2,000
        # rows). The full rows are read, or the blanks are drawn, whichever these counts say
        if complete >= least:
            primary, text = "complete_case", "complete_rows"
            sensitivity.append(texts.get("sens_drawn", ""))
            if mechanism != "mcar":
                limit = texts.get("limit_small", "").format(share=f"{1 - complete:.1%}")
        else:
            primary = "multiple_imputation"
            sensitivity.append(texts.get("sens_complete_rows", ""))
            if mechanism != "mcar":
                limit = texts.get("limit_drawn", "")
    else:
        primary = "complete_case"
        if largest > cap:
            sensitivity.append(texts.get("sens_imputation", ""))
            if mechanism != "mcar":
                limit = texts.get("limit_mar", "")
        elif mechanism != "mcar":
            # few values missing still say which rows the result speaks for, and what it assumes
            limit = texts.get("limit_small", "").format(share=f"{largest:.1%}")
    if mechanism == "mnar" and largest > 0:
        if question.question_type == "compare_groups" and not held and any(
            r.use == "outcome" and r.share for r in rows
        ):  # computed with the result (``family.if_blanks_differ``), promised nowhere else
            sensitivity.append(texts.get("sens_tipping", ""))
        limit = texts.get("limit_mnar", "")
    said = {"cap": f"{cap:.0%}", "least": f"{least:.0%}", "draws": draws,
            "complete": f"{complete:.1%}"}  # fmt: skip
    how = [texts.get(text or primary, primary).format(**said)]
    if any(r.use == "group" and r.share for r in rows):
        how.append(texts.get("blank_group" if d.groups is not None else "blank_amount", ""))
    return MissingPlan(
        rows=rows,
        complete=complete if question.question_type == "compare_groups" else None,
        draws=draws if primary == "multiple_imputation" else None,
        largest=largest,
        mechanism=mechanism,
        reason=d.missing_reason,
        primary=primary,  # type: ignore[arg-type]
        primary_text=" ".join(how),
        sensitivity=[x.format(**said) for x in sensitivity if x],
        limit=limit,
    )


# --- balance --------------------------------------------------------------------------------------


def balance(
    held: dict[str, str], when: dict[str, str | None], found: dict[str, dict[str, Any]] | None,
    s: Standard, *, drawn: bool,
) -> Balance:  # fmt: skip
    """The standardized mean difference of each column counted between the two groups, the most
    unlike first. ``held``: what holds each one equal (``BalanceRow.held``); ``when``: what the
    answers say of its timing; ``drawn``: a draw made the groups."""
    texts: dict[str, str] = _table(s, "balance").get("text", {})
    if found is None:
        return Balance(text=texts.get("pending", ""))
    rows = [
        BalanceRow(column=c, smd=round(float(v["smd"]), 4), a=str(v.get("a", "")),
                   b=str(v.get("b", "")), held=held.get(c, "none"),
                   timing=when.get(c) or "open")
        for c, v in found.items()
        if v.get("smd") is not None
    ]  # fmt: skip
    rows.sort(key=lambda r: -abs(r.smd))
    return Balance(
        rows=rows, largest=abs(rows[0].smd) if rows else 0.0,
        text=texts.get("drawn" if drawn else "read", ""),
    )  # fmt: skip


# --- unmeasured confounding -----------------------------------------------------------------------


def e_value(rr: float) -> float:
    """The E-value of a risk ratio (VanderWeele & Ding 2017): the strength, on the risk-ratio
    scale, an unmeasured confounder would need with both exposure and outcome to explain it."""
    rr = rr if rr >= 1 else 1 / rr
    return rr + math.sqrt(rr * (rr - 1))


def e_value_plan(
    question: QuestionFacts,
    outcome_kind: str,
    sesoi: float | None,
    detectable: float | None,
    baseline: float | None,
    sd: float | None,
    s: Standard,
) -> EValuePlan | None:
    """Only for an associational claim. A risk difference is read as a risk ratio at the overall
    share of the outcome; a mean difference through the standardized difference (risk ratio about
    exp(0.91 d), VanderWeele 2017)."""
    claim = (question.hypothesis or {}).get("claim") or question.max_claim
    if question.question_type != "compare_groups" or claim not in (None, "associational"):
        return None
    t = _table(s, "e_value")
    texts: dict[str, str] = t.get("text", {})
    anchor = sesoi if sesoi is not None else detectable

    def rr_of(effect: float) -> float | None:
        if outcome_kind == "binary":
            if baseline is None or not 0 < baseline < 1 or baseline + effect >= 1:
                return None
            return (baseline + effect) / baseline
        if sd is None or sd <= 0:
            return None
        return math.exp(0.91 * effect / sd)

    scale = texts.get("scale_binary" if outcome_kind == "binary" else "scale_continuous", "")
    curve: list[EValuePoint] = []
    if anchor is not None:
        for m in (0.5, 1.0, 1.5, 2.0, 3.0):
            rr = rr_of(anchor * m)
            if rr is not None and rr > 0:
                curve.append(
                    EValuePoint(
                        effect=round(anchor * m, 6),
                        risk_ratio=round(rr, 4),
                        e_value=round(e_value(rr), 3),
                    )
                )
    at = None
    if sesoi is not None:
        rr = rr_of(sesoi)
        at = None if rr is None else round(e_value(rr), 3)
    text = texts.get("at_sesoi" if at is not None else "no_sesoi", "").format(
        e=at if at is not None else ""
    )
    return EValuePlan(
        scale=scale,
        baseline=None if baseline is None else round(baseline, 4),
        at_sesoi=at,
        curve=curve,
        report=texts.get("report", ""),
        text=text,
    )


# --- the rows a prediction model needs ------------------------------------------------------------


def _shrinkage_n(p: int, r2: float, shrink: float) -> int:
    return math.ceil(p / ((shrink - 1) * math.log(1 - r2 / shrink)))


def sample_size(
    question: QuestionFacts,
    outcome_kind: str,
    n: int | None,
    parameters: int,
    prevalence: float | None,
    s: Standard,
) -> SampleSize | None:
    """Riley et al.'s criteria for a model that does not overfit. Binary outcome (Riley et al.
    2020): a global shrinkage of at least 0.9, a small optimism in the apparent R2, a precise
    overall risk. Continuous outcome (Riley et al. 2019): the shrinkage criterion and a precise
    residual spread. The anticipated R2 is the standard's conservative default when no earlier
    model is known (15% of the largest R2 the outcome allows)."""
    if question.question_type not in PREDICTIVE or n is None or parameters < 1:
        return None
    t = _table(s, "sample_size")
    shrink = float(t.get("shrinkage", 0.9))
    delta = float(t.get("optimism", 0.05))
    margin = float(t.get("intercept_margin", 0.05))
    share = float(t.get("r2_share_of_max", 0.15))
    texts: dict[str, str] = t.get("text", {})
    criteria: list[SizeCriterion] = []
    if outcome_kind == "binary":
        if prevalence is None or not 0 < prevalence < 1:
            return None
        phi = prevalence
        max_r2 = 1 - (phi**phi * (1 - phi) ** (1 - phi)) ** 2
        r2 = share * max_r2
        basis = texts.get("basis_binary", "").format(share=f"{share:.0%}", max=f"{max_r2:.3f}")
        criteria.append(
            SizeCriterion(
                name=texts.get("shrinkage", "").format(s=shrink),
                required=_shrinkage_n(parameters, r2, shrink),
                source="Riley et al. 2020, criterion (i)",
            )
        )
        s_vh = r2 / (r2 + delta * max_r2)
        criteria.append(
            SizeCriterion(
                name=texts.get("optimism", "").format(d=delta),
                required=_shrinkage_n(parameters, r2, s_vh),
                source="Riley et al. 2020, criterion (ii)",
            )
        )
        criteria.append(
            SizeCriterion(
                name=texts.get("intercept", "").format(m=margin),
                required=math.ceil((1.96 / margin) ** 2 * phi * (1 - phi)),
                source="Riley et al. 2020, criterion (iii)",
            )
        )
    elif outcome_kind == "continuous":
        r2 = float(t.get("continuous_r2", 0.15))
        basis = texts.get("basis_continuous", "").format(r2=r2)
        criteria.append(
            SizeCriterion(
                name=texts.get("shrinkage", "").format(s=shrink),
                required=_shrinkage_n(parameters, r2, shrink),
                source="Riley et al. 2019, criterion (i)",
            )
        )
        criteria.append(
            SizeCriterion(
                name=texts.get("residual", ""),
                required=234 + parameters,
                source="Riley et al. 2019, criterion (iii)",
            )
        )
    else:
        return None
    required = max(c.required for c in criteria)
    return SampleSize(
        n=n,
        parameters=parameters,
        prevalence=None if prevalence is None else round(prevalence, 4),
        r2=round(r2, 4),
        r2_basis=basis,
        criteria=criteria,
        required=required,
        text=texts.get("read", "").format(n=n, required=required, p=parameters),
    )


def parameters_of(features: list[str], levels: dict[str, int] | None) -> int:
    """The parameters a model fits for these columns: one per numeric column, one per level
    beyond the first of a categorical one."""
    levels = levels or {}
    return sum(max(1, int(levels.get(c, 2)) - 1) for c in features)


# --- subgroups ------------------------------------------------------------------------------------

#: most values a subgroup is read in, as the sandbox reads it (``LEVELS`` of its harness and scorer)
LEVELS = 30


def subgroup_plan(
    question: QuestionFacts,
    d: Decisions,
    s: Standard,
    sealed: bool = True,
    counted: dict[str, int] | None = None,
) -> SubgroupPlan:
    """``counted``: how many values each declared column takes on the rows answered on."""
    counted = counted or {}
    t = _table(s, "subgroups")
    texts: dict[str, str] = t.get("text", {})
    models = "test_predictive" if sealed else "test_no_sealed"
    test = texts.get(models if question.question_type in PREDICTIVE else "test_groups", "")
    found = [
        Subgroup(
            column=g.column,
            reason=g.reason,
            direction=g.direction,
            test=texts.get("test_many", "").format(n=counted[g.column], most=LEVELS)
            if counted.get(g.column, 0) > LEVELS
            else test,
            credible=[
                x
                for x, ok in (
                    (texts.get("ok_declared", ""), True),
                    (texts.get("ok_reason", ""), bool(g.reason.strip())),
                    (texts.get("ok_direction", ""), bool(g.direction.strip())),
                )
                if ok and x
            ],
        )
        for g in d.subgroups
    ]
    multiplicity = str(t.get("multiplicity", "holm"))
    return SubgroupPlan(
        subgroups=found,
        multiplicity=multiplicity,
        text=texts.get("some" if found else "none", "").format(k=len(found)),
    )


# --- the tables of the report ---------------------------------------------------------------------


def tables(
    question: QuestionFacts,
    data: DataFacts,
    d: Decisions,
    features: list[str],
    adjust_for: list[str],
    forks: list[Fork],
    subgroups: SubgroupPlan,
    s: Standard,
) -> list[TablePlan]:
    t: dict[str, dict[str, str]] = _table(s, "tables")
    qtype = question.question_type
    found: list[TablePlan] = []

    def add(key: str, rows: list[str], columns: list[str]) -> None:
        if key in t:
            found.append(
                TablePlan(
                    id=f"T{len(found) + 1}",
                    title=t[key]["title"],
                    rows=rows,
                    columns=columns,
                    note=t[key].get("note", ""),
                )
            )

    interval = f"{s.interval} interval"
    if qtype == "compare_groups" and d.groups is not None:
        # with nothing adjusted for, a reader still sees whether the groups were alike before
        groups = {f.column for f in [*d.groups.a, *d.groups.b]}
        alike = [
            c.name
            for c in data.columns
            if not (c.forbidden or c.measured_after_outcome or c.name in groups)
            and c.name != (d.outcome or data.outcome)
        ]
        add(
            "characteristics_groups",
            (list(adjust_for) or alike)[:40],
            [d.groups.a_label, d.groups.b_label, "SMD"],
        )
        add("main_groups", ["Main analysis"], ["Estimate", interval, "Conclusion"])
    elif qtype in PREDICTIVE:
        add("characteristics_all", list(features)[:40], ["All rows", "Missing"])
        add("main_models", ["Each configuration"], ["Primary metric", interval, "Difference"])
    else:
        rows = list(features or [*d.exposed, *adjust_for])
        add("characteristics_all", rows[:40], ["All rows", "Missing"])
        if d.exposure is not None:
            add("main_groups", ["Main analysis"], ["Estimate", interval, "Conclusion"])
    if checks := [f.name for f in forks if f.kept]:
        add(
            "robustness",
            ["Main analysis", *checks],
            ["Estimate", interval, "Conclusion"],
        )
    if subgroups.subgroups:
        add(
            "subgroups",
            [g.column for g in subgroups.subgroups],
            ["Estimate per level", "Interaction"],
        )
    return found


# --- how the estimand is computed -----------------------------------------------------------------


def estimator(
    question: QuestionFacts,
    data: DataFacts,
    d: Decisions,
    adjust_for: list[str],
    test: str,
    s: Standard,
) -> Estimator | None:
    """The estimator of the plan's estimand, from the standard's table: a comparison adjusted for
    confounders is standardized (g-computation for a binary outcome, ANCOVA for a continuous one);
    a crude one compares proportions or means; a comparison of models is computed as the plan's
    ``test`` reads it, over the folds, over time origins or once on the sealed rows."""
    table: dict[str, dict[str, str]] = _table(s, "estimators")
    qtype = question.question_type
    outcome = d.outcome or data.outcome or "the outcome"
    a = d.groups.a_label if d.groups else "the compared"
    b = d.groups.b_label if d.groups else "the reference"
    if qtype == "compare_groups":
        binary = data.outcome_kind == "binary"
        if d.groups is None and d.exposure is not None:
            key = "slope_of_shares" if binary else "slope"
        elif adjust_for:
            key = "standardized_risk" if binary else "ancova"
        else:
            key = "two_proportions" if binary else "two_means"
    elif qtype in PREDICTIVE:
        key = test if test in table else "cross_validated"
    else:
        return None
    if (written := own.estimator(d)) is not None:
        return Estimator(
            name=written.label,
            model=written.why,
            contrast=outcome if qtype != "compare_groups"
            else f"{a} minus {b}" if d.groups is not None
            else f"{outcome} with {d.exposure.more()}" if d.exposure is not None
            else f"How {outcome} changes with {', '.join(written.columns) or 'the exposure'}",
            interval="t interval on the standard error the locked code gives",
            source="Written for this study"
            + ("; the platform's own method runs beside it." if d.exposed or qtype == "describe"
               else "."),
            few_rows=bool(adjust_for),
        )
    t = table.get(key)
    if not t:
        return None
    values = {
        "outcome": outcome,
        "covariates": f" and {', '.join(adjust_for)}" if adjust_for else "",
        "a": a,
        "b": b,
        "exposure": d.exposure.column if d.exposure else "",
        "more": d.exposure.more() if d.exposure else "",
    }
    model, interval = t["model"].format(**values), t["interval"]
    if qtype == "compare_groups" and (drawn := survey.drawing(data)):
        if drawn["weight"]:
            model += f". Each row counts by its weight ({drawn['weight']}), in the estimate too"
        interval = (
            f"{s.interval} interval that follows how the rows were drawn "
            f"({survey.said(data)}): the spread over the clusters, or the rows, "
            "inside each stratum, leaving one out at a time"
        )
    return Estimator(
        name=t["name"],
        model=model,
        contrast=t["contrast"].format(**values),
        interval=interval,
        source=t["source"],
        executed_as=t.get("executed_as"),
        few_rows=bool(adjust_for) or key.startswith("slope"),
    )
