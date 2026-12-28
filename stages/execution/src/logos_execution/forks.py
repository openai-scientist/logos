"""The other analyses a design locked beside its main one (the robustness step of the standard),
carried out.

Code carries out the forks the standard makes part of the contract, the same way every time:

- ``run``: the main analysis run again through the same harness and scorer with seeds never
  used before (``unseen_seeds_recheck``, ``other_seeds``), or with the library
  defaults the platform generates (``no_tuning``), or with the one change that tells a rival
  explanation apart (a column more held equal, or only the rows where the rival cannot act),
  or without the columns a data limit is on, with the unclear columns held equal too, with robust
  standard errors, without the weights, or by another estimator the design wrote (``own:<id>``);
- ``computed``: read from the frozen evidence of the main run, with no run
  (``bayesian_correlated_t``: Benavoli et al. 2017, on the same folds; ``straight_line``: the
  change with an amount below and above its middle);
- ``none``: the plan's test gives it nothing to read (the Bayesian correlated t where the
  development rows are read over origins in time);
- ``same``: the main analysis already is this one (``no_tuning`` when nothing is tuned,
  ``robust_standard_errors``, ``missing_handling_alternatives`` when nothing is missing).

Every other fork (a control outcome, another way to handle missing values...) is
``agent``: the assistant writes its code and runs it in the sandbox, and the result is recorded
with its code and hashes, as an analysis beside the locked one.

A fork is read by the design's locked rule with no adjustment: it says whether the main
conclusion holds when one reasonable choice changes, never a second chance at a conclusion."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, Literal

from logos_design import decide as causes
from logos_design import own, survey
from logos_design.model import Protocol
from logos_design.parts import PLATFORM_METHOD, STRAIGHT, UNADJUSTED, WITH_OPEN
from logos_design.reading import predicts
from logos_design.rules import text_of
from logos_design.runfn import source, tuned
from pydantic import BaseModel, ConfigDict
from scipy import stats

from logos_execution.decide import Claimed, Decision, answer_of, decide
from logos_execution.evidence import registered
from logos_execution.results import Item, Result

#: beside a comparison that holds columns with blanks equal: the other way of the two, the full
#: rows alone or the blank cells drawn
ROWS_WHOLE = "missing_handling_alternatives"
#: how many times the blank cells are drawn beside a comparison of the full rows
DRAWS = 20
UNWEIGHTED = "unweighted"
UNCLEAR, ROBUST = "with_unclear_variables", "robust_standard_errors"

Kind = Literal["run", "computed", "same", "none", "agent"]
#: added to every seed of a recheck: far from the seeds development used (seed_base + repeat)
SEED_SHIFT = 100_000


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Variant(_Frozen):
    id: str
    name: str
    change: str
    kind: Kind
    #: for ``same`` and ``agent``: why code does not run it
    why: str | None = None
    #: for a ``run`` of a data limit: the predictors, or the columns held equal, it leaves out
    drop: tuple[str, ...] = ()
    #: for a ``run`` that tells a rival apart: the columns more to hold equal, or a filter on the
    #: rows
    adjust: tuple[str, ...] = ()
    restrict: dict[str, Any] | None = None
    #: for a ``run`` with the predictors left out because their timing is open: those predictors
    add: tuple[str, ...] = ()

    @property
    def reads(self) -> list[str]:
        """The columns this run reads beside those of the main one."""
        return [c for c in (*self.adjust, *self.add, (self.restrict or {}).get("column")) if c]


def _complete(protocol: Protocol) -> bool:
    found = protocol.missing
    return found is not None and bool(found.rows) and not any(r.share for r in found.rows)


def _unclear(protocol: Protocol) -> tuple[str, ...]:
    """The columns the main comparison leaves out because their place is not known."""
    return tuple(c for c, role in causes.roles(protocol.decisions).items() if role == "unclear")


def _blanks_held(protocol: Protocol) -> bool:
    """Whether a column held equal has blanks, so that the full rows and every row differ."""
    m = protocol.missing
    if m is None or m.primary not in ("fill_covariates", "complete_case", "multiple_imputation"):
        return False
    return m.primary == "fill_covariates" or any(r.use == "adjust" and r.share for r in m.rows)


def variants(protocol: Protocol) -> list[Variant]:
    """Every fork the design kept, with how Execution carries it out."""
    out: list[Variant] = []
    limits = {f"limit:{x.id}": x for x in protocol.data.limitations}
    for f in protocol.forks:
        if not f.kept:
            continue
        base = {"id": f.id, "name": f.name, "change": f.change}
        limit = limits.get(f.id)
        # what the main analysis reads: its predictors, or in a comparison what it holds equal
        groups = protocol.question_type == "compare_groups"
        used = protocol.adjust_for if groups else protocol.features
        without = limit.columns if limit else (f.check or {}).get("without") or []
        drop = tuple(c for c in without if c in used and c != protocol.data.outcome)
        if groups and limit and len(drop) in (0, len(used)):
            why = (
                "It leaves nothing to hold equal: it is the comparison before adjustment."
                if drop else "The main analysis holds none of these columns equal: it is this one."
            )  # fmt: skip
            out.append(Variant(**base, kind="same", why=why))
        elif drop and len(drop) < len(used):
            # the main run without the predictors the limit is on: code runs it as planned
            out.append(Variant(**base, kind="run", drop=drop))
        elif f.id == WITH_OPEN:
            out.append(Variant(**base, kind="run", add=tuple(f.check["features"])))
        elif f.id in (UNADJUSTED, PLATFORM_METHOD) or f.id.startswith(own.PREFIX):
            out.append(Variant(**base, kind="run"))
        elif f.check and protocol.question_type == "compare_groups":
            out.append(Variant(
                **base, kind="run", adjust=tuple(filter(None, [f.check.get("adjust_for")])),
                restrict=f.check.get("restrict"),
            ))  # fmt: skip
        elif f.id == UNCLEAR and groups and (more := _unclear(protocol)):
            out.append(Variant(**base, kind="run", adjust=more))
        elif f.id in ("unseen_seeds_recheck", "other_seeds") or (
            f.id == ROBUST and protocol.adjust_for and protocol.data.outcome_kind == "binary"
        ) or (f.id == UNWEIGHTED and protocol.question_type in survey.METHODS):
            out.append(Variant(**base, kind="run"))
        elif f.id in ("bayesian_correlated_t", STRAIGHT):
            out.append(Variant(**base, kind="computed"))
        elif f.id == "no_tuning":
            if any(tuned(protocol, c) for c in protocol.matrix if c.role != "estimate"):
                out.append(Variant(**base, kind="run"))
            else:
                why = "Nothing is tuned in the main analysis: it is this one."
                out.append(Variant(**base, kind="same", why=why))
        elif f.id == ROBUST:
            est = protocol.estimator
            stated = est.interval if est else "unequal spreads allowed"
            why = (
                "The main interval already does not rely on equal spread "
                f"({stated}): it is this one."
            )
            out.append(Variant(**base, kind="same", why=why))
        elif f.id == ROWS_WHOLE and _complete(protocol):
            why = "No value the plan reads was missing when it was locked: nothing to treat."
            out.append(Variant(**base, kind="same", why=why))
        elif f.id == ROWS_WHOLE and _blanks_held(protocol):
            out.append(Variant(**base, kind="run"))
        else:
            why = "Not a check of the standard's contract: the assistant carries it out."
            out.append(Variant(**base, kind="agent", why=why))
    return out


def plan_of(protocol: Protocol, variant: Variant, plan: dict[str, Any]) -> dict[str, Any]:
    """The plan of a fork's run: the main run's plan with the fork's one change."""
    if variant.kind != "run":
        raise ValueError(f"{variant.id} is not run")
    out = {**plan, "fork": variant.id}
    if variant.drop:
        for key in ("features", "adjust_for"):
            if plan.get(key):
                out[key] = [c for c in plan[key] if c not in variant.drop]
        out["configs"] = [
            {**c, "columns": [x for x in c["columns"] if x not in variant.drop]}
            if c.get("columns") else c
            for c in plan.get("configs") or []
        ]  # fmt: skip
    if variant.add:
        out["features"] = [*plan["features"], *variant.add]
    if variant.id == UNADJUSTED:
        # the study's own estimator is written for the columns it holds equal: with none of them
        # the comparison is the platform's plain one
        out["adjust_for"] = []
        out.pop("own_estimator", None)
    if variant.id == PLATFORM_METHOD:
        out.pop("own_estimator", None)
    if variant.id == UNWEIGHTED and out.get("survey"):
        out["survey"] = {**out["survey"], "weight": None}
    if variant.id == ROBUST:
        out.pop("own_estimator", None)
        out["robust"] = True
    if variant.id.startswith(own.PREFIX):
        other = next(
            m for m in own.beside(protocol.decisions) if own.PREFIX + m.id == variant.id
        )
        out["own_estimator"] = own.sent(other)
    if variant.id == ROWS_WHOLE:
        full_rows = not out.pop("fill_covariates", None) and not out.pop("impute", None)
        if full_rows:
            out["impute"] = DRAWS
    if variant.adjust:
        out["adjust_for"] = [*plan["adjust_for"], *variant.adjust]
    if variant.restrict and not plan.get("groups"):  # a relation with an amount
        out["only"] = [variant.restrict]
    elif variant.restrict:
        out["groups"] = {
            **plan["groups"],
            **{side: [*plan["groups"][side], variant.restrict] for side in ("a", "b")},
        }
    if variant.id in ("unseen_seeds_recheck", "other_seeds"):
        out["seed_base"] = int(plan["seed_base"]) + SEED_SHIFT
        if plan.get("paired"):
            out["paired"] = {**plan["paired"], "seed": int(plan["paired"]["seed"]) + SEED_SHIFT}
    return out


def checked_as(protocol: Protocol, variant: Variant, plan: dict[str, Any]) -> dict[str, Any]:
    """The locked plan with the fork's one change, as the second computation reads a plan
    (``recount``). ``plan``: what the fork's run was told (``plan_of``)."""
    out = protocol.model_dump(mode="json")
    out["adjust_for"] = plan.get("adjust_for") or []
    if plan.get("groups"):
        out["decisions"]["groups"] = plan["groups"]
    if variant.id == ROWS_WHOLE:
        out["missing"]["primary"] = (
            "multiple_imputation" if plan.get("impute") else "complete_case"
        )
    if variant.id == UNWEIGHTED:
        rules = out["data"].get("constraints") or []
        out["data"]["constraints"] = [c for c in rules if c["kind"] != "weights"]
    return out


def source_of(protocol: Protocol, variant: Variant, main: str | None = None) -> str | None:
    """The run function of a fork that builds other models: the library defaults for
    ``no_tuning``, generated by the platform as the main one was; None keeps the main one. A
    method declared outside the menu keeps the code the main run function gives it."""
    if variant.id != "no_tuning" or variant.kind != "run":
        return None
    untuned = protocol.validation.model_copy(update={"tuning": "none"})
    text = source(protocol.model_copy(update={"validation": untuned}))
    return _own_methods_from(text, main) if main else text


def _own_methods_from(text: str, main: str) -> str:
    """``text`` with each stub ``make_<id>`` of a declared method replaced by the one of
    ``main``, and the imports of ``main`` added: the fork fits the same declared methods."""
    import ast

    try:
        tree = ast.parse(main)
    except SyntaxError:
        return text
    found = {
        node.name: ast.get_source_segment(main, node)
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name.startswith("make_")
    }
    target = ast.parse(text)
    for node in reversed(target.body):
        if isinstance(node, ast.FunctionDef) and node.name in found:
            old = ast.get_source_segment(text, node)
            if old and found[node.name]:
                text = text.replace(old, found[node.name], 1)
    imports = [
        ast.get_source_segment(main, n)
        for n in tree.body
        if isinstance(n, (ast.Import, ast.ImportFrom))
        and not (isinstance(n, ast.ImportFrom) and n.module == "__future__")
    ]
    if not found or not imports:
        return text
    # after a leading docstring and __future__ imports, which must stay first
    at = 0
    for n in target.body:
        doc = isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant)
        future = isinstance(n, ast.ImportFrom) and n.module == "__future__"
        if not (doc or future):
            break
        at = n.end_lineno or at
    lines = text.splitlines(keepends=True)
    return "".join([*lines[:at], *(i + "\n" for i in imports if i), *lines[at:]])


#: why a fork that ran checks nothing: its change gave the same models to the last digit
SAME_MODELS = "Nothing checked: the change gives the same models on these rows."


#: a check on fewer rows that settles nothing and leaves the main result possible
TOO_FEW = "The rows left are too few to tell; nothing in them goes against the main result."


class ForkReading(_Frozen):
    design: str
    member: str
    part: str
    fork: str
    name: str
    kind: Kind
    key: str | None = None
    item: str | None = None
    decision: Decision | None = None
    #: the conclusion of the main analysis for the same result
    main: str | None = None
    #: that conclusion in words, as the rule of the plan says it
    main_text: str | None = None
    #: whether the fork reaches the main conclusion (None: nothing to compare)
    holds: bool | None = None
    #: for the Bayesian correlated t: the posterior probabilities
    posterior: dict[str, float] | None = None
    why: str | None = None


def apart(a: tuple[float, float], b: tuple[float, float]) -> bool:
    """Whether two intervals have no value in common: two looks at one result disagree."""
    return a[0] > b[1] or a[1] < b[0]


def agrees(fork: str, holds: bool | None) -> bool | None:
    """Whether an analysis beside the main one gives its answer; None when it says nothing of it.
    The comparison before adjustment never does: columns are held equal because the number without
    them is another one, so it is shown, never counted (it differed in 12 of 14 stored studies,
    right or wrong)."""
    return None if fork == UNADJUSTED else holds


def contradicts(
    fork: str, holds: bool | None, conclusion: str | None, interval: tuple[float, float],
    main: str | None, estimate: float,
) -> bool:  # fmt: skip
    """Whether a check speaks against the main result: it does not give the same answer
    (``agrees``), concludes on another side, and its interval leaves the main estimate out. One that
    only settles less (the size, or nothing, with the main estimate still possible) differs in what
    it can show, not in what it says. The one meaning of a check that goes against a result: the
    level, the first page and the appendix ask here."""
    side = {"better_size_unclear": "better", "better_meaningful": "better"}
    if agrees(fork, holds) is not False or conclusion is None:
        return False
    if side.get(conclusion, conclusion) == side.get(main or "", main):
        return False
    return apart(interval, (estimate, estimate))


def speaking(
    forks: Iterable[ForkReading], estimate: float
) -> tuple[list[ForkReading], list[ForkReading]]:
    """Of the analyses beside a result, those that speak for or against it, and those against."""
    ran = [f for f in forks if f.decision and agrees(f.fork, f.holds) is not None]
    return ran, [
        f for f in ran if f.decision and contradicts(
            f.fork, f.holds, f.decision.conclusion, f.decision.interval, f.main, estimate)
    ]  # fmt: skip


def correlated_t(estimate: float, se: float, df: int, rope: float) -> dict[str, float]:
    """The posterior of the mean difference under the Bayesian correlated t-test (Benavoli et
    al. 2017, eq. 8): a Student t with ``df`` degrees of freedom, centred on the mean of the fold
    differences, scaled by the same correction for overlapping training sets as the corrected
    resampled t. Its probabilities of the difference lying below, within and above ``±rope``."""
    if se <= 0:
        inside = abs(estimate) <= rope
        return {"worse": float(estimate < -rope), "equivalent": float(inside),
                "better": float(estimate > rope)}  # fmt: skip
    below = float(stats.t.cdf(-rope, df, loc=estimate, scale=se))
    above = float(stats.t.sf(rope, df, loc=estimate, scale=se))
    return {"worse": below, "equivalent": max(0.0, 1.0 - below - above), "better": above}


def _parts_of(protocol: Protocol, item: Item, main: str | None, alpha: float) -> list[dict]:
    """The change with an amount below and above its middle, each read by the locked rule. Where
    the two do not clearly differ they are shown and doubt nothing: each rests on fewer rows."""
    exposure, bend = protocol.decisions.exposure, item.bend
    if exposure is None or bend is None:
        return [{"why": "The amount takes too few values to look for a bend."}]
    out = []
    for key, name in (("below", "Up to"), ("above", "Above")):
        evidence = registered(*bend[key], item.evidence.n, item.evidence.df, alpha)
        decision = decide(
            [Claimed(key=item.key, design="", member="", rule=protocol.analysis.rule,
                     evidence=evidence)],
            within={}, family=None, level="exploration", alpha=alpha,
        )[0]  # fmt: skip
        out.append({
            "name": f"{name} {bend['at']:.3g} of {exposure.column}", "key": item.key,
            "item": item.label, "decision": decision, "main": main,
            "holds": decision.conclusion == main if bend["clear"] and main else None,
            "why": None if bend["clear"] else "No clear bend between the two parts.",
        })  # fmt: skip
    return out


def read_forks(
    protocol: Protocol,
    *,
    design: str,
    member: str,
    part: str,
    main: Result,
    main_conclusions: dict[str, str | None],
    runs: dict[str, Result],
    alpha: float,
) -> list[ForkReading]:
    """Every fork of one design on one part, read by the locked rule with no adjustment, beside
    the main conclusion of the same result (``main_conclusions`` by item key)."""
    rule = protocol.analysis.rule
    out: list[ForkReading] = []
    for v in variants(protocol):
        base = {"design": design, "member": member, "part": part, "fork": v.id, "name": v.name,
                "kind": v.kind}  # fmt: skip
        if v.kind in ("same", "none", "agent"):
            out.append(ForkReading(**base, why=v.why))
            continue
        if v.id == STRAIGHT:
            out += [ForkReading(**{**base, **part_of}) for item in main.items
                    for part_of in _parts_of(protocol, item, main_conclusions.get(item.key), alpha)
                    ]  # fmt: skip
            continue
        if v.kind == "computed":
            sesoi = rule.sesoi or 0.0
            tested = [i for i in main.items if i.evidence.method == "corrected_resampled_t"]
            if not tested:
                out.append(ForkReading(**base, why="Read on the folds of the development rows."))
                continue
            for item in tested:
                ev = item.evidence if rule.higher_is_better else item.evidence.flipped()
                assert ev.se is not None and ev.df is not None
                out.append(ForkReading(
                    **base, key=item.key, item=item.label,
                    main=main_conclusions.get(item.key),
                    posterior=correlated_t(ev.estimate, ev.se, ev.df, sesoi),
                ))  # fmt: skip
            continue
        got = runs.get(v.id)
        if got is None:
            out.append(ForkReading(**base, why="Its run gave no result."))
            continue
        tested = [i for i in got.items if i.evidence.tested]
        decisions = decide(
            [Claimed(key=i.key, design=design, member=member, rule=rule, evidence=i.evidence)
             for i in tested],
            within={}, family=None, level="exploration", alpha=alpha,
        )  # fmt: skip
        first = {i.key: i.evidence.estimate for i in main.items}
        # a claim on the size that matters is not the rule's conclusion: both are read as answers
        on_size = predicts(protocol.question, rule).startswith("short")
        answered = {d.key: answer_of(d, protocol) for d in decide(
            [Claimed(key=i.key, design=design, member=member, rule=rule, evidence=i.evidence)
             for i in main.items if i.evidence.tested],
            within={}, family=None, level="exploration", alpha=alpha,
        )} if on_size else {}  # fmt: skip
        for item, decision in zip(tested, decisions, strict=True):
            was = main_conclusions.get(item.key)
            if v.id == UNADJUSTED:
                # another number on purpose: a difference from it is what adjusting did, no doubt
                # on the main result
                out.append(ForkReading(
                    **base, key=item.key, item=item.label, decision=decision, main=was,
                    why=v.change,
                ))  # fmt: skip
                continue
            if v.kind == "run" and item.evidence.estimate == first.get(item.key):
                # the same models to the last digit: agreeing with itself is no check
                out.append(ForkReading(
                    **base, key=item.key, item=item.label, decision=decision, main=was,
                    why=SAME_MODELS,
                ))  # fmt: skip
                continue
            low, high = decision.interval
            if (
                v.restrict
                and decision.conclusion == "inconclusive" != was
                and low <= first.get(item.key, high + 1) <= high
            ):
                out.append(ForkReading(
                    **base, key=item.key, item=item.label, decision=decision, main=was, why=TOO_FEW,
                ))  # fmt: skip
                continue
            out.append(ForkReading(
                **base, key=item.key, item=item.label, decision=decision, main=was,
                holds=None if was is None
                else answer_of(decision, protocol) == answered.get(item.key) if on_size
                else decision.conclusion == was,
            ))  # fmt: skip
        if got.not_computed:
            out.append(ForkReading(**base, why="; ".join(got.not_computed)))
    return [
        f.model_copy(update={"main_text": text_of(rule, f.main)}) if f.main else f for f in out
    ]
