"""The other analyses a design locked beside its main one (step 7 of the standard), carried out.

Code carries out the forks the standard makes part of the contract, the same way every time:

- ``run``: the main analysis run again through the same harness and scorer with seeds never
  used before (``unseen_seeds_recheck``, ``other_seeds``: BR-ED-20), or with the library
  defaults the platform generates (``no_tuning``);
- ``computed``: read from the frozen evidence of the main run, with no run
  (``bayesian_correlated_t``: Benavoli et al. 2017, on the same folds);
- ``none``: the plan's test gives it nothing to read (the Bayesian correlated t where the
  development rows are read over origins in time);
- ``same``: the main analysis already is this one (``no_tuning`` when nothing is tuned,
  ``robust_standard_errors``, ``missing_handling_alternatives`` when nothing is missing).

Every other fork (a data limit, a rival's check, another way to handle missing values...) is
``agent``: the assistant writes its code and runs it in the sandbox, and the result is recorded
with its code and hashes, as an analysis beside the locked one.

A fork is read by the design's locked rule with no adjustment: it says whether the main
conclusion holds when one reasonable choice changes, never a second chance at a conclusion."""

from __future__ import annotations

from typing import Any, Literal

from logos_design.model import Protocol
from logos_design.runfn import source, tuned
from pydantic import BaseModel, ConfigDict
from scipy import stats

from logos_execution.decide import Claimed, Decision, decide
from logos_execution.results import Result

Kind = Literal["run", "computed", "same", "none", "agent"]
#: added to every seed of a recheck: far from the seeds development used (seed_base + repeat)
SEED_SHIFT = 100_000


class _M(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Variant(_M):
    id: str
    name: str
    change: str
    kind: Kind
    #: for ``same`` and ``agent``: why code does not run it
    why: str | None = None
    #: for a ``run`` of a data limit: the predictors the run leaves out
    drop: tuple[str, ...] = ()


def _complete(protocol: Protocol) -> bool:
    found = protocol.missing
    return found is not None and bool(found.rows) and not any(r.share for r in found.rows)


def variants(protocol: Protocol) -> list[Variant]:
    """Every fork the design kept, with how Execution carries it out."""
    out: list[Variant] = []
    limits = {f"limit:{x.id}": x for x in protocol.data.limitations}
    for f in protocol.forks:
        if not f.kept:
            continue
        base = {"id": f.id, "name": f.name, "change": f.change}
        limit = limits.get(f.id)
        drop = tuple(
            c for c in (limit.columns if limit else [])
            if c in protocol.features and c != protocol.data.outcome
        )  # fmt: skip
        if drop and len(drop) < len(protocol.features):
            # the main run without the predictors the limit is on: code runs it as planned
            out.append(Variant(**base, kind="run", drop=drop))
        elif f.id in ("unseen_seeds_recheck", "other_seeds"):
            out.append(Variant(**base, kind="run"))
        elif f.id == "bayesian_correlated_t":
            out.append(Variant(**base, kind="computed"))
        elif f.id == "no_tuning":
            if any(tuned(protocol, c) for c in protocol.matrix if c.role != "estimate"):
                out.append(Variant(**base, kind="run"))
            else:
                why = "Nothing is tuned in the main analysis: it is this one."
                out.append(Variant(**base, kind="same", why=why))
        elif f.id == "robust_standard_errors" and not (
            protocol.adjust_for and protocol.data.outcome_kind == "binary"
        ):
            own = protocol.estimator.interval if protocol.estimator else "unequal spreads allowed"
            why = (
                f"The main interval already does not rely on equal spread ({own}): it is this one."
            )
            out.append(Variant(**base, kind="same", why=why))
        elif f.id == "missing_handling_alternatives" and _complete(protocol):
            why = "No value the plan reads was missing when it was locked: nothing to treat."
            out.append(Variant(**base, kind="same", why=why))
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
        out["features"] = [c for c in plan["features"] if c not in variant.drop]
        out["configs"] = [
            {**c, "columns": [x for x in c["columns"] if x not in variant.drop]}
            if c.get("columns") else c
            for c in plan.get("configs") or []
        ]  # fmt: skip
    if variant.id in ("unseen_seeds_recheck", "other_seeds"):
        out["seed_base"] = int(plan["seed_base"]) + SEED_SHIFT
        if plan.get("paired"):
            out["paired"] = {**plan["paired"], "seed": int(plan["paired"]["seed"]) + SEED_SHIFT}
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
    # what the declared methods need besides ``make_<id>``: the classes, helpers and constants
    # of ``main`` the generated text does not define, kept in their order, before the methods
    defined = {name for node in target.body for name in _names(node)}
    needed = [
        ast.get_source_segment(main, node)
        for node in tree.body
        if not isinstance(node, (ast.Import, ast.ImportFrom, ast.Expr))
        and _names(node)
        and not any(n.startswith("make_") or n in defined for n in _names(node))
    ]
    first = True
    for node in reversed(target.body):
        if isinstance(node, ast.FunctionDef) and node.name in found:
            old = ast.get_source_segment(text, node)
            if old and found[node.name]:
                text = text.replace(old, found[node.name], 1)
    for node in target.body:
        if first and isinstance(node, ast.FunctionDef) and node.name in found and needed:
            new = found[node.name] or ""
            at = text.find(new)
            if at >= 0:
                block = "\n\n".join(n for n in needed if n) + "\n\n\n"
                text = text[:at] + block + text[at:]
            first = False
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


def _names(node: Any) -> list[str]:
    """The names a top-level statement defines: a function, a class, or plain assignments."""
    import ast

    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return [node.name]
    if isinstance(node, ast.Assign):
        return [t.id for t in node.targets if isinstance(t, ast.Name)]
    if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
        return [node.target.id]
    return []


class ForkReading(_M):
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
    #: whether the fork reaches the main conclusion (None: nothing to compare)
    holds: bool | None = None
    #: for the Bayesian correlated t: the posterior probabilities
    posterior: dict[str, float] | None = None
    why: str | None = None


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
        for item, decision in zip(tested, decisions, strict=True):
            was = main_conclusions.get(item.key)
            if v.kind == "run" and item.evidence.estimate == first.get(item.key):
                # the same models to the last digit: agreeing with itself is no check
                out.append(ForkReading(
                    **base, key=item.key, item=item.label, decision=decision, main=was,
                    why="Nothing checked: the change gives the same models on these rows.",
                ))  # fmt: skip
                continue
            out.append(ForkReading(
                **base, key=item.key, item=item.label, decision=decision, main=was,
                holds=None if was is None else decision.conclusion == was,
            ))  # fmt: skip
        if got.not_computed:
            out.append(ForkReading(**base, why="; ".join(got.not_computed)))
    return out
