"""The experiment tree of an explore round: on the exploration rows alone, a tree of analyses for
each hypothesis of the plan grows and nothing is unsealed. The Engineer steers it with
``grow_tree`` (``tools/grow.py``): it picks the operation to run next in any order, how many nodes
a call makes, the buggy nodes to repair, the directions of the explore stage, and when to end the
tree; code makes every node, counts every test and keeps the caps, so what a node reads is still
the exploration rows only.

Four stages, each with a node cap (settings ``tree_*_max_nodes``) that is a budget only; the one
dependency is on input: tune and robust need a node that ran. ``initial`` drafts approaches for
the hypothesis with the fewest nodes (the plan's program through the registry first, then
analysis code a model writes); ``tune`` improves the node of a hypothesis with the lowest
held-out error; ``explore`` follows directions (a modifier, a subgroup, another outcome);
``robust`` forks the planned analysis of a hypothesis for sensitivity (the node with the lowest
held-out error when the plan did not run).

A node that crashes, times out, is refused or has no estimate is a buggy node that keeps its error
type and phase. The Engineer repairs the ones it names, up to ``tree_max_debug_depth`` tries in a
row, with the parent code and the error in the prompt; a buggy node it leaves stays as it is.
A node the runner did not compute for a cause outside its code (a disclosure or split boundary,
too few rows, an unavailable sandbox) is not buggy: it keeps the reason ``not_computed:<why>``,
is counted apart and is never repaired, so the Engineer changes the approach instead.
Every model step has a fixed fallback: a standard linear model for a draft, a sensitivity variant
or a subgroup direction, a buggy node when no code comes back for a repair or an improvement. The
node with the lowest held-out error (``tree.best_choice``) is where a tune step builds; the model
never picks it and never sees an estimate or a p-value.

Every estimate is the runner's (analysis code) or the registry's (the plan's program). A p-value
the runner does not return is derived by code from the 95% interval. Every test is counted and the
adjusted p is Benjamini-Hochberg over the whole tree (``tree.resolved``). The tree lives in the
workspace object ``tree``; a stopped run goes on from the nodes already stored."""

from __future__ import annotations

import ast
import hashlib
import json
import math
from typing import Any

from logos_contract.artifacts import IndexedExperiment
from logos_contract.artifacts.evidence import EvidenceRecords
from logos_contract.events import EXPLORATION_NODE_ADDED
from logos_contract.handoff import EvidenceBundle, content_hash
from logos_contract.language import NAMES
from logos_engine import Finish, RunContext, research_ledger
from logos_engine.context import RunInterrupted
from logos_engine.harness import CallSpec, Workspace, call_blocking
from logos_engine.jobs import NO_RUNNER
from pydantic import BaseModel, Field

from logos_execution import handoff, search, tree
from logos_execution.data.results import FORK, program_result
from logos_execution.data.tables import part_rows
from logos_execution.names import ENGINE_KEY, TREE
from logos_execution.report.finding_md import finding_markdown
from logos_execution.report.render import results_md
from logos_execution.report_words import say
from logos_execution.tools.grow import Direction
from logos_execution.tools.search import TryArgs
from logos_execution.tree import (
    CODE,
    DEBUG,
    DIRECTION,
    DRAFT,
    EXPLORE,
    IMPROVE,
    INITIAL,
    REGISTRY,
    ROBUST,
    ROBUSTNESS,
    STAGES,
    TEMPLATE,
    TUNE,
    explore_round,
)
from logos_execution.workspace import (
    card_for,
    held,
    hypothesis_of,
    limits_of,
    now,
    plan_of,
    snapshot_of,
)

NODE_ADDED = f"{ENGINE_KEY}.{EXPLORATION_NODE_ADDED}"
TREE_FILE, TREE_MD_FILE = "research_tree.json", "research_tree.md"
TREE_SCHEMA = TREE
TREE_MD_SCHEMA = f"{ENGINE_KEY}.research_tree_markdown/v1"
DUPLICATE, NO_CODE_REASON = "duplicate", "no_code"
#: A debug that failed with the very error of the code it repaired: the branch stops, and the
#: tree agent reads this reason beside the error.
SAME_FAILURE = "same_failure_twice"
#: A node whose code could not run because no runner is online: the reason code, the node's error
#: and the limit the tree states once. Debugging or redrafting cannot fix a missing runner, so the
#: tree goes on with registry programs only.
NO_RUNNER_REASON = "no_runner"
NO_RUNNER_ERROR = "no runner online to run own code"
NO_RUNNER_LIMIT = "own-code approaches not tried: no runner online"
#: Columns shown to the model with their meaning, and the longest meaning.
_MAX_COLUMNS, _MAX_MEANING = 60, 80
_TRIED_SHOWN = 12

# -- the model's two calls ------------------------------------------------------------------------

CODE_CALL = CallSpec(
    "tree_code",
    (),
    "a standard linear model stands in for a draft, a variant or a subgroup; a repair or an "
    "improvement with no code is a buggy node",
)
DIRECTIONS_CALL = CallSpec(
    "tree_directions",
    (),
    "a subgroup of each categorical covariate of the main program stands in for the directions",
)

_CONTRACT = TryArgs.model_fields["code"].description or ""
CODE_PROSE = f"""\
You write analysis code for one hypothesis of a research plan. The code runs in a sandbox on the
exploration rows only. You never see a data row, an estimate or a p-value, and you cannot ask for
one: the runner computes every number. {_CONTRACT}

Answer by calling finish with note (one sentence with no digit: what this code does differently),
code (the whole program, no markdown fence) and extra_columns (the columns of the table beyond the
program's own that the code reads; empty when it reads none).

The task lists must_define: every function in it has to be in the code, or the answer is sent
back. A draft, a repair and an improvement are scored on held-out folds first, with the hooks, and
only then run for the estimate with analyze; a repair or an improvement of an approach that ran
keeps all of them, even when it changes only the estimate.

The task says what to write: a new approach (differ in kind from the approaches tried: the model
class of the outcome or exposure model, the handling of the covariates), a repair of code that
failed (the task gives the code and the error type and phase), an improvement of code that ran (the
task gives held-out diagnostics only and the claim type of the hypothesis; never chase an effect:
for a prediction claim improve the held-out fit; for any other claim keep the estimand and the
adjustment set of the plan and write a better test of it: identification, stability across
specifications, and the diagnostics of the parent such as convergence, failed folds, overlap and
balance, not a lower held-out error), a direction (a modifier, a subgroup or another outcome) or a
sensitivity variant (change one assumption). A direction may test a rival (the task gives its
statement and columns: compute what the rival says the claim's pattern would be if it were true,
for example the estimate with its columns held fixed or its own predicted relation), run a
negative control (the exposure on a column it cannot affect: an association there says the design
carries a bias), or follow a signal (read purpose). For a direction or a variant only
analyze(frame) is required."""
DIRECTION_PROSE = """\
You choose directions to explore for the hypotheses of a research plan: a subgroup (the effect
within one level or range of a column), a modifier (whether a column changes the effect) or an
outcome (the same exposure on another outcome column). Choose each for a scientific reason from the
plan and the column meanings. A rival explanation of a hypothesis that the task lists may be a
direction of its own (kind rival, with its place in the rivals of the hypothesis), and so may a
negative control. You have seen no result. A direction names the columns it reads, from
the list the task gives. Answer by calling finish with directions."""


class CodeAnswer(BaseModel):
    note: str = Field("", max_length=400)
    code: str = Field(min_length=1, max_length=200_000)
    extra_columns: list[str] = []


class DirectionList(BaseModel):
    directions: list[Direction] = []


def required_functions(program: dict[str, Any], scored: bool) -> list[str]:
    """The functions the code must define: ``analyze`` always, and when the sandbox scores the
    code first (``scored``) the outcome hooks, and the exposure hooks when the program has an
    exposure."""
    names: list[str] = []
    if scored:
        names += ["fit_outcome", "predict_outcome"]
        if search._first(program.get("exposure")) is not None:
            names += ["fit_exposure", "predict_exposure"]
    return [*names, "analyze"]


def _defined(code: str) -> set[str]:
    try:
        parsed = ast.parse(code)
    except (SyntaxError, ValueError):
        return set()
    return {
        n.name for n in ast.walk(parsed) if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef)
    }


def _check_code(required: list[str]):
    def check(answer: CodeAnswer, trace: Any) -> list[str]:
        have = _defined(answer.code)
        return [f"the code must define {name}" for name in required if name not in have]

    return check


def _unfenced(code: str) -> str:
    text = code.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else ""
        text = text.rsplit("```", 1)[0]
    return text.strip()


# -- a standard model ------------------------------------------------------------------------------

_TEMPLATE = """\
import numpy as np
import pandas as pd
import statsmodels.api as sm

OUTCOME = __OUTCOME__
EXPOSURE = __EXPOSURE__
COVARIATES = __COVARIATES__
SUBSET = __SUBSET__
TRIM = __TRIM__


def _numeric(column):
    return pd.api.types.is_numeric_dtype(column) and not pd.api.types.is_bool_dtype(column)


def _encode(column):
    if _numeric(column) or pd.api.types.is_bool_dtype(column):
        return column.astype(float)
    levels = sorted(column.astype(str).unique())
    return (column.astype(str) == levels[-1]).astype(float)


def _complete(frame):
    return frame.dropna(subset=[OUTCOME, EXPOSURE] + COVARIATES)


def _clean(frame):
    d = _complete(frame)
    if SUBSET is not None:
        d = d[d[SUBSET[0]].astype(str) == SUBSET[1]]
    if TRIM and _numeric(d[OUTCOME]) and d[OUTCOME].nunique() > 2:
        lo, hi = d[OUTCOME].quantile([0.01, 0.99])
        d = d[(d[OUTCOME] >= lo) & (d[OUTCOME] <= hi)]
    return d


def _design(d, with_exposure):
    parts = []
    if with_exposure:
        parts.append(_encode(d[EXPOSURE]).rename("exposure"))
    for name in COVARIATES:
        column = d[name]
        if _numeric(column):
            parts.append(column.astype(float).rename(name))
        else:
            dummies = pd.get_dummies(column.astype(str), prefix=name, drop_first=True, dtype=float)
            parts.append(dummies)
    x = pd.concat(parts, axis=1) if parts else pd.DataFrame(index=d.index)
    x.insert(0, "const", 1.0)
    return x


def fit_outcome(train):
    d = _complete(train)
    x = _design(d, True)
    return {"model": sm.OLS(_encode(d[OUTCOME]), x).fit(), "columns": list(x.columns)}


def predict_outcome(model, test):
    x = _design(test, True).reindex(columns=model["columns"], fill_value=0.0).fillna(0.0)
    return np.asarray(model["model"].predict(x), dtype=float)


def fit_exposure(train):
    d = _complete(train)
    x = _design(d, False)
    z = _encode(d[EXPOSURE])
    logit = sorted(z.unique()) == [0.0, 1.0]
    try:
        fitted = sm.Logit(z, x).fit(disp=0) if logit else sm.OLS(z, x).fit()
    except Exception:
        fitted, logit = sm.OLS(z, x).fit(), False
    return {"model": fitted, "columns": list(x.columns), "logit": logit}


def predict_exposure(model, test):
    x = _design(test, False).reindex(columns=model["columns"], fill_value=0.0).fillna(0.0)
    return np.asarray(model["model"].predict(x), dtype=float)


def analyze(frame):
    d = _clean(frame)
    x = _design(d, True)
    fitted = sm.OLS(_encode(d[OUTCOME]), x).fit(cov_type="HC3")
    low, high = fitted.conf_int(0.05).loc["exposure"]
    low90, high90 = fitted.conf_int(0.10).loc["exposure"]
    return {
        "value": float(fitted.params["exposure"]),
        "ci_low": float(low),
        "ci_high": float(high),
        "ci90_low": float(low90),
        "ci90_high": float(high90),
        "p_value": float(fitted.pvalues["exposure"]),
        "n_used": int(len(d)),
    }
"""


def _first(value: Any) -> str | None:
    if isinstance(value, list):
        return str(value[0]) if value else None
    return None if value is None else str(value)


def template_code(
    program: dict[str, Any],
    *,
    covariates: list[str] | None = None,
    subset: tuple[str, str] | None = None,
    trim: bool = False,
) -> str | None:
    """A standard linear model of the program (the effect of the exposure on the outcome, robust
    standard errors) as code for the sandbox; None when the program has no exposure or outcome."""
    outcome, exposure = _first(program.get("outcome")), _first(program.get("exposure"))
    if outcome is None or exposure is None:
        return None
    chosen = list(program.get("covariates") or []) if covariates is None else covariates
    chosen = [c for c in chosen if c not in (outcome, exposure)]
    return (
        _TEMPLATE.replace("__OUTCOME__", repr(outcome))
        .replace("__EXPOSURE__", repr(exposure))
        .replace("__COVARIATES__", repr(chosen))
        .replace("__SUBSET__", repr(subset))
        .replace("__TRIM__", repr(trim))
    )


def _variant(program: dict[str, Any], number: int) -> tuple[str | None, str]:
    """The code and note of the ``number``-th standard variant: adjusted, unadjusted, trimmed
    outcome, unadjusted and trimmed."""
    kinds = [
        ({}, "linear model with the plan's covariates"),
        ({"covariates": []}, "linear model with no covariates"),
        ({"trim": True}, "linear model with the outcome trimmed at the 1st and 99th percentile"),
        (
            {"covariates": [], "trim": True},
            "linear model with no covariates and the outcome trimmed",
        ),
    ]
    options, note = kinds[number % len(kinds)]
    return template_code(program, **options), note


# -- running a node --------------------------------------------------------------------------------


def _hypothesis(ws: Workspace, hid: str) -> dict[str, Any]:
    found = hypothesis_of(plan_of(ws), hid)
    if found is None:
        raise ValueError(f"{hid} is not a hypothesis of the plan")
    return found


def _error_text(error: dict[str, Any], scoring: bool = False) -> str:
    """The exception type, phase and line of the code of a failed node, with the module a failed
    import named: the text the repair prompt shows, so the repair goes to the line that failed and
    drops or replaces that module. A line is a place in the agent's own code, no value of the
    data. While the fit hooks are scored the harness calls no analyze, so the text names the
    hooks instead of the analyze phase."""
    phase = "fit hooks" if scoring and error.get("phase") == "analyze" else error.get("phase")
    text = f"{error.get('type')} in the {phase} phase"
    if isinstance(line := error.get("line"), int):
        text += f" at line {line} of the code"
    if hook := error.get("hook"):
        return f"{text} (the code defines no {hook} function)"
    missing = error.get("type") == "ModuleNotFoundError"
    if module := error.get("module"):
        text += f" (module {module} {'is not in the sandbox image' if missing else 'failed'})"
    elif missing:  # the runner names only the modules on its list
        text += " (a module that is not in the sandbox image)"
    return text


#: The registry diagnostics that leave no usable estimate when they are bad.
UNUSABLE_CHECKS = ("not_converged", "separation")


def _fail(node: dict[str, Any], text: str, reason: str | None = None) -> None:
    node.update(ok=False, error=text, reason=reason, cause=None)


def _record_estimate(node: dict[str, Any], estimate: dict[str, Any], p_value: float | None) -> None:
    kept = {k: estimate.get(k) for k in ("value", "ci_low", "ci_high", "n_used")}
    p_raw = p_value if p_value is not None else tree.wald_p(estimate)
    if p_raw is None or not all(isinstance(kept[k], int | float) for k in kept):
        _fail(node, "no usable estimate")
        return
    node.update(ok=True, error=None, reason=None, cause=None, estimate=kept, p_raw=float(p_raw))


def _seed(node_id: str) -> int:
    return int(hashlib.sha256(node_id.encode()).hexdigest()[:8], 16)


def _run_registry(ctx: RunContext, ws: Workspace, node: dict[str, Any]) -> None:
    """The plan's program on the exploration rows through the registry, with its own p-value."""
    hypothesis = _hypothesis(ws, node["hypothesis_id"])
    program = IndexedExperiment.model_validate(node["program"] or hypothesis["program"])
    found = held(ctx, ws)
    card = card_for(ctx, ws, node["hypothesis_id"], list(program.covariates))
    keep = part_rows(found.labels, tree.state(ws)["rows"]["part"])
    result = program_result(
        program,
        card,
        found.primary,
        keep,
        _seed(node["node_id"]),
        limits_of(ws).permutation_k,
        kind=FORK,
    )
    estimate = result.get("estimate")
    if estimate is None:
        _fail(node, "not computed by the registry")
        return
    bad = [
        str(d.get("check"))
        for d in result.get("diagnostics") or []
        if isinstance(d, dict) and d.get("bad")
    ]
    node["diagnostics"] = {"flagged": len(bad)}
    # a fit that did not converge or separated gives no estimate to read; other flagged checks
    # only qualify one
    if unusable := next((c for c in bad if c in UNUSABLE_CHECKS), None):
        _fail(node, f"unusable estimate: {unusable}", f"unusable_estimate:{unusable}")
        return
    _record_estimate(node, estimate, estimate.get("p_value"))


def _job_failed(node: dict[str, Any], ran: dict[str, Any], scoring: bool = False) -> bool:
    """Whether a runner job ended without a result; the node then carries why."""
    status = ran["status"]
    if status == search.ERROR:
        _fail(node, _error_text(ran["error"], scoring))
    elif status == search.BUSY:
        _fail(node, "not computed: sandbox_unavailable", f"{tree.NOT_COMPUTED}sandbox_unavailable")
    elif status == search.NOT_COMPUTED and ran.get("reason") == NO_RUNNER:
        _fail(node, NO_RUNNER_ERROR, NO_RUNNER_REASON)
    elif status == search.NOT_COMPUTED:
        lacking = ran.get("missing")
        named = f" (the file has no column {', '.join(lacking)})" if lacking else ""
        _fail(
            node,
            f"not computed: {ran.get('reason')}{named}{search.cause_facts(ran.get('cause'))}",
            f"{tree.NOT_COMPUTED}{ran.get('reason')}",
        )
        node["cause"] = ran.get("cause")
    else:
        return False
    return True


def _run_job(ctx: RunContext, request: Any, settings: Any) -> Any:
    """One job of the tree. The wait counts from the claim by a runner and a job queued behind
    others keeps its place for ``search_queue_seconds``; with no runner online it fails at once,
    because the tree cannot wait for one."""
    return ctx.run_job_blocking(
        request,
        timeout_seconds=search.job_wait(settings),
        on_offline="fail",
        queued_timeout_seconds=settings.search_queue_seconds,
    )


def _run_code(ctx: RunContext, ws: Workspace, node: dict[str, Any], scored: bool) -> None:
    """The node's code in the sandbox on the exploration rows: the held-out diagnostics when
    ``scored`` (the fit that ranks it), then the estimate."""
    settings = limits_of(ws)
    program = _hypothesis(ws, node["hypothesis_id"])["program"]
    extra = tuple(node["extra_columns"])
    if scored:
        request = search._request(ctx, ws, program, node["code"], "search", extra)
        fit = search.classify(_run_job(ctx, request, settings), settings)
        node["fit"] = fit
        if _job_failed(node, fit, scoring=True):
            return
        if fit["status"] == search.SCORED:
            node["diagnostics"] = fit["diagnostics"]
    request = search._request(ctx, ws, program, node["code"], "explore", extra)
    ran = search.classify_estimate(_run_job(ctx, request, settings))
    if _job_failed(node, ran):
        return
    _record_estimate(node, ran["estimate"], None)


def _public(ws: Workspace, node_id: str) -> dict[str, Any]:
    found = next(n for n in tree.resolved(ws) if n["node_id"] == node_id)
    try:
        from logos_contract.tree import TreeNode

        return TreeNode.model_validate(found).model_dump(mode="json")
    except (ImportError, ValueError):
        return found


def _announce(ctx: RunContext, ws: Workspace, node_id: str) -> None:
    public = _public(ws, node_id)
    found = tree.state(ws)
    node = tree.node_of(found, node_id)
    said = tree.narration_of(public, node, found) if node is not None else public["line"]
    ctx.emit(NODE_ADDED, public, said[:240] or node_id, check=False)


def _store(ws: Workspace, node: dict[str, Any]) -> None:
    found = tree.state(ws)
    nodes = found["nodes"]
    for i, old in enumerate(nodes):
        if old["node_id"] == node["node_id"]:
            nodes[i] = node
            break
    else:
        nodes.append(node)
    tree.save(ws, found)


def _execute(ctx: RunContext, ws: Workspace, node: dict[str, Any]) -> None:
    """Run a node and store it. A failure of any kind is the node's error, never the tree's."""
    try:
        if node["approach"] == REGISTRY:
            _run_registry(ctx, ws, node)
        else:
            _run_code(ctx, ws, node, node["stage"] in (INITIAL, TUNE))
    except RunInterrupted:
        raise
    except Exception as error:  # noqa: BLE001  # a failed node is data and the tree goes on
        _fail(node, f"{type(error).__name__} in the tree step")
    node["ran"] = True
    node["at"] = now()
    if node["kind"] == DEBUG and not node["ok"] and node["reason"] is None:
        parent = tree.node_of(tree.state(ws), node["parent_id"]) if node["parent_id"] else None
        if parent is not None and parent["error"] and parent["error"] == node["error"]:
            node["reason"] = SAME_FAILURE
    _store(ws, node)
    if node["reason"] == NO_RUNNER_REASON:
        _state_no_runner(ws)
    _announce(ctx, ws, node["node_id"])


def _no_runner(found: dict[str, Any]) -> bool:
    """Whether a node of this tree found no runner online: no other own-code node is tried."""
    return NO_RUNNER_LIMIT in found["limits"]


def _state_no_runner(ws: Workspace) -> None:
    found = tree.state(ws)
    if not _no_runner(found):
        found["limits"].append(NO_RUNNER_LIMIT)
        tree.save(ws, found)


# -- what the model is asked ----------------------------------------------------------------------


def _columns_known(ws: Workspace) -> dict[str, str]:
    rows = (ws.get("snapshot") or {}).get("dictionary") or []
    return {
        str(r["column"]): str(r.get("meaning") or "")[:_MAX_MEANING]
        for r in rows
        if r.get("column")
    }


def _program_view(hypothesis: dict[str, Any]) -> dict[str, Any]:
    program = hypothesis["program"]
    return {
        "hypothesis_id": hypothesis["id"],
        "statement": hypothesis.get("statement"),
        "outcome": program.get("outcome"),
        "exposure": program.get("exposure"),
        "covariates": program.get("covariates"),
        "family": program.get("family"),
        "population": program.get("population"),
        "rivals": [
            {"number": i, "statement": r.get("statement"), "columns": r.get("columns")}
            for i, r in enumerate(hypothesis.get("rivals") or [], start=1)
        ],
    }


def _tried(found: dict[str, Any], hid: str | None) -> list[dict[str, Any]]:
    """What was tried for the hypothesis: how and whether it ran, never a number."""
    rows = [
        {
            "id": n["node_id"],
            "stage": n["stage"],
            "approach": n["approach"],
            "note": n["note"],
            "ran_ok": n["ok"] if n["ran"] else None,
            "direction": (n["direction"] or {}).get("title"),
        }
        for n in found["nodes"]
        if hid is None or n["hypothesis_id"] == hid
    ]
    return rows[-_TRIED_SHOWN:]


def _ask_code(
    ctx: RunContext, ws: Workspace, key: str, task: dict[str, Any], required: list[str]
) -> CodeAnswer | None:
    """One model call for code; None when no answer passes, so the caller's fallback stands. The
    answer must define the ``required`` functions, which the task names."""
    task["language"] = NAMES.get(ctx.language, "English")
    task["must_define"] = required
    try:
        result = call_blocking(
            ctx,
            CODE_CALL,
            system=CODE_PROSE,
            role="stage",
            task=json.dumps(task, ensure_ascii=False, default=str),
            finish=Finish(CodeAnswer, _check_code(required)),
            repairs=1,
            key=f"tree-{key}",
        )
    except RunInterrupted:
        raise
    except Exception:  # noqa: BLE001  # the fallback of the step stands in for the model
        return None
    if result is None or result.output is None:
        return None
    answer: CodeAnswer = result.output
    return answer.model_copy(update={"code": _unfenced(answer.code)})


def _task(
    ws: Workspace,
    found: dict[str, Any],
    op: str,
    hid: str,
    *,
    parent: dict[str, Any] | None = None,
    direction: dict[str, Any] | None = None,
    number: int = 0,
) -> dict[str, Any]:
    task: dict[str, Any] = {
        "task": op,
        "hypothesis": _program_view(_hypothesis(ws, hid)),
        "claim_type": _hypothesis(ws, hid).get("claim_type"),
        "tried": _tried(found, hid),
        "approach_number": number,
    }
    if direction is not None:
        keys = ("kind", "title", "columns", "purpose", "would_change")
        task["direction"] = {k: direction[k] for k in keys if k in direction}
        if rival := rival_of(ws, hid, direction.get("rival")):
            task["direction"]["rival"] = {
                k: rival[k] for k in ("kind", "statement", "columns") if k in rival
            }
        known = _columns_known(ws)
        task["columns"] = dict(list(known.items())[:_MAX_COLUMNS])
    if parent is not None:
        task["parent"] = {
            "code": parent["code"],
            "error": parent["error"],
            "held_out_fit": parent["diagnostics"] if op == IMPROVE else None,
        }
        if parent["code"] is None:
            task["parent"]["program"] = parent["program"] or _hypothesis(ws, hid)["program"]
    return task


def _depth(found: dict[str, Any], node: dict[str, Any]) -> int:
    depth = 0
    while node["kind"] == DEBUG and node["parent_id"]:
        depth += 1
        node = tree.node_of(found, node["parent_id"]) or {"kind": DRAFT}
    return depth


# -- one step of a stage ---------------------------------------------------------------------------


def _node_with_code(
    ctx: RunContext,
    ws: Workspace,
    found: dict[str, Any],
    node: dict[str, Any],
    op: str,
    parent: dict[str, Any] | None,
    number: int,
    fallback: tuple[str | None, str] = (None, ""),
) -> dict[str, Any]:
    """Fill ``node`` with the model's code, else the fallback code, else mark it buggy with no
    code. A code that already ran for the hypothesis is a duplicate and never runs twice."""
    hid = node["hypothesis_id"]
    answer = _ask_code(
        ctx,
        ws,
        node["node_id"],
        _task(ws, found, op, hid, parent=parent, direction=node["direction"], number=number),
        required_functions(_hypothesis(ws, hid)["program"], node["stage"] in (INITIAL, TUNE)),
    )
    if answer is not None:
        known = _columns_known(ws)
        extra = [c for c in dict.fromkeys(answer.extra_columns) if c in known]
        node.update(
            code=answer.code, note=answer.note, extra_columns=[*node["extra_columns"], *extra]
        )
        node["extra_columns"] = list(dict.fromkeys(node["extra_columns"]))
    elif fallback[0] is not None:
        node.update(code=fallback[0], note=fallback[1], approach=TEMPLATE)
    if node["code"] is None or not _parses(node["code"]):
        _fail(node, tree.NO_CODE, NO_CODE_REASON)
        node["ran"] = True
        return node
    node["code_sha256"] = search.sha256_of(node["code"])
    twin = next(
        (
            n
            for n in found["nodes"]
            if n["code_sha256"] == node["code_sha256"]
            and n["hypothesis_id"] == hid
            and n["node_id"] != node["node_id"]
        ),
        None,
    )
    if twin is not None:
        _fail(node, f"the same code ran as {twin['node_id']}", DUPLICATE)
        node["ran"] = True
    return node


def _parses(code: str) -> bool:
    try:
        ast.parse(code)
    except (SyntaxError, ValueError):
        return False
    return True


def _make(
    ctx: RunContext,
    ws: Workspace,
    stage: str,
    action: dict[str, Any],
) -> None:
    """Make one node of an action and run it (a node that has no code or repeats one is stored
    unrun, as buggy)."""
    found = tree.state(ws)
    op, hid = action["op"], action["hid"]
    parent = tree.node_of(found, action["parent"]) if action.get("parent") else None
    if op == DIRECTION:
        node = tree.node_of(found, action["node_id"])
        parent_node, number, fallback = None, 0, (None, "")
        if node["direction"].get("template"):
            col, level = node["direction"]["template"]
            program = _hypothesis(ws, hid)["program"]
            fallback = (
                template_code(program, subset=(col, level)),
                f"{col} = {level}, standard linear model",
            )
    else:
        program = _hypothesis(ws, hid)["program"]
        number = action.get("variant", 0)
        if op == DRAFT and number == 0 and program.get("family"):
            node = tree.new_node(
                found, stage=stage, kind=DRAFT, hypothesis_id=hid, approach=REGISTRY
            )
            node["program"] = None
            _execute(ctx, ws, node)
            return
        kind = {DEBUG: DEBUG, IMPROVE: IMPROVE, DRAFT: DRAFT, ROBUSTNESS: ROBUSTNESS}[op]
        parent_id = parent["node_id"] if parent else None
        node = tree.new_node(
            found, stage=stage, kind=kind, hypothesis_id=hid, parent_id=parent_id, approach=CODE
        )
        if parent is not None and op == DEBUG:
            node["direction"] = parent["direction"]
            node["extra_columns"] = list(parent["extra_columns"])
        parent_node = parent
        fallback = (
            _variant(program, max(0, number - 1)) if op in (DRAFT, ROBUSTNESS) else (None, "")
        )
    if op == DIRECTION:
        parent_node = None
    node = _node_with_code(ctx, ws, found, node, op, parent_node, number, fallback)
    if node["ran"]:  # no code, or a repeat: stored as buggy without a run
        node["at"] = now()
        _store(ws, node)
        _announce(ctx, ws, node["node_id"])
        return
    _execute(ctx, ws, node)


def _buggy_leaves(found: dict[str, Any], stage: str, depth_cap: int) -> list[dict[str, Any]]:
    """Nodes of the stage that failed and can still be repaired: not repaired yet, code to repair,
    no reason that rules a repair out, and fewer than ``depth_cap`` tries in a row behind them."""
    parents = {n["parent_id"] for n in found["nodes"] if n["parent_id"]}
    return [
        n
        for n in found["nodes"]
        if n["stage"] == stage
        and n["ran"]
        and not n["ok"]
        and n["reason"] is None
        and n["code"] is not None
        and n["node_id"] not in parents
        and _depth(found, n) < depth_cap
    ]


def repairable(ws: Workspace, stage: str) -> set[str]:
    """The ids of the buggy nodes of a stage the Engineer may still repair."""
    leaves = _buggy_leaves(tree.state(ws), stage, limits_of(ws).tree_max_debug_depth)
    return {n["node_id"] for n in leaves}


def missing_input(ws: Workspace, stage: str) -> str | None:
    """Why a stage cannot start yet: tune improves, and robust forks, a node that ran."""
    found, settings = tree.state(ws), limits_of(ws)
    hypotheses = [h["id"] for h in plan_of(ws).hypotheses]
    if stage == TUNE and not any(tree.best_of(found, h, settings) for h in hypotheses):
        return "tune improves a node that ran with a held-out fit: draft first"
    if stage == ROBUST and not any(tree.robust_anchor(found, h, settings) for h in hypotheses):
        return "robust forks a node that ran: draft first"
    return None


def _next(ws: Workspace, stage: str, repairs: list[str]) -> dict[str, Any] | None:
    """The next step of a stage, or None when no step is possible now. A repair is a buggy leaf
    the Engineer named; code never picks one."""
    found, settings = tree.state(ws), limits_of(ws)
    hypotheses = [h["id"] for h in plan_of(ws).hypotheses]
    leaves = _buggy_leaves(found, stage, settings.tree_max_debug_depth)
    if _no_runner(found):  # only the registry's own draft of each hypothesis can still run
        if stage != INITIAL:
            return None
        for hid in hypotheses:
            nodes = [n for n in found["nodes"] if n["stage"] == stage and n["hypothesis_id"] == hid]
            if not nodes and _hypothesis(ws, hid)["program"].get("family"):
                return {"op": DRAFT, "hid": hid, "variant": 0}
        return None

    for node_id in repairs:
        if leaf := next((n for n in leaves if n["node_id"] == node_id), None):
            return {"op": DEBUG, "hid": leaf["hypothesis_id"], "parent": leaf["node_id"]}

    mine = [n for n in found["nodes"] if n["stage"] == stage]
    if stage == INITIAL:
        needy = []
        for hid in hypotheses:
            nodes = [n for n in mine if n["hypothesis_id"] == hid]
            drafts = sum(n["kind"] == DRAFT for n in nodes)
            needy.append((any(n["ok"] for n in nodes), len(nodes), hid, drafts))
        _, _, hid, drafts = min(needy)
        return {"op": DRAFT, "hid": hid, "variant": drafts}
    if stage == TUNE:
        best = {
            hid: b for hid in hypotheses if (b := tree.best_of(found, hid, settings)) is not None
        }
        if not best:
            return None
        hid = min(best, key=lambda h: (sum(n["hypothesis_id"] == h for n in mine), h))
        return {"op": IMPROVE, "hid": hid, "parent": best[hid]["node_id"]}
    if stage == EXPLORE:
        waiting = next((n for n in mine if not n["ran"]), None)
        if waiting is None:
            return None
        return {"op": DIRECTION, "hid": waiting["hypothesis_id"], "node_id": waiting["node_id"]}
    targets = [b for h in hypotheses if (b := tree.robust_anchor(found, h, settings)) is not None]
    if not targets:
        return None
    share = math.ceil(limits_of(ws).tree_robust_max_nodes / len(targets))
    counts = {
        t["node_id"]: sum(n["parent_id"] == t["node_id"] and n["kind"] == ROBUSTNESS for n in mine)
        for t in targets
    }
    target = min(targets, key=lambda t: (counts[t["node_id"]], t["index"]))
    if counts[target["node_id"]] >= share:
        return None
    return {
        "op": ROBUSTNESS,
        "hid": target["hypothesis_id"],
        "parent": target["node_id"],
        "variant": counts[target["node_id"]] + 1,
    }


# -- the directions of the explore stage -----------------------------------------------------------


def _subgroup_directions(
    ctx: RunContext, ws: Workspace, hid: str, most: int
) -> list[dict[str, Any]]:
    """A subgroup for each level of each categorical covariate of the main program, from the
    exploration rows' own level counts: the fixed directions when no model answers."""
    program = _hypothesis(ws, hid)["program"]
    found = held(ctx, ws)
    keep = part_rows(found.labels, tree.state(ws)["rows"]["part"])
    frame = found.primary[keep]
    floor = limits_of(ws).search_min_rows
    out: list[dict[str, Any]] = []
    for name in program.get("covariates") or []:
        if name not in frame.columns:
            continue
        column = frame[name]
        if column.dtype.kind in "if" and column.nunique() > 5:
            continue
        for level, count in column.astype(str).value_counts().items():
            if count >= floor and level != "nan":
                out.append(
                    {
                        "kind": "subgroup",
                        "title": f"{name} = {level}",
                        "columns": [name],
                        "template": [name, str(level)],
                    }
                )
    return out[:most]


#: How far the researcher approved the search of this round (the plan's ``explore_scope``):
#: ``narrow`` follows no direction beyond their question, ``wide`` follows directions on the
#: columns the plan's hypotheses name, ``free`` any column of the data, all within the caps.
SCOPES = ("narrow", "wide", "free")
DEFAULT_SCOPE = "wide"


def scope_of(ws: Workspace) -> str:
    """The approved scope of the search; a plan that states none, or a value no scope has, reads
    as ``DEFAULT_SCOPE``."""
    said = plan_of(ws).design_diagnosis.get("explore_scope")
    return said if said in SCOPES else DEFAULT_SCOPE


def _named_columns(ws: Workspace, known: dict[str, str]) -> dict[str, str]:
    """The columns of ``known`` that a hypothesis of the plan names (its program's exposure,
    outcome, covariates, filters...)."""
    named = json.dumps(plan_of(ws).hypotheses, default=str)
    return {c: m for c, m in known.items() if c in named}


def _propose(ctx: RunContext, ws: Workspace, cap: int) -> None:
    """Record the directions of the explore stage as open nodes, so an idea the cap leaves unrun
    stays visible. The model proposes them; the fixed subgroups stand in when it gives none."""
    found = tree.state(ws)
    if cap == 0 or any(n["stage"] == EXPLORE for n in found["nodes"]):
        return
    hypotheses = [h["id"] for h in plan_of(ws).hypotheses]
    each = math.ceil(cap / len(hypotheses)) + 1
    known = _columns_known(ws)
    if scope_of(ws) == "wide":
        known = _named_columns(ws, known)
    task = {
        "language": NAMES.get(ctx.language, "English"),
        "hypotheses": [_program_view(h) for h in plan_of(ws).hypotheses],
        "columns": dict(list(known.items())[:_MAX_COLUMNS]),
        "most_per_hypothesis": each,
        "tried": _tried(found, None),
    }
    proposed: list[dict[str, Any]] = []
    try:
        result = call_blocking(
            ctx,
            DIRECTIONS_CALL,
            system=DIRECTION_PROSE,
            role="stage",
            task=json.dumps(task, ensure_ascii=False, default=str),
            finish=Finish(DirectionList, lambda answer, trace: []),
            repairs=1,
            key="tree-directions",
        )
        if result is not None and result.output is not None:
            proposed = [d.model_dump() for d in result.output.directions]
    except RunInterrupted:
        raise
    except Exception:  # noqa: BLE001  # the fixed subgroups stand in for the model
        proposed = []
    by_hid: dict[str, list[dict[str, Any]]] = {h: [] for h in hypotheses}
    for item in proposed:
        if item["hypothesis_id"] in by_hid and len(by_hid[item["hypothesis_id"]]) < each:
            item["columns"] = [c for c in item["columns"] if c in known]
            by_hid[item["hypothesis_id"]].append({**item, "template": None})
    for hid in hypotheses:
        if not by_hid[hid]:
            try:
                by_hid[hid] = _subgroup_directions(ctx, ws, hid, each)
            except RunInterrupted:
                raise
            except Exception:  # noqa: BLE001  # no direction is a stated limit, not a failure
                by_hid[hid] = []
    ordered = [
        (hid, direction)
        for position in range(each)
        for hid in hypotheses
        if position < len(by_hid[hid])
        for direction in [by_hid[hid][position]]
    ]
    _open_directions(ctx, ws, ordered)


def _open_directions(
    ctx: RunContext, ws: Workspace, ordered: list[tuple[str, dict[str, Any]]]
) -> None:
    """Store each direction as an open node of the explore stage, under the best node of its
    hypothesis."""
    settings = limits_of(ws)
    for hid, direction in ordered:
        found = tree.state(ws)
        best = tree.best_of(found, hid, settings)
        node = tree.new_node(
            found,
            stage=EXPLORE,
            kind=DIRECTION,
            hypothesis_id=hid,
            parent_id=best["node_id"] if best else None,
        )
        node["direction"] = direction
        node["extra_columns"] = list(direction["columns"])
        _store(ws, node)
        _announce(ctx, ws, node["node_id"])


def rival_of(ws: Workspace, hid: str, number: int | None) -> dict[str, Any] | None:
    """The ``number``-th (1 is the first) rival the plan names for ``hid``; None without one."""
    rivals = (_hypothesis(ws, hid).get("rivals") or []) if number else []
    return dict(rivals[number - 1]) if number and 0 < number <= len(rivals) else None


def _rival_columns(ws: Workspace, hid: str, number: int | None) -> dict[str, str]:
    known = _columns_known(ws)
    named = (rival_of(ws, hid, number) or {}).get("columns") or []
    return {c: known[c] for c in named if c in known}


def add_directions(ctx: RunContext, ws: Workspace, given: list[Direction]) -> str | None:
    """Open the directions the Engineer chose for the explore stage; the refusal, or None when they
    are stored. Each names a hypothesis of the plan and columns of the table, and the explore
    stage's node cap bounds the directions of the whole tree."""
    found = tree.state(ws)
    cap = limits_of(ws).tree_explore_max_nodes
    if _no_runner(found):
        return f"{NO_RUNNER_LIMIT}: a direction runs own code, so none is opened"
    if (found["stages"].get(EXPLORE) or {}).get("done"):
        return "the explore stage has finished: its directions are fixed"
    narrow = scope_of(ws) == "narrow"
    if narrow and (beyond := [d for d in given if d.kind != "rival"]):
        return (
            "the researcher approved a narrow search: it follows their question only, so only a "
            f"direction that tests a rival of the plan is opened, not {beyond[0].title!r}"
        )
    have = sum(n["stage"] == EXPLORE for n in found["nodes"])
    if have + len(given) > cap:
        return (
            f"the explore stage holds at most {cap} directions and {have} are open or run: "
            f"give {max(0, cap - have)} or fewer"
        )
    hypotheses = {h["id"] for h in plan_of(ws).hypotheses}
    known = _columns_known(ws)
    if scope_of(ws) == "wide":
        known = _named_columns(ws, known)
    ordered: list[tuple[str, dict[str, Any]]] = []
    for item in given:
        if item.hypothesis_id not in hypotheses:
            return f"{item.hypothesis_id} is not a hypothesis of the plan"
        reachable = known
        if item.kind == "rival":
            if rival_of(ws, item.hypothesis_id, item.rival) is None:
                return f"{item.hypothesis_id} has no rival number {item.rival} in the plan"
            reachable = {**known, **_rival_columns(ws, item.hypothesis_id, item.rival)}
        elif item.kind == "negative_control":
            reachable = _columns_known(ws)  # the control is a column the plan does not name
        if missing := [c for c in item.columns if c not in reachable]:
            return f"{', '.join(missing)} is not a column of the table"
        ordered.append((item.hypothesis_id, {**item.model_dump(), "template": None}))
    _open_directions(ctx, ws, ordered)
    return None


# -- the stages ----------------------------------------------------------------------------------


def _run_stage(ctx: RunContext, ws: Workspace, stage: str, most: int, repairs: list[str]) -> bool:
    """Make up to ``most`` nodes of a stage, or until no step is possible or its cap is reached.
    Whether the stage is done: only its cap, a budget, finishes it; a stage with no step possible
    now stays open for the Engineer to come back to."""
    found = tree.state(ws)
    if (found["stages"].get(stage) or {}).get("done"):
        return True
    cap = getattr(limits_of(ws), f"tree_{stage}_max_nodes")
    # a narrow search proposes no direction of its own; the rivals of the plan the Engineer opens
    # still run, within the same budget
    if stage == EXPLORE and scope_of(ws) != "narrow" and not _no_runner(found):
        _propose(ctx, ws, cap)
    made = 0
    while True:
        ctx.checkpoint()
        spent = sum(n["stage"] == stage and n["ran"] for n in tree.state(ws)["nodes"])
        action = _next(ws, stage, repairs)
        if action is None:
            return False
        if spent >= cap:
            found = tree.state(ws)
            reason = f"stopped at the cap of {cap} nodes with work left"
            found["stages"][stage] = {"done": True, "reason": reason}
            tree.save(ws, found)
            return True
        if made >= most:
            return False
        _make(ctx, ws, stage, action)
        made += 1


def grow_stage(
    ctx: RunContext, ws: Workspace, stage: str, most: int, repairs: list[str] | None = None
) -> bool:
    """One call of ``grow_tree``: up to ``most`` nodes of ``stage``, repairing the buggy leaves the
    Engineer named in ``repairs``; the tree ends when every stage has spent its cap. A stage that
    raises ends there with its reason, as a failed node does, and never raises into the
    Engineer's turn. Whether the stage is done."""
    try:
        done = _run_stage(ctx, ws, stage, most, repairs or [])
    except RunInterrupted:
        raise
    except Exception as error:  # noqa: BLE001  # a stage that raises ends with its reason
        done = True
        found = tree.state(ws)
        found["stages"][stage] = {"done": True, "reason": f"stopped after {type(error).__name__}"}
        tree.save(ws, found)
    if all((tree.state(ws)["stages"].get(s) or {}).get("done") for s in STAGES):
        end_tree(ws)
    return done


def end_tree(ws: Workspace, reason: str = "") -> None:
    """Mark the tree ended. The stages that made no node are a limit the package states, with the
    Engineer's reason; a stage that made nodes was the Engineer's to stop."""
    found = tree.state(ws)
    unrun = [s for s in STAGES if not any(n["stage"] == s for n in found["nodes"])]
    if unrun:
        why = f"the Engineer ended the tree with no node in: {', '.join(unrun)}"
        found["limits"].append(f"{why}: {reason}" if reason else why)
    for stage in STAGES:
        if not (found["stages"].get(stage) or {}).get("done"):
            found["stages"][stage] = {"done": True, "reason": None}
    found["ended"] = now()
    tree.save(ws, found)


def start_tree(ctx: RunContext, ws: Workspace) -> None:
    """The prelude of an explore round: record the rows the tree reads and the run language. It
    makes no node: the Engineer grows the tree with ``grow_tree``. Nothing in a confirm round. A
    table that cannot be read ends the tree empty, with a stated limit."""
    if not explore_round(ws) or tree.ended(ws):
        return
    found = tree.state(ws)
    if found["rows"]:
        return
    try:
        data = held(ctx, ws)
        part = "exploration" if (data.labels == 0).any() else "all"
        found["rows"] = {"part": part, "n": int(part_rows(data.labels, part).sum())}
    except RunInterrupted:
        raise
    except Exception as error:  # noqa: BLE001  # no table is a stated limit; the tree ends empty
        found["limits"].append(f"the table could not be read ({type(error).__name__}); no node ran")
        found["ended"] = now()
        tree.save(ws, found)
        return
    found["language"] = ctx.language
    tree.save(ws, found)


# -- what an explore round publishes -------------------------------------------------------------


def confirm_only(step):
    """A step of the prelude that belongs to a confirm round: an explore round skips it."""

    def run(ctx: RunContext, ws: Workspace) -> None:
        if not explore_round(ws):
            step(ctx, ws)

    run.__name__ = getattr(step, "__name__", "step")
    return run


def gaps_for(confirm_gaps):
    return lambda ws: tree.gaps(ws) if explore_round(ws) else confirm_gaps(ws)


def output_for(confirm_build, explore_build=None):
    """An output of a confirm round, as ever; an explore round writes ``explore_build``'s, or
    nothing when it has none."""

    def build(ws: Workspace):
        if not explore_round(ws):
            return confirm_build(ws)
        return explore_build(ws) if explore_build is not None else None

    return build


def _labelled(text: str, ws: Workspace) -> str:
    """``text`` with the sentence that says the numbers are exploratory under its title."""
    title, _, rest = text.partition("\n")
    return f"{title}\n\n{say('f_exploratory', ws.ctx.language)}\n{rest}"


def build_records(ws: Workspace) -> dict[str, Any]:
    """``records.json`` of an explore round: no confirmatory record, and the findings the researcher
    chose to confirm when there are any."""
    empty = EvidenceRecords(engine_run_id=ws.ctx.run_id)
    return handoff.with_choice(empty.model_dump(mode="json", by_alias=True), ws)


def build_results_md(ws: Workspace) -> str:
    """``results.md`` of an explore round: the record of the search, labelled exploratory."""
    split = snapshot_of(ws).split
    text = results_md(build_bundle(ws), plan_of(ws), split, None, ws.ctx.language)
    return _labelled(text, ws)


def build_finding_md(ws: Workspace) -> str:
    """``finding.md`` of an explore round: the search in words and what it kept, labelled
    exploratory; a search that kept nothing says so, so the page is never empty."""
    bundle = build_bundle(ws).model_dump(mode="json", by_alias=True)
    text = finding_markdown(bundle, ws.ctx.language) or ""
    if not tree.tree_summary(ws)["kept"]:
        text = f"{text.rstrip()}\n\n{say('f_no_tree_nodes', ws.ctx.language)}\n"
    return _labelled(text, ws)


def build_bundle(ws: Workspace):
    """The bundle: the confirm round's as ever; an explore round's holds the tree, the ledger and
    what it was built on, with no verdict and no confirmatory result."""
    if not explore_round(ws):
        return handoff.build_bundle(ws)
    plan, snapshot = plan_of(ws), snapshot_of(ws)
    fields: dict[str, Any] = {
        "id": handoff.BUNDLE_ID,
        "version": ws.ctx.request.round,
        "pinned": {snapshot.id: content_hash(snapshot), plan.id: content_hash(plan)},
        "ledger": research_ledger.carry(ws),
    }
    if "research_tree" in EvidenceBundle.model_fields:
        fields["research_tree"] = tree.research_tree(ws)
    return EvidenceBundle(**fields)


def tree_json(ws: Workspace):
    return tree.research_tree(ws) if explore_round(ws) else None


def tree_markdown(ws: Workspace):
    return tree.render_md(ws) if explore_round(ws) else None


def shown(ws: Workspace, record: Any) -> Any:
    """What an agent reads of the tree: the nodes as the contract states them, no code."""
    return tree.research_tree(ws)
