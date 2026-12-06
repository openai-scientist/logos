"""The experiment tree of an explore round: on the exploration rows alone, the nodes the Engineer
makes with ``analyze`` (``tools/analyze.py``) are stored as a tree, and nothing is unsealed. The
Engineer picks each analysis, in any order and as many as its budget allows; code runs it, counts
every test and keeps what a node is.

A node is the plan's program through the registry (its own p-value) or analysis code the Engineer
wrote and the runner ran in the sandbox on the exploration rows. A node that crashes, times out, is
refused or has no estimate is a buggy node that keeps its error type and phase. A node the runner
did not compute for a cause outside its code (a disclosure or split boundary, too few rows, an
unavailable sandbox) is not buggy: it keeps the reason ``not_computed:<why>`` and is counted apart.

Every estimate is the runner's (analysis code) or the registry's (the plan's program). A p-value the
runner does not return is derived by code from the 95% interval. Every test is counted and the
adjusted p is Benjamini-Hochberg over the whole tree (``tree.resolved``). The tree lives in the
workspace object ``tree``; a stopped run goes on from the nodes already stored."""

from __future__ import annotations

import ast
import hashlib
import re
from typing import Any

from logos_contract.artifacts import IndexedExperiment
from logos_contract.artifacts.evidence import EvidenceRecords
from logos_contract.events import EXPLORATION_NODE_ADDED
from logos_contract.handoff import EvidenceBundle, content_hash
from logos_contract.jobs import INPUT_VERSION
from logos_engine import RunContext, research_ledger
from logos_engine.ask_text import show_marks
from logos_engine.context import RunInterrupted
from logos_engine.decisions import of_workspace
from logos_engine.harness import Workspace
from logos_engine.jobs import NO_RUNNER

from logos_execution import branches, handoff, quantity, rivals, search, tree
from logos_execution.data.results import DIAGNOSTIC_MEASURES, FORK, program_result
from logos_execution.data.tables import part_rows
from logos_execution.names import ENGINE_KEY, TREE
from logos_execution.report.finding_md import finding_markdown
from logos_execution.report.render import results_md
from logos_execution.report_words import say
from logos_execution.tree import (
    CODE,
    DEBUG,
    DRAFT,
    IMPROVE,
    INITIAL,
    REGISTRY,
    ROBUST,
    ROBUSTNESS,
    TUNE,
    explore_round,
)
from logos_execution.workspace import (
    all_rows_chosen,
    card_for_program,
    held,
    hypothesis_of,
    limits_of,
    mapping,
    now,
    plan_of,
    snapshot_of,
)

NODE_ADDED = f"{ENGINE_KEY}.{EXPLORATION_NODE_ADDED}"
TREE_FILE, TREE_MD_FILE = "research_tree.json", "research_tree.md"
TREE_SCHEMA = TREE
TREE_MD_SCHEMA = f"{ENGINE_KEY}.research_tree_markdown/v1"
DUPLICATE = "duplicate"
#: A debug that failed with the very error of the code it repaired: the branch stops, and the
#: Engineer reads this reason beside the error.
SAME_FAILURE = "same_failure_twice"
#: A node whose code could not run because no runner is online: the reason code, the node's error
#: and the limit the tree states once. Debugging cannot fix a missing runner, so the Engineer goes
#: on with registry programs only.
NO_RUNNER_REASON = "no_runner"
NO_RUNNER_ERROR = "no runner online to run own code"
NO_RUNNER_LIMIT = "own-code approaches not tried: no runner online"
STOPPED = "the Engineer stopped the investigation"
_REF = re.compile(r"\{\{ref:[^}]*\}\}")
_EMPTY_PARENS = re.compile(r"\s*\(\s*[,;\s]*\)")  # what a removed reference leaves behind
_MAX_MEANING = 80

# -- running a node --------------------------------------------------------------------------------


def _hypothesis(ws: Workspace, hid: str) -> dict[str, Any]:
    found = hypothesis_of(plan_of(ws), hid)
    if found is None:
        raise ValueError(f"{hid} is not a hypothesis of the plan")
    return found


def _error_text(error: dict[str, Any], scoring: bool = False) -> str:
    """The exception type, phase and line of the code of a failed node, the exception's text with
    its numbers and quoted values already taken out by the runner, and the module a failed import
    named: the text the repair prompt shows, so the repair goes to the line that failed and drops
    or replaces that module. A line is a place in the agent's own code, no value of the
    data. While the fit hooks are scored the harness calls no analyze, so the text names the
    hooks instead of the analyze phase."""
    phase = "fit hooks" if scoring and error.get("phase") == "analyze" else error.get("phase")
    text = f"{error.get('type')} in the {phase} phase"
    if isinstance(line := error.get("line"), int):
        text += f" at line {line} of the code"
    elif error.get("message"):
        text += " (raised outside the code's own lines)"
    if message := error.get("message"):
        text += f": {message}"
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
    if isinstance(estimate.get("metric"), str):
        kept["metric"] = estimate["metric"]  # what the family's number is; code returns none
    node.update(ok=True, error=None, reason=None, cause=None, estimate=kept, p_raw=float(p_raw))


def _seed(node_id: str) -> int:
    return int(hashlib.sha256(node_id.encode()).hexdigest()[:8], 16)


def _run_registry(ctx: RunContext, ws: Workspace, node: dict[str, Any]) -> None:
    """The plan's program on the exploration rows through the registry, with its own p-value and
    the branches the plan registered for a fit that separates, as on the confirmation rows."""
    hypothesis = _hypothesis(ws, node["hypothesis_id"])
    program = IndexedExperiment.model_validate(node["program"] or hypothesis["program"])
    found = held(ctx, ws)
    card = card_for_program(ctx, ws, node["hypothesis_id"], program)
    keep = part_rows(found.labels, tree.state(ws)["rows"]["part"])
    result = program_result(
        program,
        card,
        found.primary,
        keep,
        _seed(node["node_id"]),
        limits_of(ws).permutation_k,
        kind=FORK,
        merge_rare_below=branches.separation_rows(plan_of(ws)),
    )
    estimate = result.get("estimate")
    if estimate is None:
        why = result.get("not_computed")
        if why in DIAGNOSTIC_MEASURES:  # a check the fit failed: say what it measures
            why = f"the {why} check failed ({DIAGNOSTIC_MEASURES[why]})"
        _fail(node, "not computed by the registry" + (f": {why}" if why else ""))
        return
    bad = [
        str(d.get("check"))
        for d in result.get("diagnostics") or []
        if isinstance(d, dict) and d.get("bad")
    ]
    node["diagnostics"] = {
        "flagged": len(bad),
        "checks": [
            {k: d.get(k) for k in ("check", "value", "bad", "measures")}
            for d in result.get("diagnostics") or []
            if isinstance(d, dict)
        ],
    }
    node["se_method"] = result.get("se_method")
    node["family_used"] = result.get("fallback")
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


def _state_empty_rows(ws: Workspace, hid: str, ran: dict[str, Any]) -> None:
    """A limit of the tree for each derived column the runner left empty in some rows: those rows
    are not in the analysis, and the package says how many."""
    with ws.exclusive():  # nodes of other hypotheses may be storing theirs at the same time
        found = tree.state(ws)
        for column, count in (ran.get("derived_empty") or {}).items():
            if count == 0:
                continue
            rows = (
                f"{count} of {ran['n_rows']}" if count is not None else f"a few of {ran['n_rows']}"
            )
            said = (
                f"{column} (derived for {hid}) is empty in {rows} exploration rows, where a "
                "source is missing or the ratio is undefined; those rows are not in an analysis "
                "that reads it"
            )
            if said not in found["limits"]:
                found["limits"].append(said)
        tree.save(ws, found)


def _run_code(ctx: RunContext, ws: Workspace, node: dict[str, Any], scored: bool) -> None:
    """The node's code in the sandbox on the exploration rows: the held-out diagnostics when
    ``scored`` (the fit that ranks it), then the estimate."""
    settings = limits_of(ws)
    program = _hypothesis(ws, node["hypothesis_id"])["program"]
    extra = tuple(node["extra_columns"])
    version = node.get("input_version")
    if scored:
        request = search._request(ctx, ws, program, node["code"], "search", extra, version)
        fit = search.classify(_run_job(ctx, request, settings), settings)
        node["fit"] = fit
        if _job_failed(node, fit, scoring=True):
            return
        if fit["status"] == search.SCORED:
            node["diagnostics"] = fit["diagnostics"]
    request = search._request(ctx, ws, program, node["code"], "explore", extra, version)
    ran = search.classify_estimate(_run_job(ctx, request, settings))
    if _job_failed(node, ran):
        return
    _state_empty_rows(ws, node["hypothesis_id"], ran)
    _record_estimate(node, ran["estimate"], ran["estimate"].get("p_value"))
    if ran["estimate"].get("p_value") is not None:
        node["p_from_code"] = True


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
    with ws.exclusive():  # read and write back with no other writer between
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
    if node["ok"]:
        try:
            node["quantity"] = _quantity(ws, node)
        except Exception:  # noqa: BLE001  # a node that computed keeps its estimate without it
            node["quantity"] = None
    if node["kind"] == DEBUG and not node["ok"] and node["reason"] is None:
        parent = tree.node_of(tree.state(ws), node["parent_id"]) if node["parent_id"] else None
        if parent is not None and parent["error"] and parent["error"] == node["error"]:
            node["reason"] = SAME_FAILURE
    _store(ws, node)
    if node["reason"] == NO_RUNNER_REASON:
        _state_no_runner(ws)
    _announce(ctx, ws, node["node_id"])


def _quantity(ws: Workspace, node: dict[str, Any]) -> dict[str, Any]:
    """What the node's estimate is (see ``quantity``): read from the program it ran, the code it
    ran and the rows it read."""
    hypothesis = _hypothesis(ws, node["hypothesis_id"])
    program = dict(node["program"] or hypothesis["program"])
    dictionary = (ws.get("snapshot") or {}).get("dictionary") or []
    return quantity.of_node(node, program, tree.state(ws)["rows"], dictionary)


def _no_runner(found: dict[str, Any]) -> bool:
    """Whether a node of this tree found no runner online: no other own-code node is tried."""
    return NO_RUNNER_LIMIT in found["limits"]


def _state_no_runner(ws: Workspace) -> None:
    with ws.exclusive():
        found = tree.state(ws)
        if not _no_runner(found):
            found["limits"].append(NO_RUNNER_LIMIT)
            tree.save(ws, found)


def _columns_known(ws: Workspace) -> dict[str, str]:
    rows = (ws.get("snapshot") or {}).get("dictionary") or []
    return {
        str(r["column"]): str(r.get("meaning") or "")[:_MAX_MEANING]
        for r in rows
        if r.get("column")
    }


def _parses(code: str) -> bool:
    try:
        ast.parse(code)
    except (SyntaxError, ValueError):
        return False
    return True


def plan_fork(plan: Any, hid: str, name: str) -> dict[str, Any]:
    """The comparison design of ``hid`` that ``name`` names: a fork by its name, any other name it
    answers to or its experiment id, or the id of a rival whose test the plan locked as a fork
    (``H1.rival1``). ``search.Refused`` lists what the plan holds when ``name`` names none."""
    forks = (plan.robustness.get(hid) or {}).get("forks") or []
    rival = next((r for rid, h, r in rivals.numbered(plan) if rid == name and h["id"] == hid), None)
    if rival is not None:
        told = rival.get("test") or {}
        if "fork" not in told:
            said = told.get("none") or "the plan holds no test that tells it from the hypothesis"
            raise search.Refused(f"{name} has no comparison design in the plan: {said}")
        name = told["fork"]
    found = next(
        (
            f
            for f in forks
            if name in (f["name"], *(f.get("also") or []), f["program"].get("experiment_id"))
        ),
        None,
    )
    if found is None:
        held_here = [f["name"] for f in forks] + [
            rid for rid, h, _ in rivals.numbered(plan) if h["id"] == hid
        ]
        listed = ", ".join(held_here) or "no comparison design"
        raise search.Refused(f"{hid} has no comparison named {name}; the plan holds: {listed}")
    return found


def analyze_node(
    ctx: RunContext,
    ws: Workspace,
    hid: str,
    *,
    code: str | None,
    note: str = "",
    parent_id: str | None = None,
    extra_columns: tuple[str, ...] = (),
    fork: str | None = None,
    estimand: str = "",
) -> dict[str, Any]:
    """One analysis of the Engineer on the exploration rows as a node of the tree, run at once:
    the plan's program through the registry when ``code`` is None, else its own code. With
    ``fork`` it is a comparison design the plan holds (see ``plan_fork``), run through the registry
    on the same rows as the main program and linked to that program's node. A node with a parent
    repairs it (the parent failed) or improves it. ``search.Refused`` says why no node was made; a
    node that fails is data, not a refusal. Returns the node as the tree states it.

    Investigators of different hypotheses call this at the same time. The node is made and stored
    under the workspace lock, so it has its own id and a twin of it is refused at once; it runs
    outside the lock, and its result replaces the stored node."""
    with ws.exclusive():
        node = _reserve(ws, hid, code, note, parent_id, extra_columns, fork, estimand)
        _store(ws, node)
    _execute(ctx, ws, node)
    return _public(ws, node["node_id"])


def _reserve(
    ws: Workspace,
    hid: str,
    code: str | None,
    note: str,
    parent_id: str | None,
    extra_columns: tuple[str, ...],
    fork: str | None,
    estimand: str,
) -> dict[str, Any]:
    """The checks of ``analyze_node`` and the new node, not yet run."""
    plan = plan_of(ws)
    if hypothesis_of(plan, hid) is None:
        raise search.Refused(f"{hid} is not a hypothesis of the plan")
    if tree.ended(ws):
        raise search.Refused("the tree has ended; no node is added to it")
    found = tree.state(ws)
    if not found["rows"]:
        raise search.Refused("the tree reads no rows: its limits say why")
    parent = tree.node_of(found, parent_id) if parent_id else None
    if parent_id and (parent is None or parent["hypothesis_id"] != hid):
        raise search.Refused(f"{parent_id} is not a node of {hid}")
    if fork is not None:
        if code is not None or parent_id:
            raise search.Refused("a comparison of the plan runs as the plan locked it: no code")
        named = plan_fork(plan, hid, fork)
        again = next(
            (
                n
                for n in found["nodes"]
                if n["hypothesis_id"] == hid and n.get("fork") == named["name"]
            ),
            None,
        )
        if again is not None:
            raise search.Refused(f"{named['name']} ran for {hid} already, as {again['node_id']}")
        main = next(
            (
                n
                for n in found["nodes"]
                if n["hypothesis_id"] == hid and n["approach"] == REGISTRY and not n.get("fork")
            ),
            None,
        )
        node = tree.new_node(
            found,
            stage=ROBUST,
            kind=ROBUSTNESS,
            hypothesis_id=hid,
            parent_id=main["node_id"] if main else None,
            approach=REGISTRY,
        )
        node.update(program=dict(named["program"]), fork=named["name"], note=note)
    elif code is None:
        again = next(
            (
                n
                for n in found["nodes"]
                if n["approach"] == REGISTRY and n["hypothesis_id"] == hid and not n.get("fork")
            ),
            None,
        )
        if again is not None:
            raise search.Refused(f"the plan's program ran for {hid} already, as {again['node_id']}")
        node = tree.new_node(found, stage=INITIAL, kind=DRAFT, hypothesis_id=hid, approach=REGISTRY)
        node["program"] = None
    else:
        if _no_runner(found):
            raise search.Refused(f"{NO_RUNNER_LIMIT}: only the plan's program can run")
        if not _parses(code):
            raise search.Refused("the code does not parse as Python")
        known = _columns_known(ws)
        if unknown := [c for c in extra_columns if c not in known]:
            raise search.Refused(f"{', '.join(unknown)} is not a column of the table")
        digest = search.sha256_of(code)
        twin = next(
            (n for n in found["nodes"] if n["code_sha256"] == digest and n["hypothesis_id"] == hid),
            None,
        )
        if twin is not None:
            raise search.Refused(f"the same code ran as {twin['node_id']}")
        kind = DRAFT if parent is None else IMPROVE if parent["ok"] else DEBUG
        node = tree.new_node(
            found,
            stage=INITIAL if parent is None else TUNE,
            kind=kind,
            hypothesis_id=hid,
            parent_id=parent_id,
            approach=CODE,
        )
        node.update(
            code=code,
            code_sha256=digest,
            note=note,
            estimand=estimand,
            extra_columns=list(dict.fromkeys(extra_columns)),
            input_version=INPUT_VERSION,
        )
    return node


def end_tree(ws: Workspace, reason: str = "") -> None:
    """Mark the tree ended, with the Engineer's reason when it gave one as a limit the package
    states."""
    found = tree.state(ws)
    if reason:
        found["limits"].append(f"the tree ended: {reason}")
    found["ended"] = now()
    tree.save(ws, found)


def state_stop(ws: Workspace, note: str) -> None:
    """The Engineer's own account of why it stopped, as a limit the package states; a stop with no
    account says so, so a reader never takes the silence for a check."""
    found = tree.state(ws)
    said = " ".join(_EMPTY_PARENS.sub("", _REF.sub("", note)).split())
    said = said or "no reason for stopping was given"
    limit = f"the Engineer stopped the investigation: {said}"
    if not any(x.startswith(STOPPED) for x in found["limits"]):  # a resumed run states it once
        found["limits"].append(limit)
        tree.save(ws, found)


def start_tree(ctx: RunContext, ws: Workspace) -> None:
    """The prelude of an explore round: record the rows the tree reads and the run language. It
    makes no node: the Engineer grows the tree with ``analyze``. Nothing in a confirm round. A
    table that cannot be read ends the tree empty, with a stated limit."""
    if not explore_round(ws) or tree.ended(ws):
        return
    found = tree.state(ws)
    if found["rows"]:
        return
    try:
        data = held(ctx, ws)
        if (data.labels == 0).any():
            part = "exploration"
        elif all_rows_chosen(ws):
            part = "all"  # the researcher chose to explore every row: no part is held back
        else:
            # no exploration row and no choice to explore all: the rows left are the test's, so the
            # tree reads none of them
            found["limits"].append(
                "the table has no exploration rows and the researcher did not choose to explore "
                "every row; no node ran"
            )
            found["ended"] = now()
            tree.save(ws, found)
            return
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
    """``text`` with, under its title, the sentence that says the numbers are exploratory and
    then what the Engineer concluded: what was found first, what is still missing after."""
    title, _, rest = text.partition("\n")
    lang = ws.ctx.language
    proposal = mapping(ws, "finding_choice").get("proposal") or {}
    if not proposal and (note := mapping(ws, "session_end").get("note")):
        proposal = {"reasons": note}
    said = ""
    for heading, key in (("x_found", "reasons"), ("x_missing", "next_step")):
        if words := proposal.get(key):
            said += f"\n{say(heading, lang)}\n\n{show_marks(tree.fill_refs(ws, words))}\n"
    return f"{title}\n\n{say('f_exploratory', lang)}\n{said}{rest}"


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
    text = finding_markdown(bundle, ws.ctx.language, plan_of(ws)) or ""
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
        "decisions": of_workspace(ws, plan.decisions),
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
