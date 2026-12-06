"""The approach analyses: before the unseal the Engineer writes analysis code for a hypothesis, the
runner scores it in the sandbox on the exploration rows alone and gives its estimate there, and the
Engineer commits the approach it chooses through the Platform's commit entry. The committed code
then runs once on the confirmation rows; its result waits in the envelope with the rest and is
released at the unseal.

What stays fixed: every locked program is still computed on the confirmation rows by the prelude,
and its verdict, grade and claim are the ones the plan locked. An approach changes none of them. Its
confirmatory result stands next to the locked result and never raises a claim. No registry path
refits free code: another agent of the same model rewrites it from the locked specification
(``rewrite.py``), and the two sealed results are compared after the unseal, so the approach is
"agreed", "computations differ" or "computed once" with its cause.

Every number here comes from a runner result: the harness's held-out diagnostics of each approach,
its estimate on the exploration rows and, after the unseal, the estimate of the confirm run. The
Engineer's own words (a note per approach) hold no number. Code ranks nothing: which approach to
commit is the Engineer's choice, shown the diagnostics and whether each meets the locked bounds."""

from __future__ import annotations

import contextlib
import hashlib
from datetime import datetime
from typing import Any

from logos_analysis.frame import writes
from logos_analysis.program import outcome_sources
from logos_contract import JobRequest, JobResult
from logos_contract.artifacts import DropRows, MissingCodes, RowFilter, Transform
from logos_contract.artifacts.dataset import NUMERIC_MEASURES
from logos_contract.envelope import CommitRecord, EnvelopeEntry, result_sha256
from logos_contract.jobs import (
    DERIVE_KINDS,
    INPUT_VERSION,
    BundleAsk,
    BundleInput,
    BundleSplit,
    JobLimits,
    input_digest,
)
from logos_engine import EnvelopeRefused, RunContext, research_ledger
from logos_engine.context import RunInterrupted
from logos_engine.harness import Workspace, requests
from logos_engine.narrate import add as add_sentences
from logos_engine.narrate import narrate
from logos_tables.split import split_copy_rule

from logos_execution.data import tables
from logos_execution.names import ENGINE_KEY
from logos_execution.second_path import DIFFERS, EQUAL, compare_estimates, unproven
from logos_execution.settings import ExecutionSettings
from logos_execution.workspace import (
    hypothesis_of,
    limits_of,
    lock_of,
    mapping,
    now,
    plan_of,
    put,
    snapshot_of,
)

KEY = "search"
#: The activity event that says the search stopped and the run went on with the locked programs.
DROPPED = f"{ENGINE_KEY}.search_dropped"
add_sentences(
    {
        "en": {
            DROPPED: "Stopped trying other analyses; the run goes on with the locked programs only."
        },
        "vi": {
            DROPPED: "Đã dừng thử các cách phân tích khác; chạy tiếp chỉ với các chương trình đã "
            "khóa."
        },
    }
)
CONFIRM_PREFIX = "confirm:"
COMMIT_PREFIX = "commit:"
DRAFT, DEBUG, IMPROVE = "draft", "debug", "improve"
#: The kind and status of the own-code analysis of a finding the researcher chose: the plan locked
#: it, so it is never scored, ranked or counted among the approaches the search tried.
CHOSEN = "chosen"
SCORED, ERROR, NOT_COMPUTED = "scored", "error", "not_computed"
BUSY = "not_run_sandbox_busy"
TOO_FEW = "too_few_rows"
#: The S5 state of an approach committed to the confirmation rows: a second agent of the same
#: model rewrote it from the locked specification, and the two released estimates agree, differ, or
#: the second one gave none (computed once, with its cause).
AGREED, COMPUTATIONS_DIFFER, COMPUTED_ONCE = "agreed", "computations_differ", "computed_once"
AWAITING = "awaiting_unseal"
_BUSY_CODE = "sandbox_unavailable"
#: What the code of an analysis must define, for the Engineer and for the independent rewrite.
CODE_CONTRACT = (
    "Python that defines fit_outcome(train) -> model and predict_outcome(model, test) -> one "
    "number per row of test; with an exposure in the main program also fit_exposure(train) -> "
    "model and predict_exposure(model, test) -> the probability of exposure (or the expected "
    "value of a continuous exposure) for each row of test; an exposure of two text levels is read "
    'as 1 for the level that sorts last (case-folded) and 0 for the other, so "no" < "yes" '
    "makes yes the exposed level. It also defines analyze(frame) -> dict "
    "with the keys value, ci_low, ci_high, ci90_low, ci90_high, p_value and n_used: the estimate "
    "of the effect of the exposure on the outcome that the committed code gives on the "
    "confirmation rows. The frame holds the outcome, the exposure and the covariates of the main "
    "program, nothing else, with the dataset's own values (no transform of the plan is applied), "
    "except a column the plan derives (a ratio, difference, product, log, z-score, scale, "
    "binarized, collapsed or reversed column): the runner makes it from the plan's recipe, empty "
    "where a source is missing or the ratio is undefined, and the columns it reads are not in the "
    "frame unless you ask for them. "
    "The sandbox offers these modules and no others: numpy, pandas, scipy, statsmodels (with "
    "patsy and formulaic), scikit-learn (import sklearn), pyarrow and the standard library. A "
    "module outside this list fails the import (torch, tensorflow, xgboost, lightgbm, pygam, "
    "matplotlib and seaborn are absent): write the method with the modules above. There is no "
    "network and no other file."
)


class Refused(Exception):
    """A call the search refuses; the message is the reason the agent reads."""


# -- the ledger ----------------------------------------------------------------------------------


def state(ws: Workspace) -> dict[str, Any]:
    found = mapping(ws, KEY)
    return {
        "nodes": list(found.get("nodes") or []),
        "commits": list(found.get("commits") or []),
        "dropped": found.get("dropped"),
    }


def dropped(ws: Workspace) -> dict[str, Any] | None:
    """Why the search stopped for the rest of the run, or None. A search that stopped is never
    started again."""
    return state(ws)["dropped"]


class Unsettled(Exception):
    """A commit or a confirm result of the search is not settled when the unseal is due."""


def drop(ctx: RunContext, ws: Workspace, reason: str) -> None:
    """Stop the search for good: the run goes on with the locked programs alone. The reason is a
    limit of the package and an activity event; the rows tried stay, marked not completed."""
    if dropped(ws) is not None:
        return
    found = state(ws)
    found["dropped"] = {"reason": reason[:300], "at": now()}
    _save(ws, found)
    ctx.emit(
        DROPPED,
        {"reason": reason[:300]},
        narrate(ctx, DROPPED, f"the approach search stopped: {reason[:300]}"),
        check=False,
    )


def guarded(ctx: RunContext, ws: Workspace, step: Any) -> Any:
    """Run one step of the search. A refusal is the agent's to read; any other failure drops the
    search and the step answers that it stopped. A pause or a cancel is not a failure."""
    try:
        return step()
    except (Refused, RunInterrupted):
        raise
    except Exception as error:  # noqa: BLE001  # any failure of a search step ends the search only
        drop(ctx, ws, f"a search step raised {type(error).__name__}")
        raise Refused(
            "the approach search stopped after an error; the run goes on with the locked "
            "programs alone"
        ) from None


def entries_for_unseal(ctx: RunContext, ws: Workspace) -> list[str]:
    """The confirm results the unseal names beside the programs': every one whose receipt says the
    envelope holds it, settled or not, because the Platform releases every held result at once. A
    commit or a confirm that is not settled drops the search; a confirm with no receipt is left
    out."""
    try:
        if dropped(ws) is None and any(
            c["confirm"]["status"] == "pending" for c in state(ws)["commits"]
        ):
            raise Unsettled("a confirm result was not settled when the unseal was due")
    except Unsettled as error:
        drop(ctx, ws, str(error))
    try:
        return confirm_entry_ids(ws)
    except Exception as error:  # noqa: BLE001  # the search never holds the unseal back
        drop(ctx, ws, type(error).__name__)
        return []


def left_out_ids(refused: EnvelopeRefused) -> list[str]:
    """The entry ids an ``ENTRIES_LEFT_OUT`` refusal lists as held and not named, read from the
    structured field of the refusal and from nothing else."""
    found = refused.detail.get("missing_entry_ids") if refused.code == "ENTRIES_LEFT_OUT" else None
    return [i for i in found if isinstance(i, str)] if isinstance(found, list) else []


def _save(ws: Workspace, found: dict[str, Any]) -> None:
    put(ws, KEY, found)


def nodes_of(ws: Workspace, hid: str | None = None) -> list[dict[str, Any]]:
    return [n for n in state(ws)["nodes"] if hid is None or n["hypothesis_id"] == hid]


def node_of(ws: Workspace, node_id: str) -> dict[str, Any] | None:
    return next((n for n in state(ws)["nodes"] if n["node_id"] == node_id), None)


def researcher_approaches(ws: Workspace) -> list[dict[str, Any]]:
    """What the researcher asked this stage to do, each request a candidate approach to try:
    its id as ``subject``, their words as typed as ``text``, and whether an approach carries it
    out already (``tried``). The requests are the one record of their words. A request an
    earlier stage left open comes with the ledger it handed over, its entry id as ``subject``."""
    tried = {n.get("researcher_line") for n in nodes_of(ws)}
    asked = [(r["id"], r["quote"]) for r in requests.held(ws)]
    asked += [
        (e["id"], e["quote"])
        for e in ws.get(research_ledger.OBJECT) or []
        if e.get("kind") == "open_question"
        and e.get("request_state") == requests.OPEN
        and e.get("quote")
    ]
    return [{"subject": s, "text": q, "tried": s in tried} for s, q in asked]


# -- the locked bounds ---------------------------------------------------------------------------


def eligible(node: dict[str, Any], settings: ExecutionSettings) -> bool:
    """Whether the locked bounds let the approach be committed: it scored, every fold fitted, the
    held-out exposure odds stay inside the overlap bounds and the weighted imbalance is small. A
    measure that does not apply (a continuous exposure, a text exposure of more than two levels)
    is no bound; one that was not computed,
    failed or cannot be judged never passes, and its approach stays listed with that state."""
    diag = node.get("diagnostics")
    if node["status"] != SCORED or not diag:
        return False
    if (
        not diag.get("converged")
        or diag.get("fold_failures")
        or diag.get("outcome_cv_loss") is None
    ):
        return False
    for measure, limit in (
        ("overlap_outside_share", settings.search_max_overlap_outside),
        ("smd_max", settings.search_max_smd),
    ):
        state_of = _measure_state(diag, measure)
        if state_of == "not_applicable":
            continue
        if state_of == "not_computed" and (diag.get("status_reason") or {}).get(measure) == (
            "exposure_levels"
        ):
            # a text exposure that is not two levels has no overlap or balance to measure: the
            # measure does not apply, which is no failure of the fit
            continue
        value = diag.get(measure)
        if state_of != "computed" or value is None or value > limit:
            return False
    return True


def _measure_state(diag: dict[str, Any], measure: str) -> str:
    """The state of a measure: the harness's word, or for a result without one the state its value
    and its not-applicable reason give; a missing value with no reason was not computed."""
    given = (diag.get("status") or {}).get(measure)
    if given:
        return str(given)
    if diag.get(measure) is not None:
        return "computed"
    return "not_applicable" if measure in (diag.get("not_applicable") or {}) else "not_computed"


def first_within_tolerance(
    pool: list[dict[str, Any]], loss: Any, settings: ExecutionSettings
) -> dict[str, Any]:
    """The earliest node whose loss is within the tolerance of the lowest: the one rule that names
    the best approach, for the search and for the tree."""
    ceiling = min(loss(n) for n in pool) * (1 + settings.search_loss_tolerance)
    return min((n for n in pool if loss(n) <= ceiling), key=lambda n: n["index"])


# -- running an approach -------------------------------------------------------------------------


def _first(value: Any) -> str | None:
    if isinstance(value, list):
        return str(value[0]) if value else None
    return None if value is None else str(value)


def _written(step: dict[str, Any]) -> list[str]:
    """The new columns ``step`` writes, as the analysis frame writes them: ``into`` when it is a
    name the step does not read."""
    made = Transform(
        kind=step["kind"], variables=step["variables"], into=step.get("into"), cut=step.get("cut")
    )
    return [n for n, _ in writes(made) if n not in step["variables"]]


def derivations(program: dict[str, Any]) -> list[dict[str, Any]]:
    """The transforms of the program that the runner makes a column of the approach with: a ratio,
    difference, product, log, z-score, scale, binarize, collapse or reverse that writes a new column
    which the outcome, the exposure or a covariate names, with those that make the columns they
    read, in the program's order."""
    roles = {
        str(n)
        for key in ("outcome", "exposure", "covariates")
        for n in (program.get(key) if isinstance(program.get(key), list) else [program.get(key)])
        if n
    }
    steps = [
        t
        for t in program.get("transforms") or []
        if t.get("kind") in DERIVE_KINDS and t.get("into") in _written(t)
    ]
    needed, kept = set(roles), []
    for step in reversed(steps):
        if step["into"] in needed:
            kept.append(
                {
                    **{k: step[k] for k in ("kind", "variables", "levels", "into")},
                    # the recipe's own numbers and labels travel with it
                    **{
                        k: step[k]
                        for k in ("cut", "against", "scores")
                        if step.get(k) not in (None, [], {})
                    },
                }
            )
            needed |= set(step["variables"])
    return kept[::-1]


def columns_of(program: dict[str, Any]) -> list[str]:
    """The columns an approach is given: the variables of the hypothesis's main program, as the
    file holds them. A column the runner derives from the program's recipe (``derivations``) is
    given as it is. An outcome another transform of the program makes ("Target = Dropout") is not a
    column of the file: the approach is given the columns it is made from, and its code makes it."""
    found: list[str] = []
    made = {step["into"] for step in derivations(program)}
    for outcome in program.get("outcome") or []:
        for name in (
            [outcome] if outcome in made else outcome_sources({**program, "outcome": [outcome]})
        ):
            if name and str(name) not in found:
                found.append(str(name))
    for key in ("exposure", "covariates"):
        value = program.get(key)
        for name in value if isinstance(value, list) else [value]:
            if name and str(name) not in found:
                found.append(str(name))
    return found


def legacy_columns(program: dict[str, Any]) -> list[str]:
    """The columns code stored before the input specification was handed: the file's own columns
    of the program (an outcome a transform makes is its sources), nothing derived or prepared."""
    found: list[str] = []
    for name in outcome_sources(program):
        if name and str(name) not in found:
            found.append(str(name))
    for key in ("exposure", "covariates"):
        value = program.get(key)
        for name in value if isinstance(value, list) else [value]:
            if name and str(name) not in found:
                found.append(str(name))
    return found


def bundle_input(
    ws: Workspace, program: dict[str, Any], extra_columns: tuple[str, ...] = ()
) -> BundleInput:
    """What the program's own-code analysis is handed, as the registry prepares the frame of the
    same program: the snapshot's cleaning recipe, the codes its dictionary and the program read as
    missing, the population, the rows read as unmeasured, and the complete cases over the columns
    handed over (with the ones the program's hypothesis requires)."""
    snapshot = snapshot_of(ws)
    columns = columns_of(program)
    population = [RowFilter.model_validate(c) for c in program.get("population") or []]
    drop_rows = [DropRows.model_validate(r) for r in program.get("drop_rows") or []]
    rules = [MissingCodes.model_validate(r) for r in program.get("missing_codes") or []]
    shared = [str(n) for n in program.get("complete_on") or []]
    steps = derivations(program)
    made = {step["into"] for step in steps}
    read = {
        *columns,
        *extra_columns,
        *shared,
        *(c.variable for c in population),
        *(n for r in drop_rows for n in (r.variable, *r.when_above)),
        *(r.variable for r in rules),
        *(n for step in steps for n in step["variables"]),
    } - made
    declared: dict[str, list[str]] = {}
    for row in snapshot.dictionary:
        name = str(row.get("column") or "")
        codes = [
            *map(str, row.get("missing_values") or []),
            *(str(x["value"]) for x in row.get("values") or [] if x.get("missing")),
        ]
        if name in read and codes:
            declared[name] = codes
    recipe = tables.cleaning_recipe(snapshot)
    return BundleInput(
        version=INPUT_VERSION,
        recipe=recipe,
        declared_missing=declared,
        population=population,
        drop_rows=drop_rows,
        missing_codes=rules,
        complete_on=list(dict.fromkeys([*columns, *shared])),
    )


def input_sha256(
    ctx: RunContext,
    ws: Workspace,
    program: dict[str, Any],
    extra_columns: tuple[str, ...] = (),
    input_version: int | None = INPUT_VERSION,
) -> str | None:
    """The digest of what the code is handed, which a commit binds to the hash of the code; None
    for code stored before the input specification."""
    ask = _request(ctx, ws, program, "x", "confirm", extra_columns, input_version).bundle
    return input_digest(ask)


#: The sources of a measure that the agent did not set: code's profile, the file's own label, the
#: researcher (at this run or an earlier one). A measure the model set stays a proposal.
_MEASURE_BY_OTHERS = ("code", "file", "researcher", "researcher_earlier_run")


def measured_columns(snapshot: Any) -> list[str]:
    """The numeric columns whose measure rests on a source the agent cannot set: the runner treats
    only these as measurements, so a category code the agent relabelled is counted by level."""
    return [
        str(row["column"])
        for row in snapshot.dictionary
        if row.get("column")
        and row.get("measure") in NUMERIC_MEASURES
        and ((row.get("source_marks") or {}).get("measure") or "code") in _MEASURE_BY_OTHERS
    ]


def _request(
    ctx: RunContext,
    ws: Workspace,
    program: dict[str, Any],
    code: str,
    purpose: str,
    extra_columns: tuple[str, ...] = (),
    input_version: int | None = INPUT_VERSION,
) -> JobRequest:
    snapshot = snapshot_of(ws)
    settings = limits_of(ws)
    fractions = snapshot.split.get("fractions")
    if not fractions:
        raise Refused("the snapshot has no split, so there are no exploration rows to search on")
    try:
        source = tables.primary_source(snapshot)
    except ValueError as error:
        raise Refused(str(error)) from None
    dataset = dict(ctx.params.get("dataset") or {})
    version = dataset.get("dataset_version_id") or source.get("dataset_version_id")
    if not version:
        raise Refused("the run names no dataset version, so no runner can be asked")
    outcome, exposure = _first(program.get("outcome")), _first(program.get("exposure"))
    if outcome is None:
        raise Refused("the main program names no outcome")
    handed = columns_of(program) if input_version is not None else legacy_columns(program)
    ask = BundleAsk(
        filename=str(source.get("filename") or "dataset"),
        code=code,
        columns=[*handed, *(c for c in extra_columns if c not in handed)],
        derive=derivations(program) if input_version is not None else [],
        input=None if input_version is None else bundle_input(ws, program, extra_columns),
        split=BundleSplit(
            fractions=fractions,
            unit_column=tables.split_unit(snapshot),
            outcomes=list(snapshot.split.get("outcomes") or []),
            copy_rule=split_copy_rule(snapshot.split),
        ),
        purpose=purpose,  # type: ignore[arg-type]  # one of the three purposes
        folds=settings.search_folds,
        outcome=outcome,
        exposure=exposure,
        min_cell=settings.min_cell,
        measured=measured_columns(snapshot),
    )
    return JobRequest(
        kind="bundle",
        dataset_version_id=str(version),
        snapshot_sha256=str(source["sha256"]),
        bundle=ask,
        limits=JobLimits(max_seconds=settings.search_job_seconds),
    )


def job_wait(settings: Any) -> int:
    """Seconds the engine waits for one job: its own time limit plus the margin for the claim and
    the result."""
    return settings.search_job_seconds + settings.search_job_margin_seconds


def sha256_of(code: str) -> str:
    return hashlib.sha256(code.encode("utf-8")).hexdigest()


def _not_computed(result: JobResult) -> dict[str, Any]:
    """A job with no result: why, and the columns the request named that the file lacks."""
    found = {
        "status": NOT_COMPUTED,
        "reason": result.not_computed or result.error or result.status,
    }
    if result.missing_columns:
        found["missing"] = list(result.missing_columns)
    if result.cause is not None:
        found["cause"] = result.cause.model_dump(mode="json", exclude_none=True)
    return found


def cause_facts(cause: dict[str, Any] | None) -> str:
    """The facts of a refusal, as the runner stated them: its rule, the column and the
    floor of rows; empty when the runner gave none."""
    if not cause:
        return ""
    parts = [f"rule {cause['rule']}"]
    if cause.get("column"):
        parts.append(f"column `{cause['column']}`")
    if cause.get("min_cell"):
        parts.append(f"fewer than {cause['min_cell']} rows")
    return f" [{', '.join(parts)}]"


def _emptied(found: Any) -> dict[str, Any]:
    """The rows where each derived column is empty, as the runner counted them (none: fewer than
    its floor); nothing when the approach was given no derived column."""
    return {"derived_empty": dict(found.derived_empty)} if found.derived_empty else {}


def classify(result: JobResult, settings: ExecutionSettings) -> dict[str, Any]:
    """The status of an approach and what the run gave, from the job result alone."""
    found = result.bundle
    if result.status == "not_computed" and result.not_computed == _BUSY_CODE:
        return {"status": BUSY}
    if found is not None and found.error is not None:
        return {"status": ERROR, "error": found.error.model_dump(mode="json")}
    if result.status == "done" and found is not None and found.diagnostics is not None:
        if found.n_rows < settings.search_min_rows:
            return {"status": TOO_FEW, "n_rows": found.n_rows}
        return {
            "status": SCORED,
            "n_rows": found.n_rows,
            "diagnostics": found.diagnostics.model_dump(mode="json"),
            **_emptied(found),
        }
    return _not_computed(result)


def classify_estimate(result: JobResult) -> dict[str, Any]:
    """The status of an explore run and its estimate on the exploration rows, from the job result
    alone: the estimate is the runner's, never the code's own report."""
    found = result.bundle
    if result.status == "not_computed" and result.not_computed == _BUSY_CODE:
        return {"status": BUSY}
    if found is not None and found.error is not None:
        return {"status": ERROR, "error": found.error.model_dump(mode="json")}
    if result.status == "done" and found is not None and found.estimate is not None:
        return {
            "status": SCORED,
            "n_rows": found.n_rows,
            "estimate": found.estimate.model_dump(mode="json"),
            "support": found.support,
            **_emptied(found),
        }
    return _not_computed(result)


def _submit(
    ctx: RunContext,
    ws: Workspace,
    program: dict[str, Any],
    code: str,
    *,
    fresh: bool = False,
    input_version: int | None = INPUT_VERSION,
) -> dict[str, Any]:
    settings = limits_of(ws)
    request = _request(ctx, ws, program, code, "search", (), input_version)
    wait = job_wait(settings)
    result = ctx.run_job_blocking(
        request,
        timeout_seconds=wait,
        fresh=fresh,
        queued_timeout_seconds=settings.search_queue_seconds,
    )
    return classify(result, settings)


def resubmit_busy(ctx: RunContext, ws: Workspace) -> None:
    """Ask the runner once more for each approach the busy sandbox did not run. It is asked at most
    once more; one that is still unavailable stays "not run" and becomes a stated limit. Such a node
    is never debugged and never scored."""
    found = state(ws)
    changed = False
    for node in found["nodes"]:
        if node["status"] != BUSY or node.get("retried"):
            continue
        hypothesis = hypothesis_of(plan_of(ws), node["hypothesis_id"])
        if hypothesis is None:
            continue
        node["retried"] = True
        with contextlib.suppress(Refused):
            node.update(
                _submit(
                    ctx,
                    ws,
                    hypothesis["program"],
                    node["code"],
                    fresh=True,
                    input_version=node.get("input_version"),
                )
            )
        changed = True
    if changed:
        _save(ws, found)


def run_node(
    ctx: RunContext,
    ws: Workspace,
    hid: str,
    code: str,
    note: str,
    parent_id: str | None,
    researcher_line: str | None = None,
) -> dict[str, Any]:
    """Run one approach on the exploration rows and record it. ``Refused`` says why it did not.
    ``researcher_line`` is the subject of a researcher's approach line this approach carries
    out."""
    if researcher_line is not None and researcher_line not in {
        a["subject"] for a in researcher_approaches(ws)
    }:
        raise Refused(f"{researcher_line} is not one of the researcher's approach lines")
    hypothesis = hypothesis_of(plan_of(ws), hid)
    if hypothesis is None:
        raise Refused(f"{hid} is not a hypothesis of the plan")
    resubmit_busy(ctx, ws)
    digest = sha256_of(code)
    same = next((n for n in nodes_of(ws, hid) if n["code_sha256"] == digest), None)
    if same is not None and same["status"] != BUSY:
        raise Refused(f"this code was already tried as {same['node_id']}")
    parent = None
    if parent_id is not None:
        parent = node_of(ws, parent_id)
        if parent is None or parent["hypothesis_id"] != hid:
            raise Refused(f"{parent_id} is not an approach of {hid}")
        if parent["status"] == BUSY:
            raise Refused(
                f"{parent_id} never ran (the sandbox was busy), so there is nothing to build on"
            )
    kind = DRAFT if parent is None else DEBUG if parent["status"] != SCORED else IMPROVE
    ran = _submit(ctx, ws, hypothesis["program"], code)
    found = state(ws)
    index = len(found["nodes"]) + 1
    node = {
        "node_id": f"{hid}-N{index}",
        "index": index,
        "hypothesis_id": hid,
        "parent": parent_id,
        "kind": kind,
        "note": note,
        "by": "researcher" if researcher_line else "agent",
        "researcher_line": researcher_line,
        "code": code,
        "code_sha256": digest,
        "columns": columns_of(hypothesis["program"]),
        "at": now(),
        **ran,
    }
    found["nodes"].append(node)
    _save(ws, found)
    return node


# -- commit and confirm --------------------------------------------------------------------------


def _own_commits(ws: Workspace) -> list[dict[str, Any]]:
    """The search's own commits; the commit of a chosen finding is the plan's, not the search's."""
    return [c for c in state(ws)["commits"] if not c.get("chosen")]


def _spent_commits(ws: Workspace) -> bool:
    """Whether every commit made so far was confirmed and failed: only then may another follow."""
    return all(c["confirm"]["status"] == "failed" for c in _own_commits(ws))


def commit_node(ctx: RunContext, ws: Workspace, node_id: str) -> dict[str, Any]:
    """Commit the approach ``node_id`` the Engineer chose and confirm it once. The commit entry
    holds the node id and the hash of the code, no number; the Platform lets the confirm bundle
    read the confirmation rows only for that code. ``Refused`` says why nothing was committed."""
    waiting = next((c for c in _own_commits(ws) if c["confirm"]["status"] == "pending"), None)
    if waiting is not None:  # the confirm job is asked again, never a second commit
        return confirm(ctx, ws, waiting["node_id"])
    if _own_commits(ws) and not _spent_commits(ws):
        raise Refused("an approach is already committed; a commit is confirmed once")
    node = node_of(ws, node_id)
    if node is None:
        raise Refused(f"{node_id} is not an approach tried in this run")
    if node["status"] != SCORED:
        raise Refused(
            f"{node_id} was not scored ({node['status']}), so there is no held-out fit to commit "
            "it on; analyse it again or choose another approach"
        )
    if node_id in {c["node_id"] for c in _own_commits(ws)}:
        raise Refused(f"{node_id} was committed already and its confirm run failed")
    return _commit(ctx, ws, node)


def explore_estimate(ctx: RunContext, ws: Workspace, node_id: str) -> dict[str, Any]:
    """Run the approach ``node_id`` once more on the exploration rows for its estimate and keep
    what the runner returned beside its diagnostics (``exploration``). The estimate is exploratory
    and the runner's, never the code's own report."""
    found = state(ws)
    node = next(n for n in found["nodes"] if n["node_id"] == node_id)
    hypothesis = hypothesis_of(plan_of(ws), node["hypothesis_id"])
    ran = explore_run(
        ctx,
        ws,
        hypothesis["program"],
        node["code"],
        tuple(node.get("extra_columns") or ()),
        node.get("input_version"),
    )
    node["exploration"] = ran
    _save(ws, found)
    return ran


def explore_run(
    ctx: RunContext,
    ws: Workspace,
    program: dict[str, Any],
    code: str,
    extra_columns: tuple[str, ...] = (),
    input_version: int | None = INPUT_VERSION,
) -> dict[str, Any]:
    """Run ``code`` on the exploration rows for the main ``program``: the runner's estimate there,
    or its error, as ``classify_estimate`` states it. Nothing is kept."""
    settings = limits_of(ws)
    request = _request(ctx, ws, program, code, "explore", extra_columns, input_version)
    return classify_estimate(
        ctx.run_job_blocking(
            request,
            timeout_seconds=job_wait(settings),
            on_offline="fail",
            queued_timeout_seconds=settings.search_queue_seconds,
        )
    )


def post_commit(
    ctx: RunContext,
    ws: Workspace,
    node_id: str,
    code_sha256: str,
    input_sha256: str | None = None,
) -> tuple[str, Any]:
    """Post the commit entry of ``node_id`` (its id, the hash of its code and the digest of the
    input it is handed, no number) and give its entry id and receipt. ``Refused`` when the Platform
    refuses it."""
    lock = lock_of(ws)
    entry_id = COMMIT_PREFIX + node_id
    record = CommitRecord(
        node_id=node_id, code_sha256=code_sha256, input_sha256=input_sha256
    ).model_dump(mode="json")
    posted = EnvelopeEntry(
        lock_id=lock.id,
        spec_hash=lock.spec_hash,
        entry_id=entry_id,
        kind="commit",
        job_id=f"search-{node_id}",
        finished_at=now(),
        result=record,
        result_sha256=result_sha256(record),
    )
    try:
        return entry_id, ctx.envelope_post_blocking(posted)
    except EnvelopeRefused as refused:
        raise Refused(
            f"the Platform refused the commit ({refused.code}): {refused.message}"
        ) from None


def program_of(ws: Workspace, node: dict[str, Any]) -> dict[str, Any]:
    """The program whose frame a node's code is handed: the one the node ran in when it was
    chosen, else the hypothesis's main program."""
    return node.get("program") or hypothesis_of(plan_of(ws), node["hypothesis_id"])["program"]


def _commit(ctx: RunContext, ws: Workspace, node: dict[str, Any]) -> dict[str, Any]:
    """Post the commit entry of ``node`` (its id and the hash of its code, no number), then run
    its code once on the confirmation rows. ``Refused`` when the Platform refuses the commit."""
    program = program_of(ws, node)
    bound = input_sha256(
        ctx, ws, program, tuple(node.get("extra_columns") or ()), node.get("input_version")
    )
    entry_id, receipt = post_commit(ctx, ws, node["node_id"], node["code_sha256"], bound)
    found = state(ws)
    commit = {
        "node_id": node["node_id"],
        "entry_id": entry_id,
        "code_sha256": node["code_sha256"],
        "committed_at": receipt.received_at,
        "confirm": {"status": "pending"},
        **({"chosen": True} if node.get("chosen") else {}),
    }
    found["commits"].append(commit)
    _save(ws, found)
    return confirm(ctx, ws, node["node_id"])


def confirm(ctx: RunContext, ws: Workspace, node_id: str) -> dict[str, Any]:
    """Run the committed code once on the confirmation rows. The job holds a receipt and a closed
    failure word and nothing else; the result waits in the envelope."""
    found = state(ws)
    commit = next(c for c in found["commits"] if c["node_id"] == node_id)
    node = node_of(ws, node_id)
    commit["confirm"] = run_confirm(
        ctx,
        ws,
        program_of(ws, node),
        node["code"],
        tuple(node.get("extra_columns") or ()),
        node.get("input_version"),
    )
    _save(ws, found)
    return commit


def run_confirm(
    ctx: RunContext,
    ws: Workspace,
    program: dict[str, Any],
    code: str,
    extra_columns: tuple[str, ...] = (),
    input_version: int | None = INPUT_VERSION,
) -> dict[str, Any]:
    """Run the committed ``code`` once on the confirmation rows: its status (``held`` with the
    entry id of the sealed result, ``pending`` or ``failed``) and a closed failure word."""
    request = _request(ctx, ws, program, code, "confirm", extra_columns, input_version)
    settings = limits_of(ws)
    try:
        result = ctx.run_job_blocking(
            request,
            timeout_seconds=job_wait(settings),
            queued_timeout_seconds=settings.search_queue_seconds,
        )
    except EnvelopeRefused as refused:
        return {"status": "failed", "failure": f"refused: {refused.code}"}
    if result.receipt is not None:
        return {
            "status": "failed" if result.confirm_failure else "held",
            "failure": result.confirm_failure,
            "entry_id": result.receipt.entry_id,
        }
    if result.status == "failed_technical" and (result.error or "").endswith("in poll"):
        return {"status": "pending", "failure": "no answer in time"}
    return {"status": "failed", "failure": result.not_computed or result.status}


def chosen_code(plan: Any) -> list[dict[str, Any]]:
    """The own-code analyses the locked plan holds for the findings the researcher chose, each as
    the node the confirm runs: its analysis id, hypothesis, tree node, stored code and the extra
    columns it reads. Read from the plan alone, so the job is the plan's, never the agent's."""
    out = []
    for hypothesis in plan.hypotheses:
        for analysis in hypothesis.get("chosen_analyses") or []:
            method = analysis.get("method") or {}
            if analysis.get("approach") != "code":
                continue
            out.append(
                {
                    "node_id": analysis["analysis_id"],
                    "hypothesis_id": hypothesis["id"],
                    "tree_node": analysis["node_id"],
                    "line": analysis.get("line") or "",
                    "code": method.get("code") or "",
                    "stored_sha256": method.get("code_sha256"),
                    "extra_columns": list(method.get("columns") or []),
                    "input_version": method.get("input_version"),
                    "imports": list(method.get("imports") or []),
                    "program": method.get("program") or None,
                }
            )
    return out


def confirm_chosen(ctx: RunContext, ws: Workspace) -> None:
    """Commit and run once on the confirmation rows the stored code of each own-code finding the
    plan locked. Its result is one computation, held in the envelope until the unseal, kept as
    computed once and never a verdict. Code that is missing or whose hash is not the stored one is
    never run: the commit records why, and the package states it."""
    for planned in chosen_code(plan_of(ws)):
        if node_of(ws, planned["node_id"]) is None:
            found = state(ws)
            digest = sha256_of(planned["code"]) if planned["code"] else None
            program = (
                planned.get("program")
                or hypothesis_of(plan_of(ws), planned["hypothesis_id"])["program"]
            )
            found["nodes"].append(
                {
                    **planned,
                    "index": len(found["nodes"]) + 1,
                    "parent": None,
                    "kind": CHOSEN,
                    "status": CHOSEN,
                    "chosen": True,
                    "note": "",
                    "by": "researcher",
                    "researcher_line": None,
                    "code_sha256": digest,
                    "columns": columns_of(program),
                    "at": now(),
                }
            )
            _save(ws, found)
        node = node_of(ws, planned["node_id"])
        commit = next((c for c in state(ws)["commits"] if c["node_id"] == node["node_id"]), None)
        if commit is not None:
            if commit["confirm"]["status"] == "pending":
                confirm(ctx, ws, node["node_id"])
            continue
        if not node["code"] or node["code_sha256"] != node["stored_sha256"]:
            why = "no stored code" if not node["code"] else "the code is not the stored code"
            _chosen_failed(ws, node, why)
            continue
        try:
            _commit(ctx, ws, node)
        except Refused as refused:
            _chosen_failed(ws, node, str(refused))


def _chosen_failed(ws: Workspace, node: dict[str, Any], why: str) -> None:
    found = state(ws)
    found["commits"].append(
        {
            "node_id": node["node_id"],
            "entry_id": None,
            "code_sha256": node["code_sha256"],
            "committed_at": None,
            "confirm": {"status": "failed", "failure": why[:300]},
            "chosen": True,
        }
    )
    _save(ws, found)


def confirm_entry_ids(ws: Workspace) -> list[str]:
    """The confirm results the envelope holds for this run's commits: the unseal names them."""
    confirms = [
        confirm
        for c in state(ws)["commits"]
        for confirm in (c["confirm"], (c.get("second") or {}).get("confirm") or {})
    ]
    return sorted(c["entry_id"] for c in confirms if c.get("entry_id"))


def is_search_entry(entry_id: str) -> bool:
    """A commit entry or the confirm result of one: held by the search, not by a program."""
    return entry_id.startswith((COMMIT_PREFIX, CONFIRM_PREFIX))


def keep_released(ws: Workspace, entries: list[Any]) -> None:
    """Keep what the unseal released for each confirm: the estimate of the one computation, or the
    reason it has none. The result is read as a job result and only its estimate and error stay."""
    found = state(ws)
    wanted = {}
    for c in found["commits"]:
        wanted[c["confirm"].get("entry_id")] = c["confirm"]
        if (c.get("second") or {}).get("confirm"):
            wanted[c["second"]["confirm"].get("entry_id")] = c["second"]["confirm"]
    for entry in entries:
        confirm = wanted.get(entry.entry_id)
        if confirm is None:
            continue
        try:
            result = JobResult.model_validate(entry.result)
        except ValueError:
            confirm["released"] = {"reason": "the released result is not a job result"}
            continue
        bundle = result.bundle
        released: dict[str, Any] = {"status": result.status}
        if bundle is not None and bundle.estimate is not None:
            released["estimate"] = bundle.estimate.model_dump(mode="json")
            released["n_rows"] = bundle.n_rows
            if bundle.n_units is not None:
                released["n_units"] = bundle.n_units
            released["support"] = bundle.support
        else:
            released["reason"] = (
                (bundle.error.type if bundle is not None and bundle.error else None)
                or result.not_computed
                or result.error
                or result.status
            )
        confirm["released"] = released
    tolerance = limits_of(ws).second_agent_tolerance
    for commit in found["commits"]:
        second = commit.get("second")
        if second is not None and commit["confirm"]["status"] == "held":
            second["second_path"] = (
                unproven(second["cause"])
                if second.get("cause")
                else compare_estimates(
                    (commit["confirm"].get("released") or {}).get("estimate"),
                    ((second.get("confirm") or {}).get("released") or {}).get("estimate"),
                    tolerance,
                    commit["confirm"].get("released"),
                    (second.get("confirm") or {}).get("released"),
                )
            )
    _save(ws, found)


# -- what the package states ---------------------------------------------------------------------


def multiverse(ws: Workspace) -> list[dict[str, Any]]:
    """One row per approach tried, each from a run result: its status, the held-out diagnostics the
    harness computed, its estimate on the exploration rows and, for the committed one, the confirm
    run. No row
    holds text of the model but the note, which carries no number."""
    settings = limits_of(ws)
    commits = {c["node_id"]: c for c in state(ws)["commits"]}
    stopped = dropped(ws) is not None
    rows = []
    for node in nodes_of(ws):
        commit = commits.get(node["node_id"])
        row = {
            "node_id": node["node_id"],
            "hypothesis_id": node["hypothesis_id"],
            "kind": node["kind"],
            "parent": node.get("parent"),
            "status": node["status"],
            "code_sha256": node["code_sha256"],
            "columns": node["columns"],
            "note": node.get("note") or "",
            "by": node.get("by") or "agent",
            "researcher_line": node.get("researcher_line"),
            "n_rows": node.get("n_rows"),
            "diagnostics": node.get("diagnostics"),
            "error": node.get("error"),
            "reason": node.get("reason"),
            "eligible": eligible(node, settings),
            "exploration": node.get("exploration"),
            "committed": commit is not None,
            "completed": not stopped,
            **({"chosen": True, "tree_node": node.get("tree_node")} if node.get("chosen") else {}),
        }
        if commit is not None:
            row["confirm"] = commit["confirm"]
            if commit["confirm"]["status"] == "held":
                row["computation"], row["second_path"] = second_computation_of(commit)
        rows.append(row)
    return rows


def second_computation_of(commit: dict[str, Any]) -> tuple[str, dict[str, Any] | None]:
    """The S5 state of a committed approach whose confirm run held a result, and its
    ``second_path`` record. ``agreed`` and ``computations_differ`` need the second agent's sealed
    result released, so before the unseal a second result that is held reads ``awaiting_unseal``
    and has no record; a second computation that gave nothing is ``computed_once`` with its
    cause."""
    second = commit.get("second")
    if second is None:
        return COMPUTED_ONCE, unproven("second_agent_not_run: no second computation was started")
    found = second.get("second_path")
    if found is None:
        if second.get("cause"):
            return COMPUTED_ONCE, unproven(second["cause"])
        return AWAITING, None
    state_of = {EQUAL: AGREED, DIFFERS: COMPUTATIONS_DIFFER}.get(found["status"], COMPUTED_ONCE)
    return state_of, found


def second_code(ws: Workspace, node_id: str) -> str | None:
    """The code the second agent committed for the approach ``node_id``, for the package."""
    commit = next((c for c in state(ws)["commits"] if c["node_id"] == node_id), None)
    return ((commit or {}).get("second") or {}).get("code")


def gaps(ws: Workspace) -> list[str]:
    """The limits of the search the package states: approaches the busy sandbox never ran, and a
    commit whose confirm gave no result."""
    found = state(ws)
    out = []
    if found["dropped"]:
        out.append(
            "the approach search did not complete: " + found["dropped"]["reason"] + "; the "
            "unseal named the locked programs alone and the approaches below are not completed"
        )
    busy = [n["node_id"] for n in found["nodes"] if n["status"] == BUSY]
    if busy:
        out.append(
            "not run, sandbox busy after one more try: " + ", ".join(busy) + "; "
            "they were never scored or debugged"
        )
    for commit in [] if found["dropped"] else found["commits"]:
        status = commit["confirm"]
        if status["status"] != "held":
            out.append(
                f"the confirm run of {commit['node_id']} gave no result ({status['status']}"
                + (f", {status['failure']}" if status.get("failure") else "")
                + ")"
            )
    return out


def _s5_words(computation: str, found: dict[str, Any] | None) -> str:
    """The package's sentence for the S5 state: what the second computation is and what it gave."""
    how = "another agent of the same model rewrote the analysis from the locked specification"
    reason = (found or {}).get("reason")
    if computation == AGREED:
        return (
            f"agreed: {how}, and its estimate and intervals match "
            "(independent code, not an independent line of thought)"
        )
    if computation == COMPUTATIONS_DIFFER:
        return f"computations differ: {how}, and {reason}"
    if computation == AWAITING:
        return "second computation committed; its result is sealed until the unseal"
    return f"computed once: {reason or 'the second computation is not released'}"


def _fmt(value: Any) -> str:
    return "none" if value is None else f"{value:.4g}" if isinstance(value, float) else str(value)


def added_analyses(ws: Workspace, clock: datetime) -> list[dict[str, Any]]:
    """The multiverse as exploratory analyses of the package, one per approach. Each reason is
    composed from the run result of that approach; the committed one adds its confirm run, kept as
    computed once and never a verdict."""
    out = []
    for row in multiverse(ws):
        if row.get("chosen"):  # locked with the plan: an analysis of the plan, not added after it
            continue
        hid = row["hypothesis_id"]
        diag = row["diagnostics"] or {}
        if row["status"] == SCORED:
            said = (
                f"scored on the exploration rows by {diag.get('folds')}-fold cross-validation: "
                f"outcome loss {_fmt(diag.get('outcome_cv_loss'))}, exposure loss "
                f"{_fmt(diag.get('exposure_cv_loss'))}, share outside the overlap bounds "
                f"{_fmt(diag.get('overlap_outside_share'))}, largest weighted imbalance "
                f"{_fmt(diag.get('smd_max'))}; "
                + ("inside the locked bounds" if row["eligible"] else "outside the locked bounds")
            )
        elif row["status"] == ERROR:
            err = row["error"] or {}
            said = (
                f"failed in the {err.get('phase')} phase with {err.get('type')} "
                f"at line {err.get('line')}"
            )
        elif row["status"] == BUSY:
            said = "not run: the sandbox was busy after one more try; never scored"
        else:
            said = f"not scored: {row['reason'] or row['status']}"
        if row["committed"]:
            confirm_state = row["confirm"]
            released = confirm_state.get("released") or {}
            estimate = released.get("estimate")
            if estimate:
                said += (
                    f"; committed, then run once on the confirmation rows: estimate "
                    f"{_fmt(estimate['value'])} (95% interval {_fmt(estimate['ci_low'])} to "
                    f"{_fmt(estimate['ci_high'])}, {estimate['n_used']} rows); "
                    + _s5_words(row["computation"], row["second_path"])
                )
            else:
                why = (
                    released.get("reason")
                    or confirm_state.get("failure")
                    or confirm_state["status"]
                )
                said += f"; committed, its confirm run gave no result ({why})"
        out.append(
            {
                "analysis_id": f"search-{row['node_id']}",
                "analysis_class": "exploratory",
                "hypothesis_ids": [hid],
                "metric_id": f"{hid}-estimate",
                "estimand": (
                    f"the locked estimand of {hid}, by approach {row['node_id']} ({row['kind']})"
                ),
                "comparison": "an approach the Engineer tried against the locked program",
                "method": "analysis code run in the sandbox; the choice reads held-out diagnostics",
                "interval": None,
                "unit_of_analysis": "row",
                "multiplicity": None,
                "failure_policy": "An approach that fails is kept with its reason, never judged.",
                "decision": None,
                "added_at": clock.isoformat(),
                "reason": said
                if row["completed"]
                else f"not completed, the search stopped: {said}",
            }
        )
    return out


def available(ws: Workspace) -> str | None:
    """Why the search cannot run, or None."""
    if ws.get("blind_end"):
        return "the run ended before the unseal, so there is nothing to search"
    if dropped(ws) is not None:
        return "the approach search stopped; the run goes on with the locked programs alone"
    try:
        snapshot_of(ws)
    except (KeyError, ValueError):
        return "the run holds no snapshot"
    return None
