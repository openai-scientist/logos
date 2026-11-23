"""The blind investigation before the unseal, as a blind review of a trial does it: the Engineer
looks at the confirmation rows with the outcome-blind checks of ``logos_tables.blind_review`` and
never along the exposure arm of an outcome. Code runs every check, through the seal of
``logos_tables.firewall.blind_call``; the agent picks the checks and states what it finds.

Each finding names a condition the plan declares for its hypothesis (``conditions``) or a rung of
the plan's if-then tree (``rung:<signal>``), and code classifies it:

- ``within_plan``: the rung is registered. Code ran its locked rule on the dry runs before the
  agent acted, and the finding carries what that rule did.
- ``amendment``: the researcher approved a change of the main program that the agent proposed for
  a finding outside the registered rungs, one of ``CHANGES``. Code builds the amended program,
  computes it on the same rows with the same seed and seals it in the envelope as a second
  confirmatory result; the locked result stays final. The change record, labelled
  ``before_unseal``, goes into the deviation log. After the unseal the amended result is the
  primary one and the locked one is reported as a sensitivity analysis.
- ``limitation``: any other finding. It is a gap of the run.

The agent never changes the plan and never runs a confirmatory analysis. The report closes with a
hash when the results are unsealed; it holds the answers of blind checks only, so no estimate. The
investigation never blocks the run: once the checks the settings allow are spent no new check runs,
while findings for the checks that ran are still recorded, and the unseal goes on with what was
investigated."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from typing import Any

from logos_contract import JobRequest
from logos_contract.artifacts import IndexedExperiment, RowFilter
from logos_contract.artifacts.dataset import NUMERIC_MEASURES
from logos_contract.handoff import AnalysisPlan
from logos_contract.jobs import TableAsk, TableCall
from logos_engine import EnvelopeRefused, RunContext
from logos_engine.harness import Actor, Workspace
from logos_engine.publish import PlatformClosed, PlatformError
from logos_tables.firewall import blind_call
from logos_tables.harmonise import is_numeric, numbers_of
from logos_tables.relations import Rows

from logos_execution import branches, names, programs
from logos_execution.data import tables
from logos_execution.data.tables import part_rows
from logos_execution.workspace import (
    DataUnavailable,
    held,
    hypothesis_of,
    input_path,
    limits_of,
    listing,
    mapping,
    now,
    plan_of,
    put,
    snapshot_of,
)

KEY = "investigation"
WITHIN_PLAN, AMENDMENT, LIMITATION = "within_plan", "amendment", "limitation"
BEFORE_UNSEAL = "before_unseal"
RUNG = "rung:"
#: The checks the Engineer may ask for; each is an outcome-blind operation of ``logos_tables``.
CHECKS = (
    "marginals",
    "balance",
    "positivity",
    "sparsity",
    "missing_by",
    "reliability",
    "collinearity",
)
#: The keys of a hypothesis entry of the plan whose entries are conditions it declares on the data.
DECLARED = (
    "outcome_requirements",
    "population_limitations",
    "unit_limitations",
    "break_limitations",
    "floor_ceiling_limitations",
    "sensitivity_requests",
    "outcome_data_issues",
)
_SHOWN = 160  # characters of a declared condition shown as its text
#: The changes of a main program an amendment may make, each one code can apply and compute.
CHANGES = ("drop_covariate", "trim_to_overlap")


def report(ws: Workspace) -> dict[str, Any]:
    """The investigation so far: its checks, its findings and, once closed, when and its hash."""
    found = mapping(ws, KEY)
    return {"checks": [], "findings": [], "closed": None, **found}


def closed(ws: Workspace) -> bool:
    return report(ws)["closed"] is not None


def computed_from(program: dict[str, Any], names: list[str]) -> list[str]:
    """``names`` and every column a transform of ``program`` computes them from, followed through
    each step: the source of a log or a z-score, each item of a scale, the column a collapse or a
    binarization reads. A transform without ``into`` changes its variables in place."""
    found = dict.fromkeys(str(n) for n in names)
    transforms = list(program.get("transforms") or [])
    grown = True
    while grown:
        grown = False
        for transform in transforms:
            sources = [str(v) for v in transform.get("variables") or []]
            targets = [str(transform["into"])] if transform.get("into") else sources
            if any(t in found for t in targets) and any(s not in found for s in sources):
                found |= dict.fromkeys(sources)
                grown = True
    return list(found)


def sealed_outcomes(plan: AnalysisPlan) -> list[str]:
    """Every column whose relation with an exposure the envelope holds: the outcome of each
    program of the plan with every column it is computed from, and the variable of each negative
    control. A blind check declares them all, and the guard shuffles each of them."""
    found: dict[str, None] = {}
    for slot in programs.slots(plan, sensitivity=True):
        program = slot.program or {}
        found |= dict.fromkeys(computed_from(program, list(program.get("outcome") or [])))
        if slot.variable:
            found[slot.variable] = None
    return list(found)


def _text(entry: Any) -> str:
    if isinstance(entry, dict):
        words = [f"{k}: {v}" for k, v in entry.items() if isinstance(v, str | int | float)]
        text = "; ".join(words)
    else:
        text = str(entry)
    return text[:_SHOWN]


def conditions(plan: AnalysisPlan, hid: str) -> dict[str, str]:
    """The conditions on the data that hold the analysis of ``hid`` valid, by id: the overlap of
    the exposure arms across the covariates, the measurement of each variable of the main program,
    and each entry the plan declares under ``DECLARED`` (``<key>:<n>``, counted from 1)."""
    hypothesis = hypothesis_of(plan, hid) or {}
    program = hypothesis.get("program") or {}
    exposure = ", ".join(program.get("exposure") or [])
    found = {
        "positivity": f"every arm of {exposure} occurs across the values of the covariates",
    }
    for role in ("outcome", "exposure", "covariates"):
        for name in program.get(role) or []:
            found[f"measurement:{name}"] = f"{name} measures what the plan says, in its unit"
    for key in DECLARED:
        for number, entry in enumerate(hypothesis.get(key) or [], 1):
            found[f"{key}:{number}"] = _text(entry)
    return found


def rungs(plan: AnalysisPlan) -> dict[str, str]:
    """The rungs of the plan's if-then tree, by id (``rung:<signal>``), with their status."""
    return {
        f"{RUNG}{signal}": str(entry.get("status") or "")
        for signal, entry in branches.tree_of(plan).items()
    }


def _main(plan: AnalysisPlan, hid: str) -> dict[str, Any]:
    return (hypothesis_of(plan, hid) or {}).get("program") or {}


def check_args(
    plan: AnalysisPlan,
    hid: str,
    check: str,
    columns: list[str] | None,
    items: list[str] | None,
    min_cell: int,
    numeric: Callable[[str], bool],
) -> dict[str, Any]:
    """The arguments of ``check`` for the main program of ``hid``: its exposure, covariates and
    variables by default, every outcome of the sealed analysis declared. ``numeric`` tells
    whether a column holds numbers."""
    program = _main(plan, hid)
    exposure = (program.get("exposure") or [""])[0]
    covariates = list(program.get("covariates") or [])
    derived = {str(t["into"]) for t in program.get("transforms") or [] if t.get("into")}
    outcome = computed_from(program, list(program.get("outcome") or []))
    variables = [
        *[n for n in outcome if n not in derived],
        *program.get("exposure", []),
        *covariates,
    ]
    base = {"outcomes": sealed_outcomes(plan), "min_cell": min_cell}
    if check in ("marginals", "sparsity"):
        found = {**base, "columns": columns or variables}
        return found | ({"below": 2 * min_cell} if check == "sparsity" else {})
    if check in ("balance", "positivity"):
        return {**base, "exposure": exposure, "covariates": columns or covariates}
    if check == "missing_by":
        return {**base, "exposure": exposure, "columns": columns or variables, "by": covariates}
    if check == "reliability":
        return {**base, "items": items or []}
    if check == "collinearity":

        def column(name: str) -> dict[str, str]:
            return {"name": name, "kind": "numeric" if numeric(name) else "categorical"}

        return {
            **base,
            "exposure": column(exposure),
            "covariates": [column(c) for c in columns or covariates],
            "max_levels": 20,
        }
    raise ValueError(f"unknown check {check}")


def run_check(
    ctx: RunContext,
    ws: Workspace,
    hid: str,
    check: str,
    columns: list[str] | None = None,
    items: list[str] | None = None,
) -> dict[str, Any]:
    """Run one blind check on the confirmation rows and keep it in the report. Its answer passes
    the seal: an answer that reads an outcome with another column is withheld. A table the
    Platform sent is read here; a table held on the researcher's machine is read by its runner,
    asked with the sealed outcomes so that the runner's guard applies the same seal.
    ``DataUnavailable`` when neither can answer."""
    plan, limits = plan_of(ws), limits_of(ws)
    if _sent(ctx, ws):
        found = held(ctx, ws)
        rows = found.primary[part_rows(found.labels, names.CONFIRMATION)]
        args = check_args(
            plan,
            hid,
            check,
            columns,
            items,
            limits.min_cell,
            lambda name: name in rows.columns and is_numeric(rows[name]),
        )
        answer = blind_call(rows, check, args, args["outcomes"])
    else:
        numeric = {
            str(d.get("column")) for d in snapshot_of(ws).dictionary if d.get("type") == "numeric"
        }
        args = check_args(plan, hid, check, columns, items, limits.min_cell, numeric.__contains__)
        answer = _runner_answer(ctx, ws, check, args)
    done = report(ws)
    entry = {
        "id": f"C{len(done['checks']) + 1}",
        "hypothesis_id": hid,
        "check": check,
        "args": {k: v for k, v in args.items() if k not in ("outcomes", "rows")},
        "answer": answer,
        "at": now(),
    }
    put(ws, KEY, {**done, "checks": [*done["checks"], entry]})
    return entry


def _sent(ctx: RunContext, ws: Workspace) -> bool:
    """Whether the Platform sent the primary file, so that the engine reads it itself."""
    try:
        input_path(ctx, ws, str(tables.primary_source(snapshot_of(ws)).get("id")))
    except (DataUnavailable, ValueError):
        return False
    return True


def _runner_answer(
    ctx: RunContext, ws: Workspace, check: str, args: dict[str, Any]
) -> dict[str, Any]:
    """The answer of one blind check from the runner next to the data: a table job on the
    confirmation rows, sealed by the outcomes the check declares and never unsealed."""
    snapshot = snapshot_of(ws)
    source = tables.primary_source(snapshot)
    dataset = dict(ctx.params.get("dataset") or {})
    version = dataset.get("dataset_version_id") or source.get("dataset_version_id")
    if not version:
        raise DataUnavailable("the run names no dataset version, so no runner can be asked")
    rows = Rows(
        seed_sha256=str(source["sha256"]),
        fractions=snapshot.split["fractions"],
        unit_column=tables.split_unit(snapshot),
        outcomes=list(snapshot.split.get("outcomes") or []),
        parts=[names.CONFIRMATION],
    )
    ask = TableAsk(
        filename=str(source.get("filename") or "dataset"),
        recipe=tables.cleaning_recipe(snapshot),
        calls=[TableCall(op=check, args={**args, "rows": rows.model_dump(mode="json")})],
        blind_outcomes=list(args["outcomes"]),
    )
    request = JobRequest(
        kind="table", dataset_version_id=str(version), snapshot_sha256=rows.seed_sha256, table=ask
    )
    result = ctx.run_job_blocking(request, timeout_seconds=limits_of(ws).table_job_timeout_seconds)
    if result.status != "done" or not result.table:
        raise DataUnavailable(
            f"the runner job ended {result.status}: {result.error or 'no answer'}"
        )
    return result.table[0]


def classify(plan: AnalysisPlan, refers_to: str) -> tuple[str, str]:
    """The class of a finding that names ``refers_to``, and what code knows of it."""
    status = rungs(plan).get(refers_to)
    if status == branches.REGISTERED:
        return WITHIN_PLAN, "the plan registered this rung; code ran its locked rule before"
    if status is not None:
        return LIMITATION, f"the rung is {status or 'not registered'}, so code runs no rule for it"
    return LIMITATION, "no registered rung answers it"


def ran(ws: Workspace, refers_to: str, hid: str) -> list[str]:
    """What the registered rung's locked rule did for the programs of ``hid``."""
    signal = refers_to.removeprefix(RUNG)
    return [
        f"{b['experiment_id']}: {b['result']}: {b['detail']}"
        for b in listing(ws, branches.LOG)
        if b["signal"] == signal and b["hypothesis_id"] == hid
    ] or ["the rule did not fire: its signal stayed under the locked threshold"]


def record(
    ws: Workspace, hid: str, check_id: str, refers_to: str, observation: str
) -> dict[str, Any]:
    """Keep a finding with the class code gives it."""
    plan = plan_of(ws)
    kind, detail = classify(plan, refers_to)
    done = report(ws)
    entry = {
        "id": f"F{len(done['findings']) + 1}",
        "hypothesis_id": hid,
        "check": check_id,
        "refers_to": refers_to,
        "observation": observation,
        "class": kind,
        "detail": detail,
    }
    if kind == WITHIN_PLAN:
        entry["rule_ran"] = ran(ws, refers_to, hid)
    put(ws, KEY, {**done, "findings": [*done["findings"], entry]})
    return entry


def amended_program(
    ctx: RunContext, ws: Workspace, hid: str, change: str, column: str
) -> IndexedExperiment:
    """The main program of ``hid`` with ``change`` applied to its covariate ``column``.
    ``drop_covariate`` takes the covariate out of the adjustment. ``trim_to_overlap`` keeps the
    rows where a numeric covariate lies inside the range every exposure arm covers on the
    confirmation rows, read from the exposure and the covariate only. ``ValueError`` says why a
    change does not apply."""
    main = programs.main_program(plan_of(ws), hid)
    if column not in main.covariates:
        raise ValueError(
            f"{column} is not a covariate of {main.experiment_id}; its covariates are "
            + (", ".join(main.covariates) or "none")
        )
    if change == "drop_covariate":
        return main.model_copy(update={"covariates": [c for c in main.covariates if c != column]})
    found = held(ctx, ws)
    rows = found.primary[part_rows(found.labels, names.CONFIRMATION)]
    exposure = main.exposure[0]
    if not is_numeric(rows[column]):
        raise ValueError(f"{column} is not numeric; only a numeric covariate is trimmed")
    measure = next(
        (d.get("measure") for d in snapshot_of(ws).dictionary if d.get("column") == exposure), None
    )
    if measure in NUMERIC_MEASURES and is_numeric(rows[exposure]):
        raise ValueError(f"the exposure {exposure} is read as a number and has no arms to overlap")
    ranges = numbers_of(rows[column]).groupby(rows[exposure]).agg(["min", "max"]).dropna()
    if len(ranges) < 2:
        raise ValueError(f"fewer than two exposure arms hold {column}")
    low, high = float(ranges["min"].max()), float(ranges["max"].min())
    if low > high:
        raise ValueError(f"the exposure arms do not overlap in {column}")
    kept = RowFilter(variable=column, min=low, max=high)
    return main.model_copy(update={"population": [*main.population, kept]})


def amended(ws: Workspace, hid: str) -> bool:
    """Whether ``hid`` has an amendment already: a hypothesis is amended once."""
    return any(
        f["class"] == AMENDMENT and f["hypothesis_id"] == hid for f in report(ws)["findings"]
    )


def amend(
    ctx: RunContext,
    ws: Workspace,
    finding_id: str,
    program: IndexedExperiment,
    change: str,
    column: str,
    reason: str,
) -> dict[str, Any]:
    """Turn a finding into the amendment the researcher approved: compute the amended ``program``
    and seal it as a second result, then keep the change record, labelled ``before_unseal``, in
    the deviation log and in the finding. A computation or a post that fails leaves the locked
    result alone and becomes a gap; a closed stage run propagates."""
    done = report(ws)
    findings = [dict(f) for f in done["findings"]]
    finding = next(f for f in findings if f["id"] == finding_id)
    entry_id = programs.amended_entry(program.experiment_id)
    amendment = {
        "entry_id": entry_id,
        "finding": finding_id,
        "change": change,
        "column": column,
        "label": BEFORE_UNSEAL,
        "program": program.model_dump(mode="json"),
    }
    posted: dict[str, Any]
    try:
        result = programs.compute_amended(ctx, ws, program, amendment)
        if result.get("estimate") is None:
            # a result with no estimate never stands in for the locked one: nothing is posted
            posted = {
                "error": f"the amended analysis did not compute: {result.get('not_computed')}"
            }
        else:
            posted = programs.post_amended(ctx, ws, result)
    except PlatformClosed:
        raise
    except (EnvelopeRefused, PlatformError) as error:
        posted = {"error": f"the Platform did not take the amended result: {error}"}
    except Exception as error:  # noqa: BLE001 - a failed computation is the amendment's gap
        posted = {"error": programs.failure_reason(error)}
    put(ws, "envelope", {**mapping(ws, "envelope"), entry_id: posted})
    change_record = {
        "kind": AMENDMENT,
        "label": BEFORE_UNSEAL,
        "what": f"amendment before the unseal of {program.experiment_id}: {change} of {column}",
        "why": reason,
        "refers_to": finding["refers_to"],
        "finding": finding_id,
        "approved_by": "user",
        "at": now(),
        # code computed the change, so the run status of the program reads it as deviated
        "actor": Actor.code.value,
        "amendment": amendment,
        **{k: v for k, v in posted.items() if k in ("result_sha256", "received_at", "error")},
    }
    finding |= {"class": AMENDMENT, "change_record": change_record}
    put(ws, "deviations", [*listing(ws, "deviations"), change_record])
    put(ws, KEY, {**done, "findings": findings})
    return finding


def amendments(ws: Workspace) -> list[dict[str, Any]]:
    """The change record of every amendment whose result was sealed."""
    return [
        f["change_record"]
        for f in report(ws)["findings"]
        if f["class"] == AMENDMENT and "result_sha256" in f["change_record"]
    ]


def close(ws: Workspace, ended_by: str) -> dict[str, Any]:
    """Close the report, once: its hash covers the checks and the findings. Later calls keep the
    first closing."""
    done = report(ws)
    if done["closed"] is not None:
        return done
    body = {"checks": done["checks"], "findings": done["findings"]}
    digest = hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    shut = {**done, "closed": {"at": now(), "ended_by": ended_by, "sha256": digest}}
    put(ws, KEY, shut)
    return shut


def gaps(ws: Workspace) -> list[str]:
    """Each limitation the investigation found, in fixed words around the agent's observation,
    and each approved amendment whose amended result was not sealed."""
    found = report(ws)["findings"]
    return [
        f"limitation found before the unseal ({f['id']}, {f['hypothesis_id']}, "
        f"{f['refers_to']}): {f['observation']}"
        for f in found
        if f["class"] == LIMITATION
    ] + [
        f"the amended analysis of {f['hypothesis_id']} ({f['id']}) was not sealed: "
        f"{f['change_record']['error']}"
        for f in found
        if f["class"] == AMENDMENT and "error" in f["change_record"]
    ]
