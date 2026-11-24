"""The variance inflation factor of the default covariates and the exposure of each hypothesis,
computed by code before the agent starts.

One ``collinearity`` call of ``logos_tables.ops`` per distinct exposure and covariate set, over the
rows outside the confirmation part. The call names the exposure and the covariates only, so it
reads no outcome and may run before the results are unsealed. A factor above ``collinearity_vif``
raises the signal ``collinear_covariates`` with those columns as refs and enters the plan of the
hypothesis. Code drops nothing: the plan lists the factors, and the researcher merges, drops or
accepts the columns with a reason. A check that cannot run leaves a note in the plan and never
stops the run."""

from __future__ import annotations

from typing import Any

from logos_contract.artifacts import InfoTier, Signal, SignalKind, SignalRefs, SignalSeverity
from logos_engine import RunContext, StepError
from logos_engine.harness import Actor, Workspace, add_signal
from logos_tables.collinearity import VIF_CAP

from logos_experiment_design import adjustment, covariates, releases
from logos_experiment_design.workspace import limits_of, mapping, put, variables_of

CHECK = "collinearity"
RECORDS = "collinearity"


def collinearity_args(ws: Workspace, exposure: str, names: list[str]) -> dict[str, Any]:
    """The arguments of the ``collinearity`` call: the exposure and the covariates, over the rows a
    release may read. They name no outcome."""
    limits = limits_of(ws)
    return releases.with_rows(
        ws,
        {
            "exposure": covariates._column(ws, exposure),
            "covariates": [covariates._column(ws, name) for name in names],
            "min_cell": limits.min_cell,
            "max_levels": limits.max_levels,
        },
    )


def _answered(answer: dict[str, Any]) -> dict[str, float]:
    return {item["column"]: item["vif"] for item in answer[CHECK]["vif"]}


def _signal(ctx: RunContext, ws: Workspace, hid: str, record: dict[str, Any]) -> None:
    flagged = record["flagged"]
    add_signal(
        ws,
        Signal(
            kind=SignalKind.collinear_covariates,
            layer="L2",
            severity=SignalSeverity.major,
            stage=ctx.engine_key,
            refs=SignalRefs(object="covariates", columns=flagged, hypotheses=[hid]),
            info_tier=InfoTier.i1,
            detail=(
                f"{hid}: the variance inflation factor of {', '.join(flagged)} is above "
                f"{record['limit']:g}"
            ),
        ),
    )


def prelude_collinearity(ctx: RunContext, ws: Workspace) -> None:
    """Compute the factors of every hypothesis that has default covariates, keep them under
    ``collinearity`` and raise one signal for each hypothesis with a factor above the limit."""
    limit = limits_of(ws).collinearity_vif
    hypotheses = list(ws.get("hypotheses") or [])
    wanted: dict[str, str] = {}
    calls: dict[str, dict[str, Any]] = {}
    for h in hypotheses:
        names = covariates.default_of(ws, h["id"])
        if len(h["exposure"]) == 1 and names:
            args = collinearity_args(ws, h["exposure"][0], names)
            wanted[h["id"]] = releases.sha256_of(args)
            calls.setdefault(wanted[h["id"]], args)
    answers: dict[str, dict[str, Any]] = {}
    failure: str | None = None
    if calls:
        try:
            _, results = releases.ask(ctx, ws, list(calls.values()), op=CHECK)
            answers = dict(zip(calls, results, strict=True))
        except StepError as exc:
            failure = str(exc)
    records: dict[str, Any] = {}
    for h in hypotheses:
        if h["id"] not in wanted:
            continue
        answer = answers.get(wanted[h["id"]])
        record: dict[str, Any] = {"limit": limit, "vif": {}, "flagged": [], "failed": None}
        if answer is None:
            record["failed"] = failure or "the check could not run"
        elif "error" in answer:
            record["failed"] = f"the data host answered: {answer['error']}"
        else:
            record["vif"] = _answered(answer)
            record["flagged"] = [n for n, v in record["vif"].items() if v > limit]
            record["reason"] = answer[CHECK].get("reason")
        records[h["id"]] = record
        if record["flagged"]:
            _signal(ctx, ws, h["id"], record)
    put(ws, RECORDS, records, Actor.code)


def prelude_exposure_copies(ctx: RunContext, ws: Workspace) -> None:
    """Find, for each exposure, the dictionary columns that are a copy of it: one ``collinearity``
    call of the exposure with each column alone, over the rows before the lock. A factor at
    ``VIF_CAP`` means one of the two is a linear function of the other (the number of a coded
    text column, the text of a number). Kept under ``adjustment.EXPOSURE_COPIES``; every
    adjustment set, a comparison included, leaves such a column out. An outcome, a key and a date
    are never asked; a column the call skips (one value, too many levels) is listed as unchecked.
    A check that cannot run leaves a note and drops nothing."""
    outcomes = {name for h in ws.get("hypotheses") or [] for name in h["outcome"]}
    exposures = sorted(
        {h["exposure"][0] for h in ws.get("hypotheses") or [] if len(h["exposure"]) == 1}
    )
    asked: dict[tuple[str, str], str] = {}
    calls: dict[str, dict[str, Any]] = {}
    for exposure in exposures:
        for name, row in variables_of(ws).items():
            if (
                name == exposure
                or name in outcomes
                or row.get("role") == "key"
                or row.get("type") == "date"
            ):
                continue
            args = collinearity_args(ws, exposure, [name])
            asked[(exposure, name)] = releases.sha256_of(args)
            calls.setdefault(asked[(exposure, name)], args)
    answers: dict[str, dict[str, Any]] = {}
    failure: str | None = None
    if calls:
        try:
            _, results = releases.ask(ctx, ws, list(calls.values()), op=CHECK)
            answers = dict(zip(calls, results, strict=True))
        except StepError as exc:
            failure = str(exc)
    records: dict[str, Any] = {}
    for exposure in exposures:
        record: dict[str, Any] = {"columns": [], "unchecked": {}, "failed": failure}
        for (owner, name), sha in asked.items():
            answer = answers.get(sha)
            if owner != exposure or answer is None:
                continue
            if "error" in answer:
                record["unchecked"][name] = f"the data host answered: {answer['error']}"
                continue
            found = answer[CHECK]
            if any(item["vif"] >= VIF_CAP for item in found["vif"]):
                record["columns"].append(name)
            skipped = {item["column"]: item["reason"] for item in found["skipped"]}
            of_exposure = f"exposure_{skipped[exposure]}" if exposure in skipped else None
            if why := skipped.get(name) or of_exposure or found.get("reason"):
                record["unchecked"][name] = why
        records[exposure] = record
    put(ws, adjustment.EXPOSURE_COPIES, records, Actor.code)


def without_copies(
    ctx: RunContext, ws: Workspace, hid: str, exposure: str, columns: list[str]
) -> list[str]:
    """``columns`` less each one that is exactly or almost a linear function of the others and the
    exposure (a factor at ``VIF_CAP``): the later column in the card order goes first, the factors
    are read again on the rest, and each column dropped is a decided line with its factor. A check
    that cannot run drops nothing."""
    kept = list(columns)
    order = list(variables_of(ws))
    while kept:
        try:
            _, answers = releases.ask(ctx, ws, [collinearity_args(ws, exposure, kept)], op=CHECK)
        except StepError:
            break
        answer = answers[0] if answers else {}
        if not answer or "error" in answer:
            break
        factors = {i["column"]: i["vif"] for i in answer[CHECK]["vif"] if i["column"] in kept}
        flagged = [c for c, v in factors.items() if v >= VIF_CAP]
        if not flagged:
            break
        drop = max(flagged, key=lambda c: order.index(c) if c in order else -1)
        kept.remove(drop)
        ws.note_decided(
            f"{hid}: {drop} is left out of the main set: it is exactly or almost a linear "
            f"function of {exposure} and the other columns of the set (variance inflation factor "
            f"{factors[drop]:.3g}, at the cap {VIF_CAP:g}), and it comes later in the data card "
            "than the columns it copies. To reverse, leave out a column it copies instead."
        )
    return kept


def plan_entry(ws: Workspace, hid: str) -> dict[str, Any]:
    """What the plan of ``hid`` says of the factors: the limit and the columns above it with their
    factors, or why the check could not run. Empty when the check found nothing to list."""
    record = mapping(ws, RECORDS).get(hid) or {}
    if record.get("failed"):
        return {"failed": record["failed"]}
    if not record.get("flagged"):
        return {}
    return {
        "limit": record["limit"],
        "vif": {name: record["vif"][name] for name in record["flagged"]},
    }


def plan_lines(item: dict[str, Any]) -> list[str]:
    """The lines the plan document prints for ``plan_entry`` of one hypothesis."""
    entry = item.get("collinearity") or {}
    if entry.get("failed"):
        return [
            "- Limitation: code could not check the covariates for collinearity "
            f"({entry['failed']})."
        ]
    if not entry:
        return []
    shown = ", ".join(f"{name} ({value:.3g})" for name, value in sorted(entry["vif"].items()))
    return [
        "- Limitation: the variance inflation factor of these columns is above "
        f"{entry['limit']:g}: {shown}. The plan keeps them all; the researcher may merge them, "
        "drop one, or accept the set with a reason."
    ]
