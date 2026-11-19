"""A column fixed before the exposure, as a premise of the main design.

Time fixed before the exposure rules out a mediator and a collider of the pair. A column whose
order in force an agent stated on a checked ground (``before``, standing) and that no judgment for
the pair makes ``not_a_cause``, ``mediator``, ``collider`` or ``contested`` is never left out
without a word, whatever role an agent could or could not state for it. Code reads, on the
exploration rows alone, the classical criterion of a common cause as far as code can show it: the
column is fixed before the exposure (its passage), related to the exposure, and related to the
outcome given the exposure (the table operation ``partial_association``, which reads no other
part, S2). The numbers are the premise's grounds.

A column the rows relate to both ends, or whose relation to an end could not be read, enters the
main design as a stated premise (``ledger.standing_orders``); the design without it stays a locked
comparison (``timing.single_forks``), so the finding shows whether the claim turns on it. A column
the rows show unrelated to an end does not enter, and its numbers say why. The known limit of the
criterion is stated in ``METHOD``; it is no gate. A researcher's word still decides (S4): an order
or a role of theirs is read first, and nothing here confirms an order."""

from __future__ import annotations

from typing import Any

from logos_contract.handoff_decisions import COLUMN_TIME, COVARIATE_ROLE, in_force, role_subject
from logos_engine import StepError, refute
from logos_engine.context import RunContext
from logos_engine.harness import Actor, Workspace

from logos_experiment_design import adjustment, ledger, releases
from logos_experiment_design.workspace import (
    hypothesis_of,
    limits_of,
    mapping,
    put,
    split_of,
    variables_of,
)

OBJECT = "pre_exposure_premises"
#: The roles that rule a column out as a cause of both ends of the pair, or leave it disputed.
RULED_OUT = ("not_a_cause", "mediator", "collider", "contested")
#: The fewest complete rows a read uses.
MIN_ROWS = 30
METHOD = (
    "A column an agent placed before the exposure on a checked ground, and that no judgment makes "
    "no cause, a mediator, a collider or a disputed column of the pair, is adjusted for in the "
    "main design when the exploration rows relate it to the exposure and to the outcome given the "
    "exposure: the classical criterion of a common cause, since a column fixed before the "
    "exposure can be neither a mediator nor a collider of the pair. A column whose relation to an "
    "end could not be read is adjusted for too. The design without each such column is a locked "
    "comparison. Known limit: a column fixed before the exposure that is tied to the exposure "
    "and to the outcome only through two different unmeasured causes meets the criterion, and "
    "adjusting for it can open a path between those causes; the comparison without it shows "
    "whether the claim turns on it."
)


def _pair(ws: Workspace, hid: str) -> tuple[str, str] | None:
    hypothesis = hypothesis_of(ws, hid) or {}
    exposure, outcome = hypothesis.get("exposure") or [], hypothesis.get("outcome") or []
    if len(exposure) != 1 or len(outcome) != 1:
        return None
    return exposure[0], outcome[0]


def candidates(ws: Workspace, hid: str) -> list[str]:
    """The columns of the table whose order in force is an agent's ``before`` that stands on a
    checked ground, that may adjust (no key, date, near copy of the outcome or copy of the
    exposure) and whose role in force for the pair is none of ``RULED_OUT``."""
    pair = _pair(ws, hid)
    if pair is None:
        return []
    exposure, outcome = pair
    held = ledger.records(ws)
    known = variables_of(ws)
    barred = adjustment.near_copies_of(ws, {outcome}) | adjustment.exposure_copies_of(
        ws, [exposure]
    )
    found = []
    for column in dict.fromkeys(r.subject for r in held if r.kind == COLUMN_TIME):
        row = known.get(column)
        if column in pair or column in barred or row is None:
            continue
        if row.get("role") == "key" or row.get("type") == "date":
            continue
        tier = in_force(held, COLUMN_TIME, column)
        if tier is None or (tier.by, tier.status, tier.value) != ("agent", "standing", "before"):
            continue
        role = in_force(held, COVARIATE_ROLE, role_subject(exposure, outcome, column))
        if role is not None and role.value in RULED_OUT:
            continue
        found.append(column)
    return found


def _rows(ws: Workspace) -> dict[str, Any] | None:
    """The rows of every read, the exploration part alone; None when the run has none."""
    rows = releases.rows_arg(ws)
    if rows is None or not (split_of(ws).get("fractions") or {}).get("exploration"):
        return None
    return {"rows": {**rows, "parts": ["exploration"]}, "min_rows": MIN_ROWS}


def _tests(answer: dict[str, Any], columns: list[str]) -> dict[str, dict[str, Any]]:
    """What one ``partial_association`` answer says of each of ``columns``: its test (the p value,
    the partial R² and the rows), or why it was not read."""
    found = answer.get(refute.OP) or {}
    reason = answer.get("error") or found.get("reason")
    if reason:
        return {c: {"not_read": str(reason)} for c in columns}
    tests = {
        t["anchor"]: {"p_value": t["p_value"], "partial_r2": t["partial_r2"], "rows": t["n"]}
        for t in found.get("tests") or []
    }
    skipped = {s["anchor"]: s["reason"] for s in found.get("skipped") or []}
    return {c: tests.get(c) or {"not_read": str(skipped.get(c) or "not read")} for c in columns}


def read(ctx: RunContext, ws: Workspace, hid: str) -> None:
    """Read on the exploration rows how each candidate of ``hid`` relates to the exposure, and to
    the outcome given the exposure, and keep it; nothing is read again for the same candidates."""
    pair = _pair(ws, hid)
    columns = candidates(ws, hid)
    held = mapping(ws, OBJECT)
    if pair is None or (hid in held and held[hid].get("asked") == columns):
        return
    exposure, outcome = pair
    entry: dict[str, Any] = {"asked": columns, "columns": {}}
    if columns:
        base = _rows(ws)
        try:
            if base is None:
                raise StepError("NO_EXPLORATION_ROWS", "the run has no exploration rows")
            _, answers = releases.ask(
                ctx,
                ws,
                [
                    {"column": exposure, "anchors": columns, "given": [], **base},
                    {"column": outcome, "anchors": columns, "given": [exposure], **base},
                ],
                op=refute.OP,
            )
        except StepError as exc:
            reason = {"not_read": str(exc)}
            entry["columns"] = {c: {"exposure": reason, "outcome": reason} for c in columns}
        else:
            with_exposure = _tests(answers[0], columns)
            with_outcome = _tests(answers[1], columns)
            entry["columns"] = {
                c: {"exposure": with_exposure[c], "outcome": with_outcome[c]} for c in columns
            }
    put(ws, OBJECT, {**held, hid: entry}, Actor.code)


def _related(test: dict[str, Any], level: float) -> bool | None:
    return None if "p_value" not in test else test["p_value"] < level


def _end_words(test: dict[str, Any], related: bool | None, end: str) -> str:
    if related is None:
        return f"its relation to {end} was not read ({test.get('not_read')})"
    numbers = f"partial R² {test['partial_r2']:.3g}, p = {test['p_value']:.3g}"
    numbers += f", {test['rows']} rows"
    return f"{'related' if related else 'not related'} to {end} ({numbers})"


def grounds(ws: Workspace, hid: str) -> dict[str, dict[str, Any]]:
    """Each candidate of ``hid`` that was read, with its two reads, whether it enters the main
    design and the sentence of its ground. It enters unless the rows show it unrelated to an
    end."""
    pair = _pair(ws, hid)
    entry = mapping(ws, OBJECT).get(hid) or {}
    if pair is None:
        return {}
    exposure, outcome = pair
    level = float(limits_of(ws).implication_level)
    found: dict[str, dict[str, Any]] = {}
    for column in candidates(ws, hid):
        if column not in (entry.get("asked") or []):
            continue
        reads = (entry.get("columns") or {}).get(column) or {}
        with_exposure = reads.get("exposure") or {"not_read": "not read"}
        with_outcome = reads.get("outcome") or {"not_read": "not read"}
        related = (_related(with_exposure, level), _related(with_outcome, level))
        enters = False not in related
        words = (
            "on the exploration rows it is "
            + _end_words(with_exposure, related[0], exposure)
            + " and "
            + _end_words(with_outcome, related[1], f"{outcome} given {exposure}")
            + (
                ", so the main design adjusts for it as a common cause fixed before the exposure"
                if enters
                else ", so it does not meet the criterion of a common cause and the main design "
                "does not adjust for it"
            )
        )
        found[column] = {
            "enters": enters,
            "exposure": with_exposure,
            "outcome": with_outcome,
            "level": level,
            "words": words,
        }
    return found


def entering(ws: Workspace, hid: str) -> dict[str, str]:
    """The columns that enter the main design of ``hid`` as stated premises, each with the
    sentence of its ground."""
    return {c: g["words"] for c, g in grounds(ws, hid).items() if g["enters"]}


def plan_entry(ws: Workspace, hid: str) -> dict[str, Any]:
    """What the plan keeps of these premises for ``hid``: the method with its limit and each
    column's reads; empty when no column was read, so such a plan keeps its hash."""
    found = grounds(ws, hid)
    if not found:
        return {}
    return {"method": METHOD, "columns": found}
