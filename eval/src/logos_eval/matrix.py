"""The planned matrix of a batch: case x arm x repetition, the one source of
the runs a batch plans and of its estimate. It lives in the batch file (``matrix``); the runs come
from the batch's ledger, so a closed run is never left out of the report.

A cell is ``planned`` or ``dropped`` (with the deviation that dropped it). A run is matched to the
cell of its case and kind; the first run of a cell is its primary run, a later one is an extra
run (a replacement after a fault, kept with its cost). A run on a dropped cell, or on no cell, is
an extra run too. Planned cells with no run are reported as not run."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

Json = dict[str, Any]
PLANNED, DROPPED = "planned", "dropped"


def cells(batch: Json) -> list[Json]:
    """The cells of the batch's matrix; [] when the batch has none."""
    return list((batch.get("matrix") or {}).get("cells") or [])


def cell_id(cell: Json) -> str:
    return f"{cell['case']} / {cell['kind']} / {cell.get('repetition', 1)}"


def runs_of(batch: Json, ledger: Json | None, plain: str) -> tuple[list[str], list[Json]]:
    """The runs of a batch, from its ledger: every closed run with an id, a plain agent's as
    ``<plain>/<id>``; then any run the batch file names that the ledger does not (a batch with no
    ledger). Also the ledger's open runs, reported apart: they have no product yet."""
    named: list[str] = []
    open_: list[Json] = []
    for entry in (ledger or {}).get("runs") or []:
        if not entry.get("closed"):
            open_.append({"ticket": entry.get("ticket"), "arm": entry.get("arm"),
                          "desk": entry.get("desk"), "opened": entry.get("opened"),
                          "cap_usd": entry.get("cap_usd")})  # fmt: skip
            continue
        if not entry.get("run"):
            continue  # refused before it started: it spent nothing and made no run
        named.append(f"{plain}/{entry['run']}" if entry.get("arm") == plain else entry["run"])
    for run in batch.get("runs") or []:
        if run not in named:
            named.append(run)
    return named, open_


def match(planned: list[Json], runs: list[Json]) -> dict[str, Json]:
    """For each run (``{"run", "case", "kind", "started"}``, and ``cell`` when the run names its
    registered cell) its cell and role: ``primary`` (the first run of a planned cell), or
    ``extra`` with why."""
    by_key: dict[tuple[str, str], list[Json]] = defaultdict(list)
    for c in planned:
        by_key[(c["case"], c["kind"])].append(c)
    for held in by_key.values():
        held.sort(key=lambda c: c.get("repetition", 1))
    taken: dict[str, int] = defaultdict(int)
    out: dict[str, Json] = {}
    registered = {cell_id(c): c for c in planned}
    for r in sorted(runs, key=lambda r: (r.get("started") or "", r["run"])):
        # a run that names its registered cell is matched to it: a make-up run is never read
        # as the next repetition; a run that names none is matched by case and kind
        named = registered.get(r.get("cell") or "")
        if r.get("cell") and named is None:
            why = f"names a cell the matrix does not hold: {r['cell']}"
            out[r["run"]] = {"cell": None, "role": "extra", "why": why}
            continue
        mine = [named] if named else by_key.get((r.get("case"), r.get("kind"))) or []
        if not mine:
            out[r["run"]] = {"cell": None, "role": "extra", "why": "no cell of the matrix"}
            continue
        free = [c for c in mine if taken[cell_id(c)] == 0]
        cell = free[0] if free else mine[-1]
        taken[cell_id(cell)] += 1
        if cell.get("state", PLANNED) == DROPPED:
            out[r["run"]] = {"cell": cell_id(cell), "role": "extra",
                             "why": f"on a dropped cell: {cell.get('deviation')}"}  # fmt: skip
        elif taken[cell_id(cell)] > 1:
            out[r["run"]] = {"cell": cell_id(cell), "role": "extra",
                             "why": "a later run of a cell already run"}  # fmt: skip
        else:
            out[r["run"]] = {"cell": cell_id(cell), "role": "primary", "why": ""}
    return out


def logos_cell_of(plain: Json, planned: list[Json]) -> str | None:
    """The LOGOS cell a plain agent's cell is registered against: the one with its ``pair``
    number, else the one of its case, repetition and ``pair_of`` kind."""
    for c in planned:
        if c.get("pair_of"):
            continue
        same = (c.get("pair") == plain["pair"] if plain.get("pair") is not None else
                (c["case"], c["kind"], c.get("repetition", 1))
                == (plain["case"], plain.get("pair_of"), plain.get("repetition", 1)))  # fmt: skip
        if same:
            return cell_id(c)
    return None


def partners(planned: list[Json], matched: dict[str, Json]) -> dict[str, Json]:
    """For each plain agent's run on a registered pair, the LOGOS run it is read beside: the
    primary run of the pair's LOGOS cell, whichever arm ran first and whichever run it named. An
    extra run of either arm is no side of the pair: ``why`` says so."""
    primary = {m["cell"]: run for run, m in matched.items() if m["role"] == "primary"}
    cell_of = {cell_id(c): c for c in planned if c.get("pair_of")}
    out: dict[str, Json] = {}
    for run, m in matched.items():
        cell = cell_of.get(m["cell"] or "")
        if cell is None:
            continue
        logos = primary.get(logos_cell_of(cell, planned) or "")
        why = "" if m["role"] == "primary" else f"an extra run, no side of its pair: {m['why']}"
        out[run] = {"run": None if why else logos, "pair": cell.get("pair"), "why": why}
        if not why and logos is None:
            out[run]["why"] = "no LOGOS run of the registered pair yet"
    return out


def plan_table(planned: list[Json], matched: dict[str, Json]) -> list[Json]:
    """Each cell, planned against actual: the runs started on it, primary and extra."""
    on: dict[str, list[str]] = defaultdict(list)
    for run, m in matched.items():
        if m["cell"]:
            on[m["cell"]].append(run)
    rows = []
    for c in planned:
        name, runs = cell_id(c), sorted(on.get(cell_id(c)) or [])
        state = c.get("state", PLANNED)
        rows.append({
            "cell": name, "case": c["case"], "table": c.get("table"), "kind": c["kind"],
            "repetition": c.get("repetition", 1), "seed": c.get("seed"),
            "pair_of": c.get("pair_of"), "state": state, "planned": int(state == PLANNED),
            "runs_started": len(runs), "runs": ", ".join(runs),
            "actual": ("not run" if not runs else "run") if state == PLANNED
            else ("dropped, not run" if not runs else "dropped, run before the deviation"),
            "estimate_usd": c.get("estimate_usd"), "cap_usd": c.get("cap_usd"),
            "deviation": c.get("deviation"), "not_run_reason": c.get("not_run_reason"),
        })  # fmt: skip
    return rows


def totals(planned: list[Json], matched: dict[str, Json], kind: str | None = None) -> Json:
    """What is printed beside N for a kind (or every kind): registered cells, cells not run, extra
    runs, cases and clusters (a cluster is the source table)."""
    mine = [c for c in planned if kind is None or c["kind"] == kind]
    live = [c for c in mine if c.get("state", PLANNED) == PLANNED]
    run_on = {m["cell"] for m in matched.values() if m["role"] == "primary"}
    return {
        "planned_cells": len(live),
        "dropped_cells": len(mine) - len(live),
        "not_run": sum(cell_id(c) not in run_on for c in live),
        "estimate_usd": round(sum(float(c.get("estimate_usd") or 0) for c in live), 2),
    }


def cell_for(batch_file: Path, case: str, kind: str, repetition: int | None) -> str | None:
    """The registered cell a run about to start is for: the planned cell of its case, kind and
    ``repetition``. With no repetition given, the only planned one, or None when the matrix plans
    none (an extra run); where it plans more, the caller must say which, so that a run done again
    never stands for the next repetition."""
    try:
        held = json.loads(batch_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"no batch file {batch_file} to read the cell from") from error
    mine = [c for c in cells(held) if c["case"] == case and c["kind"] == kind
            and c.get("state", PLANNED) == PLANNED
            and repetition in (None, c.get("repetition", 1))]  # fmt: skip
    if len(mine) == 1:
        return cell_id(mine[0])
    if mine:
        raise ValueError(
            f"{batch_file.name} plans {len(mine)} repetitions of {kind} on {case}: give "
            "--repetition, the same one when a run is done again"
        )
    if repetition is None:
        return None
    raise ValueError(f"{batch_file.name} plans no repetition {repetition} of {kind} on {case}")


def cap_for(batch_file: Path, case: str, kind: str) -> Json:
    """The cap in USD the matrix fixed before the run for a cell of ``case`` and ``kind``
    (``cap_usd``; its estimate where it gives no cap): from development data and not from its
    pair's cost."""
    try:
        held = json.loads(batch_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"usd": None, "why": f"no batch file {batch_file}"}
    found = [c for c in cells(held) if c["case"] == case and c["kind"] == kind]
    fixed = next(((k, c[k]) for k in ("cap_usd", "estimate_usd") for c in found
                  if c.get(k) is not None), None)  # fmt: skip
    if fixed is None:
        return {"usd": None, "why": f"the matrix of {batch_file.name} has no cap or estimate for "
                f"{kind} on {case}"}  # fmt: skip
    return {"usd": float(fixed[1]), "from": f"{batch_file.name} matrix: {fixed[0]} of {kind} on "
            f"{case}",
            "matrix_version": (held.get("matrix") or {}).get("version")}  # fmt: skip
