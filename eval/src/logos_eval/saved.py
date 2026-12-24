"""Bring the runs kept before this bench (``.cache/chain/runs``) into the folder of a run, so the
same scorer reads them. No model and no platform is called, and the old folders are not changed.

One old run is a chain: in each Workspace a ``baton`` names the repeat that went on. That path is
one run from end to end. Every other attempt that holds anything is a run of its one Workspace, so
a crash or a repeat nobody took forward stays in the count. Several old chains started from the
same Data and Question Workspaces: the identity of a Workspace goes with it, and the report counts
it once."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from logos_eval import drive, trace
from logos_eval.drive import WORKSPACES

Json = dict[str, Any]
#: the file an old attempt kept -> its name among the products of a Workspace
KEPT = {
    "data": {"intake": "intake", "handoff": "handoff", "steps": "steps", "findings": "findings",
             "phases": "phases"},
    "question": {"handoff": "handoff", "phases": "phases"},
    "design": {"handed": "handed", "phases": "phases"},
    "execution": {"state": "state", "contents": "contents", "phases": "phases"},
}  # fmt: skip
#: every old run studied this public table, and its result names the column known too late
BANK = {"table": "uci_bank", "outcome": "y", "known_after": ["duration"]}


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _rows(folder: Path) -> list[Json]:
    return _read(folder / "records.json") or []


def _workspace(folder: Path) -> str | None:
    rows = _rows(folder)
    return rows[0]["workspace_id"] if rows else None


def _attempts(old: Path) -> Iterator[tuple[str, Path]]:
    for folder in sorted(p for p in old.glob("*/*") if p.is_dir()):
        kind = folder.parent.name.split("-", 1)[0]
        if kind in WORKSPACES:
            yield kind, folder


def _why(folder: Path) -> str:
    """What an attempt says of its end."""
    run, result = _read(folder / "run.json") or {}, _read(folder / "result.json") or {}
    stopped = result.get("stopped") or {}
    said = stopped.get("why") if isinstance(stopped, dict) else str(stopped)
    said = said or "; ".join(str(r) for r in result.get("refusals") or [])
    return f"{run.get('outcome') or 'it left no outcome'}{': ' + said if said else ''}"[:400]


def _products(kind: str, folder: Path) -> Json:
    held = {name: _read(folder / f"{file}.json") for file, name in KEPT[kind].items()}
    if kind == "data":
        published = _read(folder / "published.json")
        held["published"] = [published] if published else []
    if kind == "design":
        design = _read(folder / "design.json")
        held["designs"] = [design] if design else []
    return held


def _cost(folder: Path) -> Json:
    return _read(folder / "cost.json") or {}


def _write(id_: str, old: Path, path: dict[str, list[Path]], ended: str, why: str | None,
           to: Path) -> Json:  # fmt: skip
    """One run from the folders of each Workspace it went through, the last holding the most."""
    about = _read(old / "run.json") or {}
    spaces, products, spent, times, models = [], {}, {"input": 0, "output": 0}, [], set()
    for kind, folders in path.items():
        rows = {r["id"]: r for f in folders for r in _rows(f)}
        ordered = sorted(rows.values(), key=lambda r: r["seq"])
        products[kind] = _products(kind, folders[-1])
        if ordered:
            current = (products[kind].get("phases") or {}).get("current")
            spaces.append({"id": ordered[0]["workspace_id"], "kind": kind, "records": ordered,
                           "last_seq": ordered[-1]["seq"], "phase": current})  # fmt: skip
        for f in folders:
            run, cost = _read(f / "run.json") or {}, _cost(f)
            times += [t for t in (run.get("started"), run.get("finished")) if t]
            models |= {str((_read(f / "meta.json") or {}).get("model"))} - {"None"}
            for k in spent:
                spent[k] += cost.get(k) or 0
    products["usage"] = {f"{k}_tokens": v for k, v in spent.items()}
    package = next((p for f in path.get("execution", []) for p in f.glob("*.zip")), None)
    kinds = list(path)
    meta = {
        "id": id_, "case": "bank_real", **BANK, "from": kinds[0], "until": kinds[-1],
        "ended": ended, "why": why, "started": min(times, default=about.get("started")),
        "finished": max(times, default=about.get("ended")), "commit": about.get("commit"),
        "imported": True, "scripted": bool(about.get("fake")), "model": sorted(models),
        "folders": [f.relative_to(old.parent).as_posix() for fs in path.values() for f in fs],
        "person_tokens": "not kept",
    }  # fmt: skip
    data = package.read_bytes() if package else None
    return drive.save(to / id_, meta, spaces, [], products, [], data)


def bring(runs: Path, to: Path) -> list[Json]:
    """Every old run under ``runs``, written under ``to``; what each ``run.json`` holds."""
    out = []
    for old in sorted(p for p in runs.iterdir() if (p / "run.json").is_file()):
        attempts = list(_attempts(old))
        path: dict[str, list[Path]] = {}
        ended, why = "finished", None
        for kind in WORKSPACES:
            mine = [f for k, f in attempts if k == kind]
            baton = _read(old / kind / "baton.json")
            if baton:
                went = [f for f in mine if _workspace(f) == baton["workspace_id"]]
                path[kind] = sorted(went, key=lambda f: len(_rows(f)))
                continue
            # the chain stopped here: its last attempt belongs to it
            ended, why = "stopped", f"{kind}: nothing was started"
            held = [f for f in mine if _rows(f)] or mine
            if held:
                path[kind], why = [held[-1]], f"{kind}: {_why(held[-1])}"
            break
        used = {f for folders in path.values() for f in folders}
        out.append(_write(old.name, old, path, ended, why, to))
        for kind, folder in attempts:
            if folder in used:
                continue
            outcome = (_read(folder / "run.json") or {}).get("outcome")
            id_ = f"{old.name}_{folder.parent.name}_{folder.name}"
            ended = "finished" if outcome == "package" else "stopped" if outcome else "crashed"
            why = None if ended == "finished" else f"{kind}: {_why(folder)}"
            out.append(_write(id_, old, {kind: [folder]}, ended, why, to))
    return out


def recheck(folder: Path) -> Json:
    """The check of a kept run made again from its own files: the tree against its records."""
    run = _read(folder / "run.json")
    rows = [
        json.loads(line)
        for line in (folder / "records.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    spaces = [{**w, "records": [r for r in rows if r["workspace_id"] == w["id"]]}
              for w in run["workspaces"]]  # fmt: skip
    return trace.check(trace.load(folder), spaces, _read(folder / "products.json").get("usage"))
