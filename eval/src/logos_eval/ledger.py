"""The money a batch spent, run by run, at list price (every input token at the input price, as
``trace.usd`` without the cache): ``.cache/bench/ledgers/<batch>.json``.

The batch has a target (``--batch-usd``) and a hard cap (``--batch-hard-usd``). A run is opened
before it starts and closed with its cost when it ends; an open run counts at its own cap until it
closes, so runs side by side cannot pass a cap together. A run that takes the batch past its
target still opens, the bench says so loudly, and the ledger records ``target_reached`` once; only
a run that would pass the hard cap is refused. Every write holds a lock file, so two processes
never lose each other's runs. A run checks its own cap only when a turn ends, so the batch can
pass a cap by the cost of one turn: each LOGOS ``run.json`` says so in ``limitations``."""

from __future__ import annotations

import json
import os
import re
import secrets
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from logos_eval import plant, tables

Json = dict[str, Any]
LEDGERS = tables.CACHE / "ledgers"
NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")
#: seconds to wait for another run that is writing the same ledger
WAIT_S = 30.0


def path(batch: str) -> Path:
    if not NAME.fullmatch(batch):
        raise plant.CaseError(f"name the batch with letters, digits, - and _ only, not {batch!r}")
    return LEDGERS / f"{batch}.json"


def read(batch: str) -> Json:
    held = path(batch)
    if not held.is_file():
        return {"batch": batch, "price": "trace.usd without the cache", "runs": []}
    return json.loads(held.read_text(encoding="utf-8"))


def spent(held: Json) -> float:
    """What the batch spent, an open run counted at its cap."""
    return round(sum(r["cap_usd"] if r["usd"] is None else r["usd"] for r in held["runs"]), 4)


def _summary(held: Json) -> None:
    """The totals the ledger keeps beside its runs: what closed runs spent, what open runs hold at
    their caps, how many run side by side, and how far the batch is past its target."""
    closed = sum(r["usd"] for r in held["runs"] if r["usd"] is not None)
    open_ = [r for r in held["runs"] if r["usd"] is None]
    held["spent_usd"] = round(closed, 4)
    held["held_by_open_runs_usd"] = round(sum(r["cap_usd"] for r in open_), 4)
    held["open_runs"] = len(open_)
    held["over_target_usd"] = round(max(0.0, spent(held) - (held.get("target_usd") or 0.0)), 4)


@contextmanager
def _locked(batch: str) -> Iterator[Path]:
    file = path(batch)
    file.parent.mkdir(parents=True, exist_ok=True)
    lock, began = file.with_suffix(".lock"), time.monotonic()
    while True:
        try:
            os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            break
        except FileExistsError:
            if time.monotonic() - began > WAIT_S:
                raise plant.CaseError(
                    f"the ledger of {batch} stays locked: delete {lock} if no run is writing it"
                ) from None
            time.sleep(0.1)
    try:
        yield file
    finally:
        lock.unlink(missing_ok=True)


def _write(file: Path, held: Json) -> None:
    part = file.with_suffix(".part")
    part.write_text(json.dumps(held, ensure_ascii=False, indent=1), encoding="utf-8")
    part.replace(file)


def open_run(
    batch: str, target_usd: float, hard_usd: float, cap_usd: float, arm: str, desk: str,
    cell: str | None = None,
) -> Json:  # fmt: skip
    """Hold this run's cap in the batch. Past the target the run still opens, and the first time
    the ledger records ``target_reached``; past the hard cap it is refused. What ``run.json``
    keeps of the batch, with the ticket that closes the run and whether it passes the target."""
    with _locked(batch) as file:
        held = read(batch)
        before = spent(held)
        if before + cap_usd > hard_usd:
            raise plant.CaseError(
                f"The batch {batch} has {before:.2f} USD spent or held by open runs, and this "
                f"run's cap of {cap_usd:.2f} USD would pass its hard cap of {hard_usd:.2f}: lower "
                f"--max-usd, raise --batch-hard-usd, or close a run that died in {file}."
            )
        now = datetime.now(UTC).isoformat()
        over = before + cap_usd > target_usd
        held |= {"target_usd": target_usd, "hard_usd": hard_usd}
        events = held.setdefault("events", [])
        if over and not any(e["event"] == "target_reached" for e in events):
            events.append({"event": "target_reached", "at": now, "spent_or_held_usd": before,
                           "next_cap_usd": cap_usd, "target_usd": target_usd})  # fmt: skip
        ticket = secrets.token_hex(4)
        held["runs"].append({
            "ticket": ticket, "arm": arm, "desk": desk, "run": None, "cap_usd": cap_usd,
            "usd": None, "opened": now, "closed": None, **({"cell": cell} if cell else {}),
        })  # fmt: skip
        _summary(held)
        _write(file, held)
    return {"name": batch, "target_usd": target_usd, "hard_usd": hard_usd,
            "spent_or_held_before_usd": before, "past_target": over,
            "open_runs": held["open_runs"], "ticket": ticket, "ledger": str(file)}  # fmt: skip


def close_run(
    batch: str, ticket: str, run: str | None, usd: float, note: str | None = None
) -> Json:
    """The run's cost at list price in place of its cap; the ledger after it."""
    with _locked(batch) as file:
        held = read(batch)
        (entry,) = [r for r in held["runs"] if r["ticket"] == ticket]
        entry |= {"run": run, "usd": round(usd, 4), "closed": datetime.now(UTC).isoformat(),
                  **({"note": note} if note else {})}  # fmt: skip
        _summary(held)
        _write(file, held)
    return held
