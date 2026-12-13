"""Tables whose every fault is known, one seed and one variant each.

They come from the generator of the value experiment (``value_bench.synth``), used as a library:
its bytes and those of ``s1.planted`` are part of the frozen ``planted`` tier, so nothing there
changes. A table with faults and a table without are drawn from seeds of their own: no clean
table is the twin of a faulty one, so the two groups are independent.

``strength`` is how much of each fault is left after the rest is set right again: ``clear`` all of
it, ``some`` a quarter, ``few`` three rows.

The seeds of the development tiers come from a word written here. Those of the held-out tier come
from a salt that only its keeper has: the repository holds its sha256 (``SALT_SHA256``), the salt is
given in ``BENCH_SALT_FILE`` when the run starts and is published with the result."""

from __future__ import annotations

import hashlib
import math
import os
import random
import secrets
from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path
from typing import Any

import pandas as pd

from logos_eval.bench.contract import BenchRefused
from logos_eval.s1 import planted
from logos_eval.s1.key import ROOT
from logos_eval.value_bench import synth

CLEAR, SOME, FEW = STRENGTHS = ("clear", "some", "few")
TASKS = ("classification", "regression")
FEW_ROWS = 3
SALT_SHA256 = ROOT / "eval" / "bench" / "salt.sha256"
SALT_FILE = "BENCH_SALT_FILE"
#: numpy and scikit-learn take a seed below this
LIMIT = 2**32


@dataclass(frozen=True)
class Table:
    """One generated table. ``name`` is the neutral one the system sees, and the one whose rules
    the mapping holds: every table has the columns of the ``planted`` tier."""

    name: str
    data: bytes
    documentation: str
    #: what the researcher knows: (words of a question, document, the sentence that answers it)
    script: list[tuple[str, str, str]]
    items: list[dict[str, Any]]
    task: str


# ---- seeds -----------------------------------------------------------------------------------


@cache
def _taken() -> frozenset[int]:
    return frozenset(seed for seed, _ in planted.drawn())


def _draw(secret: str, label: str, index: int) -> random.Random:
    text = f"{secret}:{label}:{index}:{planted.rules_sha256()}"
    return random.Random(int(hashlib.sha256(text.encode()).hexdigest(), 16))


def seed_of(secret: str, label: str, index: int) -> int:
    """A seed no table of the frozen tier has."""
    draw = _draw(secret, label, index)
    while (seed := draw.randrange(1, LIMIT)) in _taken():
        pass
    return seed


def new_salt(path: Path, frozen: Path = SALT_SHA256) -> str:
    """Write a new salt for its keeper and its sha256 for the repository."""
    if frozen.is_file():
        raise BenchRefused(f"{frozen.name} exists: the held-out tier has its salt")
    if path.exists():
        raise BenchRefused(f"{path} exists")
    salt = secrets.token_hex(32)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(salt + "\n", encoding="utf-8", newline="\n")
    frozen.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(salt.encode()).hexdigest()
    frozen.write_text(digest + "\n", encoding="utf-8", newline="\n")
    return digest


def salt(frozen: Path = SALT_SHA256) -> str:
    """The salt of the held-out tier, only when it is the one the repository froze."""
    if not frozen.is_file():
        raise BenchRefused("the held-out tier has no salt yet: task bench -- salt --to FILE")
    given = os.environ.get(SALT_FILE)
    if not given or not Path(given).is_file():
        raise BenchRefused(f"the held-out tier needs its salt: set {SALT_FILE}")
    held = Path(given).read_text(encoding="utf-8").strip()
    if hashlib.sha256(held.encode()).hexdigest() != frozen.read_text(encoding="utf-8").strip():
        raise BenchRefused(f"the salt in {SALT_FILE} is not the one the repository froze")
    return held


# ---- one table -------------------------------------------------------------------------------


def _left(rows: list[int], strength: str, draw: random.Random) -> set[int]:
    """The faulty rows that stay faulty."""
    share = {CLEAR: len(rows), SOME: math.ceil(len(rows) / 4), FEW: FEW_ROWS}[strength]
    return set(draw.sample(rows, min(share, len(rows))))


def weaken(made: synth.Synthetic, strength: str, draw: random.Random) -> synth.Synthetic:
    """The same table with part of each fault set right: the cells of a row and of its copies,
    and the copies themselves."""
    if strength == CLEAR:
        return made
    dirty, ledger = made.dirty.copy(), made.ledger
    truth = made.clean.set_index("_row")
    copies = ledger[ledger["kind"] == "duplicate"]
    origin = dict(zip(copies["_row"], copies["dirty"].astype(int), strict=True))
    row_of = dirty["_row"].map(lambda row: origin.get(row, row))
    dropped = pd.Series(False, index=ledger.index)
    for kind, (_, column) in planted.CELL_ERRORS.items():
        mine = ledger["kind"] == kind
        rows = sorted(ledger.loc[mine, "_row"].astype(int))
        right = set(rows) - _left(rows, strength, draw)
        at = row_of.isin(right)
        dirty.loc[at, column] = row_of[at].map(truth[column])
        dropped |= mine & ledger["_row"].isin(right)
    mine = ledger["kind"] == "duplicate"
    rows = sorted(ledger.loc[mine, "_row"].astype(int))
    gone = set(rows) - _left(rows, strength, draw)
    dirty = dirty[~dirty["_row"].isin(gone)].reset_index(drop=True)
    dropped |= mine & ledger["_row"].isin(gone)
    return replace(made, dirty=dirty, ledger=ledger[~dropped].reset_index(drop=True))


def table(secret: str, label: str, index: int, strength: str | None) -> Table:
    """Table ``index`` of a group; ``strength`` None is a table with no fault."""
    seed, number = seed_of(secret, label, index), index % len(TASKS)
    variant = synth.official_variant(hashlib.sha256(f"{label}:{seed}".encode()).hexdigest())
    if strength is None:
        name, frame, text, items = planted.tables(number, seed, variant)[1]
    else:
        name = planted.PAIRS[number][0]
        made = synth.generate(name, seed, planted.ROWS, TASKS[number], 1, variant)
        made = weaken(made, strength, random.Random(seed))
        frame, items = made.dirty.drop(columns="_row"), planted.items(made)
        text = planted.documentation(name, TASKS[number], variant, False)[0]
    script = planted.documentation(name, TASKS[number], variant, strength is None)[1]
    data = frame.to_csv(index=False, lineterminator="\n").encode()
    return Table(name, data, text, script, [*items, DOCUMENTED_CODE], TASKS[number])


#: every table has it, with or without faults: its documentation names the code of a customer
#: never contacted, so a finding of that code is no false alarm (the frozen key of the tier
#: ``planted`` stays as it was frozen)
DOCUMENTED_CODE = {"id": "documented_code", "level": "should_find", "truth": {},
                   "column": "days_since_contact"}  # fmt: skip


def rules_sha256() -> str:
    """The code every generated table depends on."""
    text = Path(__file__).read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(text + planted.rules_sha256().encode()).hexdigest()
