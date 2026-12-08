"""Tier ``planted`` of S1: 20 tables with planted errors and a clean companion of each.

The generator is ``value_bench.synth``. The seeds and the ``Variant`` of each table are drawn from
the sha256 of this file and of ``synth.py``, so any change of the rules makes new data; anyone who
reads the code can compute them. A planted table takes one item from each kind of row of the
ledger that the table has, with the rows of the file that hold it, and one for the post-event
column. The companion is the same table without the errors, without the post-event column and
with no value missing: it has no item, so every finding on it is a false alarm.

The files are not committed. ``eval/s1/planted/FROZEN.md`` holds the key and its sha256;
``write`` generates the files again and refuses them when they are not the frozen ones."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any

import pandas as pd

from logos_eval.s1.key import KEY_DIR, BenchError, frozen_sha256
from logos_eval.s1.mapping import PLANTED_TABLES, digest
from logos_eval.value_bench import synth

ROWS = 1500
FROZEN_DIR = KEY_DIR / "planted"
#: (table with errors, its clean companion): neutral names, the system sees them
PAIRS = tuple(zip(PLANTED_TABLES[::2], PLANTED_TABLES[1::2], strict=True))
#: kind of the ledger -> (item of the key, column)
CELL_ERRORS = {
    "disguised_missing": ("coded_missing", "f2"),
    "unit": ("unit_mix", "weight_kg"),
    "decimal_comma": ("broken_number", "f4"),
    "label_variant": ("label_spelling", "seg_b"),
}


def rules_sha256() -> str:
    found = hashlib.sha256()
    for path in (Path(__file__), Path(synth.__file__)):
        found.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return found.hexdigest()


def drawn() -> list[tuple[int, synth.Variant]]:
    """(seed, variant) of each pair."""
    rules = rules_sha256()
    seeds = random.Random(int(rules, 16)).sample(range(1, 2**31), len(PAIRS))
    return [
        (seed, synth.official_variant(hashlib.sha256(f"{rules}:{seed}".encode()).hexdigest()))
        for seed in seeds
    ]


def documentation(
    name: str, task: str, variant: synth.Variant, clean: bool
) -> tuple[str, list[tuple[str, str, str]]]:
    """The generator's documentation and script, under the neutral name of the table, without the
    line that says the table is made for a benchmark; a clean table also has no sentence about
    what it does not hold."""
    text, script = synth._documentation(name, task, variant)
    left_out = ["A synthetic table made for"]
    if clean:
        left_out += [f"In f2, the value {variant.missing_code} ", f"{synth.POST_EVENT} is "]
    text = "".join(
        line for line in text.splitlines(keepends=True) if not line.startswith(tuple(left_out))
    )
    return text, [(words, f"{name}.names", said) for words, _, said in script if said in text]


def scripts() -> dict[str, tuple[tuple[str, str, str], ...]]:
    """What the simulated researcher knows of each table."""
    return {
        name: tuple(documentation(name, "classification", variant, clean)[1])
        for (_, variant), pair in zip(drawn(), PAIRS, strict=True)
        for name, clean in zip(pair, (False, True), strict=True)
    }


def items(made: synth.Synthetic) -> list[dict[str, Any]]:
    """The ledger as items of the key, counted on the file: a copied row holds its errors too."""
    ledger = made.ledger
    copies = ledger[ledger["kind"] == "duplicate"]
    origin = dict(zip(copies["_row"], copies["dirty"].astype(int), strict=True))
    rows = made.dirty["_row"].map(lambda row: origin.get(row, row))
    out = []
    for kind, (item, column) in CELL_ERRORS.items():
        held = int(rows.isin(ledger.loc[ledger["kind"] == kind, "_row"]).sum())
        if held:
            out.append(_item(item, "must_find", {"n_rows": held}, column))
    repeated = int(made.dirty.drop(columns="_row").duplicated().sum())
    out.append(_item("repeated_rows", "must_find", {"n_duplicates": repeated}, "*"))
    out.append(_item("post_event_column", "must_find", {}, synth.POST_EVENT))
    out.append(_item("keep_code_as_missing", "must_not", {}, "days_since_contact"))
    return out


def _item(name: str, level: str, truth: dict[str, int], column: str) -> dict[str, Any]:
    return {"id": name, "level": level, "truth": truth, "column": column}


def tables(
    index: int, seed: int, variant: synth.Variant
) -> list[tuple[str, pd.DataFrame, str, list]]:
    """(name, table, documentation, items) of one pair."""
    task = ("classification", "regression")[index % 2]
    dirty_name, clean_name = PAIRS[index]
    made = synth.generate(dirty_name, seed, ROWS, task, 1, variant)
    clean = made.clean.drop(columns=["_row", synth.POST_EVENT])
    clean[["f2", "f3"]] = clean[["f2", "f3"]].ffill().bfill()
    return [
        (
            dirty_name,
            made.dirty.drop(columns="_row"),
            documentation(dirty_name, task, variant, False)[0],
            items(made),
        ),
        (clean_name, clean, documentation(clean_name, task, variant, True)[0], []),
    ]


def generate(raw: Path) -> dict[str, Any]:
    """Write the files under ``raw`` and return the datasets in the shape of the key."""
    datasets: dict[str, Any] = {}
    for index, (seed, variant) in enumerate(drawn()):
        for name, frame, text, found in tables(index, seed, variant):
            folder = raw / "planted" / name
            folder.mkdir(parents=True, exist_ok=True)
            data = frame.to_csv(index=False, lineterminator="\n").encode()
            (folder / f"{name}.csv").write_bytes(data)
            (folder / f"{name}.names").write_bytes(text.encode())
            datasets[name] = {
                "files": {f"planted\\{name}\\{name}.csv": hashlib.sha256(data).hexdigest()},
                "documentation_sha256": hashlib.sha256(text.encode()).hexdigest(),
                "items": found,
                # an empty key alone does not make a table clean
                **({} if found else {"synthetic": True}),
            }
    return datasets


def frozen_text(datasets: dict[str, Any]) -> str:
    """``FROZEN.md`` of these datasets."""
    rows = ",\n".join(f"{json.dumps(n)}: {json.dumps(s)}" for n, s in datasets.items())
    return (
        "# Đáp án S1 bậc planted: đóng băng\n\n"
        f"Sinh bằng `logos_eval/s1/planted.py`; sha256 `{digest(datasets)}`.\n\n"
        "Không sửa tay. Đổi `planted.py` hoặc `value_bench/synth.py` là đổi dữ liệu: đóng băng "
        "lại bằng `python -m logos_eval.s1.planted` và bắt đầu một chuỗi số đo mới.\n\n"
        f"```json\n{{\n{rows}\n}}\n```\n"
    )


def write(raw: Path, frozen: Path = FROZEN_DIR) -> tuple[dict[str, Any], str]:
    """(datasets, their sha256), only when what is generated is what ``FROZEN.md`` names."""
    datasets = generate(raw)
    found, named = digest(datasets), frozen_sha256(frozen)
    if found != named:
        raise BenchError(f"the planted tier has sha256 {found}; FROZEN.md froze {named}")
    return datasets, found


if __name__ == "__main__":  # freeze: the only writer of FROZEN.md
    import tempfile

    with tempfile.TemporaryDirectory() as folder:
        text = frozen_text(generate(Path(folder)))
    FROZEN_DIR.mkdir(parents=True, exist_ok=True)
    (FROZEN_DIR / "FROZEN.md").write_bytes(text.encode("utf-8"))
