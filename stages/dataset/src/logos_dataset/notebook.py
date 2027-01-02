"""A clean version as a notebook that runs again: from the raw file, step by step, to the hash of
the published table.

The notebook is written from the facts the study record holds when it is exported (``Study``); it
keeps no truth of its own and no row of data. Its code calls the same functions that built the
table (``build_intake``, ``apply_step``), so there is no second implementation that could drift:
it needs the ``logos-dataset`` package. A step written as code runs in the notebook's own Python
(``run_here``), as no sandbox is beside it, and its text says so. The ``.ipynb`` is plain nbformat 4
JSON (``nbformat`` is not a dependency of the project)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from logos_dataset.cards import measured
from logos_dataset.combine import Part, combine
from logos_dataset.intake import ReadAs, build_intake
from logos_dataset.rebuild import table_bytes, table_from_bytes
from logos_dataset.steps import CODE, STEP_WORDS, apply_step


@dataclass
class Origin(ReadAs):
    """Where the raw file came from. ``how``: ``uploaded``, ``found by the agent``, ``public
    catalogue`` or ``database connection``. ``stored_name`` picks the reader."""

    how: str
    file_name: str
    stored_name: str
    version: str
    chosen_by: str
    raw_sha256: str
    details: dict[str, Any]
    refs: list[dict[str, Any]]


@dataclass
class RowMeaning:
    """What one row is, as far as the record says."""

    statement: str | None
    refs: list[dict[str, Any]]
    missing: str | None = None


@dataclass
class Stage:
    """The steps that turn one version into the next. Each step has its id, kind, step_class,
    columns, params, reason, state, proposed_by, reviewer, review_reason, approved_at, learns and,
    after ``replay``, its measured ``impact``."""

    label: str
    steps: list[dict[str, Any]]
    output_sha256: str | None
    ref: dict[str, Any]


@dataclass
class FilePart(ReadAs):
    """A file a research line's table is made of besides the primary one (``combine``): its
    role (``stack`` or ``lookup``), the label its rows carry, its ``key`` for a lookup, and the
    file that gives it back: an intake is built again from its raw file (``kind`` intake), a
    published version is its stored table, checked against ``output_sha256``."""

    role: str
    label: str
    key: str | None
    file_name: str
    stored_name: str
    file_sha256: str
    kind: str
    output_sha256: str | None


@dataclass
class Study:
    title: str
    origin: Origin
    row: RowMeaning
    outcome: str | None
    stages: list[Stage]  # the oldest first; the last is the revision exported
    published: bool  # whether the last stage's hash is that of a published version
    #: ``learn_in_fold`` constraints: columns, step (kind), params and the ref of the record.
    folds: list[dict[str, Any]] = field(default_factory=list)
    #: Every column declared an outcome, ``outcome`` first: no step sees one.
    outcomes: list[str] = field(default_factory=list)
    #: The other files of the line, combined with the primary table before the last stage.
    parts: list[FilePart] = field(default_factory=list)
    #: The label of the primary table's rows when files are stacked.
    line_label: str = ""

    def hidden(self) -> list[str]:
        """The columns the steps are kept from: ``outcomes``, else the one ``outcome``."""
        if self.outcomes:
            return list(self.outcomes)
        return [] if self.outcome is None else [self.outcome]


def recipe_entry(step: dict[str, Any]) -> dict[str, Any]:
    return {k: step[k] for k in ("kind", "step_class", "columns", "params")}


def part_table(part: FilePart, data: bytes) -> pd.DataFrame:
    """A part's table from its file, as the Platform read it."""
    if part.kind == "intake":
        built = build_intake(data, part.stored_name, header=True, **part.read_as)
        return table_from_bytes(built.table_bytes())
    return table_from_bytes(data)


def replay(
    data: bytes, study: Study, *, min_cell: int, parts: list[pd.DataFrame] | None = None
) -> None:
    """Build the stages again from the raw bytes and put each step's measured effect on it.
    ``parts``: the tables of ``study.parts``, in their order, combined with the table before
    the last stage (the revision's), as the line's table was."""
    # the Platform's Intake reads the first row as the header: built again the same way
    intake = build_intake(data, study.origin.stored_name, header=True, **study.origin.read_as)
    frame = table_from_bytes(intake.table_bytes())
    hidden = study.hidden()
    for position, stage in enumerate(study.stages):
        if study.parts and position == len(study.stages) - 1:
            frame, _ = combine(
                frame, study.line_label,
                [Part(p.role, p.label, t, key=p.key) for p, t in zip(study.parts, parts or [],
                                                                     strict=True)],
            )  # fmt: skip
        for step in stage.steps:
            after = apply_step(frame, recipe_entry(step), hidden)
            step["impact"] = measured(frame, after, step["columns"], hidden, min_cell)
            frame = after
        frame = table_from_bytes(table_bytes(frame))


def run_here(table: pd.DataFrame, code: str, parts: list[list[int]]) -> list[pd.DataFrame]:
    """The runner of a step written as code (``steps.CodeRunner``) for an exported notebook: in this
    Python, with no sandbox around it. The Platform never uses it."""
    space: dict[str, Any] = {}
    exec(compile(code, "step.py", "exec"), space)  # noqa: S102 - the reader runs their notebook
    step = space["step"]
    return [step(table.copy()), *(step(table.loc[part].copy()) for part in parts)]


def who_approved(step: dict[str, Any]) -> str:
    if step["state"] != "approved":
        return f"not approved (still {step['state']})"
    when = f" at {step['approved_at']}" if step.get("approved_at") else ""
    why = f": {step['review_reason']}" if step.get("review_reason") else ""
    return f"approved by {step['reviewer'] or 'someone not recorded'}{when}{why}"


def effect(step: dict[str, Any]) -> str:
    found = step.get("impact")
    if found is None:
        return "effect not measured"
    parts = [f"{found['cells_changed']} cells changed", f"{found['rows_dropped']} rows dropped"]
    if found["columns_added"]:
        parts.append(f"columns added: {', '.join(found['columns_added'])}")
    return ", ".join(parts)


# ---- fit and transform for what must be learnt inside a fold -------------------------------------

_FOLD_CLASSES = {
    "fill_mean": (
        "FillMean",
        """class FillMean:
    def __init__(self, columns):
        self.columns = columns

    def fit(self, train):
        self.means = {c: pd.to_numeric(train[c], errors="coerce").mean() for c in self.columns}
        return self

    def transform(self, frame):
        out = frame.copy()
        for c in self.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce").astype("float64").fillna(self.means[c])
        return out
""",
    ),
    "standardize": (
        "Standardize",
        """class Standardize:
    def __init__(self, columns):
        self.columns = columns

    def fit(self, train):
        self.scale = {}
        for c in self.columns:
            numbers = pd.to_numeric(train[c], errors="coerce").astype("float64")
            self.scale[c] = (numbers.mean(), numbers.std() or 1.0)
        return self

    def transform(self, frame):
        out = frame.copy()
        for c in self.columns:
            mean, spread = self.scale[c]
            out[c] = (pd.to_numeric(out[c], errors="coerce").astype("float64") - mean) / spread
        return out
""",
    ),
    "frequency_encode": (
        "FrequencyEncode",
        """class FrequencyEncode:
    def __init__(self, columns):
        self.columns = columns

    def fit(self, train):
        self.shares = {
            c: train[c].map(cell_key).value_counts(normalize=True) for c in self.columns
        }
        return self

    def transform(self, frame):
        out = frame.copy()
        for c in self.columns:
            keys = out[c].map(cell_key)
            share = keys.map(self.shares[c]).astype("float64")
            out[c] = share.where(share.notna() | keys.isna(), 0.0)  # a level not in the fold
        return out
""",
    ),
}


def _fold_cells(folds: list[dict[str, Any]]) -> list[tuple[str, str]]:
    if not folds:
        return []
    cells = [
        (
            "markdown",
            "## Learn inside each fold\n\nThese steps learn from other rows. They are **not** "
            "applied here: fit each one on the training rows of a fold, then transform both sides.",
        )
    ]
    defined: set[str] = set()
    for number, fold in enumerate(folds, start=1):
        columns = list(fold["columns"])
        found = _FOLD_CLASSES.get(fold["step"])
        if found is None:
            cells.append(
                (
                    "markdown",
                    f"`{fold['step']}` on {', '.join(columns)} learns from other rows, and no "
                    "fit/transform code can be generated for it: write it yourself.",
                )
            )
            continue
        name, source = found
        if name not in defined:
            defined.add(name)
            imports = "import pandas as pd\nfrom logos_dataset.steps import cell_key\n\n\n"
            cells.append(("code", imports + source))
        cells.append(
            ("code", f"fold_{number} = {name}({columns!r})  # .fit(train).transform(test)")
        )
    return cells


# ---- the notebook --------------------------------------------------------------------------------


def _origin_text(study: Study) -> str:
    o = study.origin
    lines = [
        "## Where the data came from",
        "",
        f"- How it arrived: {o.how}",
        f"- File: `{o.file_name}`, {o.version}",
        f"- Chosen by: {o.chosen_by}",
        f"- sha256 of the raw file: `{o.raw_sha256}`",
    ]
    lines += [f"- {key}: {value}" for key, value in o.details.items() if value is not None]
    return "\n".join(lines)


def _keywords(read: ReadAs) -> str:
    return ", ".join(f"{k}={v!r}" for k, v in read.read_as.items())


def _part_cells(study: Study) -> list[tuple[str, str]]:
    """The cells that read the line's other files and combine them with the table, the way the
    Platform did (``logos_dataset.combine``)."""
    listed = [
        f"- `{p.file_name}`: {p.role} ({p.label}"
        + (f", joined by `{p.key}`" if p.key else "")
        + f"), sha256 `{p.file_sha256}`"
        for p in study.parts
    ]
    code = [
        "from logos_dataset.combine import Part, combine",
        "from logos_dataset.notebook import FilePart, part_table",
        "",
        "parts = []",
    ]
    for p in study.parts:
        code += [
            f"data = Path({p.file_name!r}).read_bytes()",
            f"assert hashlib.sha256(data).hexdigest() == {p.file_sha256!r}, "
            f"'not the same file: {p.file_name}'",
            f"part = FilePart({p.role!r}, {p.label!r}, {p.key!r}, {p.file_name!r}, "
            f"{p.stored_name!r}, {p.file_sha256!r}, {p.kind!r}, {p.output_sha256!r}, "
            f"{_keywords(p)})",
            "table = part_table(part, data)",
        ]
        if p.kind == "published":
            code.append(f"assert frame_sha256(table) == {p.output_sha256!r}, {p.label!r}")
        code.append(f"parts.append(Part({p.role!r}, {p.label!r}, table, key={p.key!r}))")
    code.append(f"df, combined = combine(df, {study.line_label!r}, parts)")
    code.append("print(combined)")
    return [
        (
            "markdown",
            "## The other files of this line\n\nThe table this revision cleans is made of "
            "several files: put each beside this notebook. Stacked files add rows (the column "
            "`source_file` names each row's file); lookups add columns by their key.\n\n"
            + "\n".join(listed),
        ),
        ("code", "\n".join(code)),
    ]


def step_words(step: dict[str, Any]) -> str:
    return STEP_WORDS.get(step["kind"], step["kind"])


def _step_text(number: int, stage: Stage, step: dict[str, Any]) -> str:
    lines = [
        f"### Step {number}: {step_words(step)} in {', '.join(step['columns'])} ({stage.label})",
        "",
        f"- Why: {step['reason']}",
        f"- Who: {who_approved(step)}",
        f"- Measured effect: {effect(step)}",
    ]
    if step.get("learns"):
        lines.append(
            "- **Warning:** this step learnt from all rows and is part of the published table; "
            "do not trust a split made after it."
        )
    if step["kind"] == CODE:
        lines += [
            "- **Read this code before you run it:** the Platform ran it in a sandbox with no "
            "network; the next cell runs it in this Python. Other library versions may give "
            "another table, which the check of the hash then says.",
            "",
            f"```python\n{str(step['params']['code']).strip()}\n```",
        ]
    return "\n".join(lines)


def _cells(study: Study) -> list[tuple[str, str]]:
    o = study.origin
    row = study.row.statement or f"Not known. {study.row.missing}"
    cells: list[tuple[str, str]] = [
        (
            "markdown",
            f"# {study.title}\n\nPut the raw file `{o.file_name}` beside this notebook and install "
            "the `logos-dataset` package, then run every cell.",
        ),
        ("markdown", _origin_text(study)),
        ("markdown", f"## What one row is\n\n{row}"),
        (
            "code",
            "import hashlib\n"
            "from pathlib import Path\n\n"
            "from logos_dataset.intake import build_intake\n"
            "from logos_dataset.layers import frame_sha256\n"
            "from logos_dataset.rebuild import table_bytes, table_from_bytes\n"
            "from logos_dataset.steps import apply_step\n\n"
            f"raw = Path({o.file_name!r}).read_bytes()\n"
            f"assert hashlib.sha256(raw).hexdigest() == {o.raw_sha256!r}, 'not the same raw file'\n"
            f"intake = build_intake(raw, {o.stored_name!r}, header=True, "
            f"{_keywords(o)})\n"
            "df = table_from_bytes(intake.table_bytes())\n"
            f"OUTCOME = {study.outcome!r}\n"
            f"OUTCOMES = {study.hidden()!r}  # every outcome: no step sees one",
        ),
    ]
    number = 0
    for position, stage in enumerate(study.stages):
        if study.parts and position == len(study.stages) - 1:
            cells += _part_cells(study)
        for step in stage.steps:
            number += 1
            cells.append(("markdown", _step_text(number, stage, step)))
            apply = f"df = apply_step(df, {recipe_entry(step)!r}, OUTCOMES)"
            if step["kind"] == CODE:
                apply = (
                    "from logos_dataset.notebook import run_here\n"
                    "from logos_dataset.steps import code_runner\n\n"
                    f"with code_runner(run_here):\n    {apply}"
                )
            cells.append(("code", apply))
        if position < len(study.stages) - 1:
            cells.append(
                (
                    "code",
                    "df = table_from_bytes(table_bytes(df))  # as that version was stored\n"
                    f"assert frame_sha256(df) == {stage.output_sha256!r}, {stage.label!r}",
                )
            )
    cells += _fold_cells(study.folds)
    last = study.stages[-1]
    against = "the published version" if study.published else "this revision (not published yet)"
    cells.append(("markdown", f"## Check the result\n\nThe hash must be that of {against}."))
    cells.append(
        (
            "code",
            "result = frame_sha256(table_from_bytes(table_bytes(df)))\n"
            f"assert result == {last.output_sha256!r}, result\n"
            "print('same table:', result)",
        )
    )
    return cells


def build(study: Study) -> dict[str, Any]:
    """The notebook as nbformat 4 JSON."""
    cells = []
    for number, (kind, source) in enumerate(_cells(study)):
        cell: dict[str, Any] = {
            "cell_type": kind,
            "id": f"cell-{number}",
            "metadata": {},
            "source": source.splitlines(keepends=True),
        }
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
            "language_info": {"name": "python"},
        },
        "cells": cells,
    }
