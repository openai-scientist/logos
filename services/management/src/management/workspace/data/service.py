"""The operations of a data Workspace on its core record. Each runs synchronously (in a thread,
from ``jobs``) and returns what a route or a tool sends: counts, summaries, findings and specs,
never a row of data."""

from __future__ import annotations

import contextlib
import copy
import hashlib
import json
import tempfile
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from string import ascii_letters, digits
from typing import Any
from uuid import UUID

from logos_agent.disclosure import FURTHEST
from logos_data import statements
from logos_data.harmonise import numbers_of
from logos_data.kinds import DOUBT
from logos_data.masks import dates_of
from logos_data.objects import (
    CleanVersion,
    Column,
    ColumnMeaning,
    Constraint,
    Coverage,
    DatasetVersion,
    Document,
    Finding,
    Limitation,
    Look,
    Multiverse,
    ParamsChange,
    Run,
    Seal,
    Step,
    Stored,
    Verification,
)
from logos_data.params import INTEGRITY, Params, ParamsRefused, change_params, params_of
from logos_data.reads import lineage
from logos_dataset import charts, structured_text, worklist
from logos_dataset import eda as eda_core
from logos_dataset import handoff as handoff_core
from logos_dataset import phases as data_phases
from logos_dataset.cleaning import OUTCOME_FREE, Cleaning, CleaningError
from logos_dataset.context import (
    CONTRACT,
    UNKNOWN,
    add_range_check,
    context_of,
    correct_context,
    settle_context,
)
from logos_dataset.context import doubt as doubt_core
from logos_dataset.coverage import CATALOGUE
from logos_dataset.decisions import settle_metric as decide_metric
from logos_dataset.dictionary import (
    add_document,
    add_extract,
    confirm_role,
    declare_one_row_per_case,
    declare_time_order,
    declare_unit_unknown,
    document,
    explains,
    extract_text,
    extracts,
    label,
    left_out,
    meanings,
    read_passage,
    roles_of,
    search_document,
)
from logos_dataset.dictionary import read_levels as levels_core
from logos_dataset.explore import Exploration, ExploreRefused, shown
from logos_dataset.facts import FACTS
from logos_dataset.intake import numbers_as_text
from logos_dataset.layers import frame_sha256, ingest
from logos_dataset.multiverse import multiverse as run_multiverse
from logos_dataset.numbers import unknown
from logos_dataset.profile import Profile, profile
from logos_dataset.rebuild import recipe_sha256
from logos_dataset.seal import UNSEALED, SealGate, seed_of, split_in_use
from logos_dataset.steps import CODE, StepRefused, apply_recipe
from logos_dataset.study import SealSpec, check, recheck
from logos_dataset.suite import number_outcome
from logos_dataset.verify import verify as verify_version
from pandas.api.types import is_bool_dtype, is_numeric_dtype
from sqlalchemy import select

from management.datasets.holdings import SOURCE_PREFIX
from management.workspace import objects, plain
from management.workspace.data import shapes, store
from management.workspace.data.store import WorkspaceRecord, shown_facts
from management.workspace.data.tables import TABLE_NAME
from management.workspace.models import StudyRecord, Workspace
from management.workspace.record import append_record, core_id

#: The source of a document the researcher uploaded.
UPLOAD_SOURCE = "upload"


def dump(item: Stored | None) -> dict[str, Any] | None:
    if item is None:
        return None
    return {"type": type(item).__name__, **item.model_dump(mode="json")}


def latest(record: WorkspaceRecord) -> DatasetVersion:
    versions = list(record.items(DatasetVersion))
    if not versions:
        raise CleaningError("no data version yet: run the checks on a dataset version first")
    return versions[-1]  # type: ignore[return-value]


def _opened_version(record: WorkspaceRecord) -> DatasetVersion | None:
    """The data version of the dataset version the Workspace was opened from."""
    source = f"{SOURCE_PREFIX}{record.opened_from}"
    mine = [v for v in record.items(DatasetVersion) if v.source == source]  # type: ignore[attr-defined]
    return mine[-1] if mine else None  # type: ignore[return-value]


def cleaning(record: WorkspaceRecord) -> Cleaning:
    """The cleaning of the version the Workspace was opened from (else the latest data
    version), with this Workspace's own ``Params`` and the steps of its Working Revision. Made
    once while what it is made of stays: the version, the outcome, the ``Params``, the steps, the
    seals and the constraints (a ``Cleaning`` reads every other object from the record when
    asked, so a new one shows)."""
    version = (_opened_version(record) if record.opened_from else None) or latest(record)
    p = params_of(record)
    made_of = (
        version.id,
        record.outcome,
        p.model_dump_json(),
        json.dumps(record.steps or [], sort_keys=True, default=str),
        record.count(Seal),
        record.count(Constraint),
    )
    return record.derived(
        "cleaning",
        lambda: Cleaning(record, version, outcome=record.outcome, p=p, steps=record.steps or []),
        key=made_of,
        moves_with_lines=False,
    )


class PublishedCleaning(Cleaning):
    """The cleaning of a Workspace whose version is published, to be read: its clean version is
    the one that was verified and published, also once the suite of checks has a newer version
    (the core then names another clean version of the same recipe, verified by no one)."""

    def head(self) -> CleanVersion:
        now = super().head()
        verified = {v.clean_version for v in self.record.items(Verification)}  # type: ignore[attr-defined]
        if now.id in verified:
            return now
        same = [
            v
            for v in self.versions()
            if v.id in verified
            and v.recipe_sha256 == now.recipe_sha256
            and v.tier1_sha256 == now.tier1_sha256
        ]
        return same[-1] if same else now


def _as_published(work: Cleaning) -> Cleaning:
    return PublishedCleaning(
        work.record, work.version, outcome=work.outcome, p=work.p, steps=work.record.steps or []
    )


def columns_read(record: WorkspaceRecord, hidden: Iterable[str]) -> list[str]:
    """The columns of the data behind a run that was given none of ``hidden``."""
    return [str(c) for c in cleaning(record).frame.columns if str(c) not in hidden]


def concealed(record: WorkspaceRecord, recipe: list[Any] | None = None) -> frozenset[str]:
    """The columns no model is sent a value of, in the table as it was read and after ``recipe``
    (the approved steps by default): those of ``Personal.withheld``, and each one a step made from
    their values that no person cleared. What a step reads is not declared for every kind (code
    reads what it likes), so the steps run again with the personal values exchanged: a column that
    comes out different holds something of them, and with no row left to compare every column the
    steps made or changed does."""
    personal = record.personal
    if not personal.withheld or not (record.steps if recipe is None else recipe):
        return personal.withheld
    work, hidden = cleaning(record), personal.withheld
    recipe = work.recipe() if recipe is None else recipe
    frame, protected = work.frame, work.protected
    mine = [c for c in frame.columns if str(c) in hidden]
    if not mine or not recipe:
        return hidden

    def made() -> frozenset[str]:
        clean = apply_recipe(frame, recipe, protected)
        same = frame  # a step may refuse a value the column does not have: nothing is compared
        with contextlib.suppress(Exception):
            other = frame.assign(**{c: _exchanged(frame[c]) for c in mine})
            same = apply_recipe(other, recipe, protected)
        if not len(rows := clean.index.intersection(same.index)):
            same, rows = frame, clean.index
        return hidden | {
            str(c)
            for c in clean.columns
            if str(c) not in personal.cleared
            and (c not in same.columns or not clean.loc[rows, c].equals(same.loc[rows, c]))
        }

    key = (work.version.tier1_sha256, recipe_sha256(recipe), tuple(sorted(protected)), personal)
    return FACTS.of("concealed", key, made)


#: each letter and digit as the next one: a text keeps its shape, so a step still reads it
_NEXT = str.maketrans(ascii_letters + digits, ascii_letters[1:] + "a" + digits[1:] + "0")


def _exchanged(cells: Any) -> Any:
    """The cells with each distinct value made one the column does not have: equal cells stay equal,
    so a step that groups by them does as it did. Refused where no such value can be written."""
    values = list(cells.dropna().unique())
    others = [*values[1:], *values[:1]]
    if is_bool_dtype(cells):
        others = [not v for v in values]
    elif is_numeric_dtype(cells) and values:
        past = 2 * (max(values) - min(values)) + abs(max(values)) + 1
        others = [v + past for v in others]
    else:
        others = [str(v).translate(_NEXT) for v in others]
        for _ in range(len(digits)):  # as far as it takes to meet none of the column's own
            if set(values).isdisjoint(others):
                break
            others = [v.translate(_NEXT) for v in others]
        else:
            raise ValueError("these cells have no letter or digit to exchange")
    return cells.map(dict(zip(values, others, strict=True))).astype(cells.dtype)


#: how a withheld column comes to be shown, for whoever a tool turns away from one
CLEARED = (
    "A person clears one that holds none in the dataset's personal-columns setting, where names "
    "nobody has read are settled too"
)


def by_an_assistant(
    record: WorkspaceRecord, kind: str, columns: list[str], propose: Callable[[], dict[str, Any]]
) -> dict[str, Any]:
    """The step an assistant proposes. One that has to be written from the cells of a withheld
    column (a mapping, a structure, code that makes a column of them) is a person's: its
    parameters, names and refusals would hold those cells. Any other goes on."""
    hidden, made = concealed(record), None
    reads = hidden.intersection(columns) if kind in ("map_values", "structure") else frozenset()
    if not reads:
        made = propose()
        if kind == CODE:
            step = {k: made[k] for k in ("kind", "step_class", "columns", "params")}
            recipe = [*cleaning(record).recipe(), {"step": core_id(made["id"]), **step}]
            reads = concealed(record, recipe) - hidden
    if made is None or reads:
        raise CleaningError(
            f"a {kind} step written from the cells of a column kept from every model is the "
            f"researcher's to add to the recipe: leave that column out of it. {CLEARED}"
        )
    return made


def read_from(record: WorkspaceRecord, version_id: str, outcome: str | None, name: str) -> None:
    """From the next revision on, an opened Workspace reads ``version_id``, taken in now. The
    steps made for the version before were made for its table: they stay with it."""
    record.opened_from = version_id
    record.outcome = outcome
    record.parent_table = None
    record.steps = []
    record.change = f"reads {name}, taken in now; the steps made before stay with the table before"


def _revising(record: WorkspaceRecord) -> Cleaning:
    """The cleaning a change of the steps runs on: the table of the version the Workspace was
    opened from (its layer 1 kept in the core record the first time, with no check run)."""
    if record.steps is None:
        raise CleaningError("open this Workspace from a dataset version first (data/open)")
    if _opened_version(record) is None:
        if record.parent_table is None:
            raise CleaningError("the table of the version this Workspace was opened from is unread")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / TABLE_NAME
            path.write_bytes(record.parent_table)
            ingest(path, record, source=f"{SOURCE_PREFIX}{record.opened_from}")
    return cleaning(record)


def _revised(record: WorkspaceRecord, work: Cleaning, change: str) -> None:
    """The steps the core computed, committed as the next revision by ``jobs``."""
    record.steps = work.step_dicts()
    record.change = change


def as_proposed(seal: Seal) -> dict[str, Any]:
    """The split another study of the project keeps of this table, as it is proposed."""
    return {
        "method": seal.method,
        "fraction": seal.fraction,
        "columns": seal.columns,
        **({"together": True} if seal.together else {}),
        "reason": "Another study of this project already keeps these rows aside: with the same "
        "split and the same outcome, they stay unseen until the first final check, which opens "
        "them for both.",
    }


def _check(
    record: WorkspaceRecord,
    data: bytes,
    file_name: str,
    source: str,
    *,
    outcome: str | None,
    positive: str | None,
    seal_text: str | SealSpec | None,
    allow_unsealed: bool = False,
    dataset_name: str | None = None,
    unreadable: dict[str, Any] | None = None,
) -> dict[str, Any]:
    had_prior_version = any(True for _ in record.items(DatasetVersion))
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / Path(file_name).name
        path.write_bytes(data)
        checked = check(
            path,
            record,
            outcome=outcome,
            positive=positive,
            seal_text=seal_text,
            source=source,
            allow_unsealed=allow_unsealed,
            p=params_of(record),
            # the Platform takes only CSV files whose first row names the columns
            header=True,
            unreadable=unreadable,
        )
    version = latest(record)
    rec = checked.profile.recommendation
    held = split_in_use(record, version.tier1_sha256)
    found = [f for f in checked.findings if f.kind not in ("clear", "skipped")]
    by_check = dict(Counter(f.check for f in found).most_common())
    affected_columns = len({col for f in found for col in f.columns})
    return {
        "dataset_version": version.id,
        "dataset_name": (dataset_name or Path(file_name).stem or "").strip() or None,
        "rows": version.rows,
        "columns": version.columns,
        "outcome": outcome,
        "rerun": had_prior_version,
        "findings": len(found),
        "clear": sum(1 for f in checked.findings if f.kind == "clear"),
        "skipped": sum(1 for f in checked.findings if f.kind == "skipped"),
        "affected_columns": affected_columns,
        "by_check": by_check,
        "looks": checked.looks,
        "recommendation": as_proposed(held)
        if held is not None
        else {
            "method": rec.method,
            "fraction": rec.fraction,
            "columns": rec.columns,
            "reason": f"{rec.reason}; the fraction is the Workspace's own, chosen without the "
            "question: when it compares two groups, half confirms more often",
        },
        "seal": dump(checked.seal),
    }


def run_checks(
    record: WorkspaceRecord,
    data: bytes,
    file_name: str,
    platform_version_id: str,
    *,
    outcome: str | None,
    positive: str | None,
    allow_unsealed: bool = False,
    split: SealSpec | None = None,
    dataset_name: str | None = None,
    unreadable: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Layers 0 and 1, the profile and the suite of a platform dataset version. With
    ``allow_unsealed`` (a Workspace opened with a purpose) and no seal, the checks that read the
    outcome read every row, each read recorded as a Look. With no ``outcome`` asked for, the one
    the Workspace was opened on is set aside: no check takes it for a feature, and the checks
    that read it wait for the seal."""
    if outcome is None and record.outcome is not None:
        outcome, allow_unsealed = record.outcome, False
    source = f"{SOURCE_PREFIX}{platform_version_id}"
    return _check(
        record,
        data,
        file_name,
        source,
        outcome=outcome,
        positive=positive,
        seal_text=split,
        allow_unsealed=allow_unsealed,
        dataset_name=dataset_name,
        unreadable=unreadable,
    )


def declared_outcome(record: WorkspaceRecord) -> str | None:
    """The outcome declared for the latest data version (a constraint of its checks), else the
    one a Workspace opened with a purpose was opened with."""
    version = _opened_version(record) if record.opened_from else None
    if version is None:
        versions = list(record.items(DatasetVersion))
        version = versions[-1] if versions else None
    if version is None:
        return record.outcome
    for c in record.items(Constraint):
        if version.id in c.based_on and c.kind == "outcome":  # type: ignore[attr-defined]
            return c.columns[0]  # type: ignore[attr-defined,no-any-return]
    return record.outcome


def declare_outcome(record: WorkspaceRecord, column: str) -> dict[str, Any]:
    """Declare ``column`` the outcome of the latest data version, before the seal."""
    version = latest(record)
    work = Cleaning(record, version, p=params_of(record))
    work.declare_outcome(column)
    return {"dataset_version": version.id, "outcome": column}


def _prepare_seal(record: WorkspaceRecord) -> Cleaning:
    """Prepare a recipe opened by HTTP before its first look."""
    work = (
        _revising(record)
        if record.steps is not None and _opened_version(record) is None
        else cleaning(record)
    )
    if record.outcome and not any(
        c.kind == "outcome" and c.columns == [record.outcome] and work.version.id in c.based_on
        for c in record.items(Constraint)
    ):
        work.declare_outcome(record.outcome)
    return work


def seal(
    record: WorkspaceRecord,
    method: str,
    fraction: float | None,
    columns: list[str],
    together: bool = False,
) -> dict[str, Any]:
    """Seal the latest data version and run the suite again, its outcome checks now on the
    exploration rows."""
    work = _prepare_seal(record)
    version, outcome, positive = work.version, None, work.positive_raw()
    for c in record.items(Constraint):
        # the first column declared an outcome is the one the seal keeps the classes of
        if version.id in c.based_on and c.kind == "outcome" and outcome is None:  # type: ignore[attr-defined]
            outcome = c.columns[0]  # type: ignore[attr-defined]
    text = method
    if fraction is None and method != "none":
        held = split_in_use(record, work.version.tier1_sha256)
        same = held is not None and (held.method, held.columns) == (method, columns)
        fraction = held.fraction if same else params_of(record).seal_fraction
    if fraction is not None or columns:
        text += f":{'' if fraction is None else fraction}"
    if columns:
        text += ":" + ",".join(columns) + (":together" if together else "")
    made = _check(
        record,
        record.raw(version.raw_sha256),
        str(version.reader_options["file_name"]),
        version.source,
        outcome=outcome,
        positive=positive,
        seal_text=text,
        # read again with the cells the Intake could not read, or it is another data version
        unreadable=version.reader_options.get("unreadable_by_column"),
    )
    if outcome is None:
        made["notes"] = [NO_OUTCOME_YET]
    return made


#: said with a seal made before any outcome is declared
NO_OUTCOME_YET = (
    "No outcome is declared yet: the sealed rows are kept apart, but the seal hides only the "
    "outcome, so until one is chosen (POST /outcome) every column is read on every row. Choose "
    "the outcome before reading further: a column read before it is declared the outcome leaves "
    "what rests on it exploratory."
)


def findings(record: WorkspaceRecord) -> list[dict[str, Any]]:
    """The findings; a column's relation to the outcome only once a prediction opened the chart
    of the outcome (``eda/outcome``): before, the timing questions say how many wait."""
    return [_documented(record, f) for f in handoff_core.open_findings(cleaning(record))]


def _documented(record: WorkspaceRecord, finding: Finding) -> dict[str, Any]:
    """The finding, with what the documents say its code stands for, if they do."""
    item = dump(finding)
    said = [dump(e) for e in extracts(record) if explains(e, finding)]
    return {**item, "documented": said} if said else item  # type: ignore[dict-item,return-value]


def findings_of(record: WorkspaceRecord, source: str) -> list[dict[str, Any]]:
    """The findings of one source (library, agent, rejected); an agent's and a rejected one come
    with every version of it, so the reason, the evidence and the restoration show."""
    work = cleaning(record)
    out = []
    for f in work.findings():
        if f.source != source:
            continue
        item = _documented(record, f)
        if source != "library" or f.version > 1:
            item["history"] = [dump(v) for v in work.history(f.id)]  # type: ignore[index]
        out.append(item)  # type: ignore[arg-type]
    return out


def restore(record: WorkspaceRecord, finding_id: str, reason: str, by: str) -> dict[str, Any]:
    work = cleaning(record)
    restored = work.restore_finding(core_id(finding_id), reason, by)
    return {**dump(restored), "history": [dump(v) for v in work.history(restored.id)]}  # type: ignore[dict-item]


def dictionary(record: WorkspaceRecord) -> dict[str, Any]:
    """The meaning of each column (with "sourced" or "no source") and the documents."""
    work = cleaning(record)
    return {
        "columns": [{**dump(m), "label": label(m)} for m in meanings(work)],  # type: ignore[dict-item]
        "documents": [_document(d) for d in record.items(Document)],  # type: ignore[arg-type]
        "extracts": [dump(e) for e in extracts(record)],
    }


def preview_rows(record: WorkspaceRecord) -> tuple[UUID, list[str], list[list[str]], bool]:
    """Sample the run's input in sheet order, excluding sealed rows and protected values."""
    import pandas as pd

    from management.datasets.preview import PREVIEW_MAX_BYTES, REDACTED

    work = cleaning(record)
    source = work.version.source
    if not source or not source.startswith(SOURCE_PREFIX):
        raise CleaningError("The data version has no platform dataset")
    version_id = UUID(source.removeprefix(SOURCE_PREFIX).partition("#")[0])
    columns = list(work.frame.columns)
    visible = work.exploration(work.frame.index.to_frame(index=True))
    sample = work.frame.loc[visible.index[:40]].drop(columns=work.protected)
    sample = sample.reindex(columns=columns, fill_value=REDACTED)
    rows: list[list[str]] = []
    remaining = PREVIEW_MAX_BYTES
    for values in sample.itertuples(index=False, name=None):
        row = ["" if pd.isna(value) else str(value) for value in values]
        remaining -= sum(len(cell.encode()) + 1 for cell in row)
        if remaining < 0:
            break
        rows.append(row)
    return version_id, columns, rows, len(rows) < len(visible)


def columns_view(
    record: WorkspaceRecord, levels: int, rows: int, only: list[str] | None = None
) -> dict[str, Any]:
    """Every column of the data version, or those of ``only``, as the model may see it: its profile
    (storage type, suggested and confirmed role, distinct, missing, value labels, declared
    missing), its meaning if one is written, and from the table its ``levels`` most common values
    with their counts and, for numbers, how they lie (``_numbers``); then ``rows`` rows of the
    table. A declared outcome shows its name, its meaning and the words among its numbers
    (``_words_among_numbers``), those of the development rows once some are sealed: its values are
    read through the seal's gate. A column of personal data shows its name, its counts and its
    meaning; one nobody has spoken of, how far its furthest value lies too."""
    work = cleaning(record)
    frame, hidden = work.frame, set(work.protected)
    if unknown := [c for c in only or [] if c not in frame.columns]:
        raise CleaningError(f"no column {', '.join(unknown)}: leave only out to list them all")
    names = list(dict.fromkeys(str(c) for c in only or frame.columns))
    personal = record.personal.withheld
    meant = {m.column: m for m in meanings(work)}
    stored: dict[str, Column] = {}
    for item in record.items(Column):  # the newest profile of each name
        stored[item.name] = item  # type: ignore[attr-defined]
    columns: list[dict[str, Any]] = []
    for name in names:
        profile = stored.get(name)
        item: dict[str, Any] = {"name": name}
        if profile is not None:
            item.update(
                storage_type=profile.storage_type,
                role_suggested=profile.role_suggested,
                role_confirmed=profile.role_confirmed,
                distinct=profile.distinct,
                missing=profile.missing,
            )
            if name not in personal:
                item.update(
                    value_labels=profile.value_labels, declared_missing=profile.declared_missing
                )
        meaning = meant.get(name)
        item["meaning"] = None if meaning is None else {
            "meaning": meaning.meaning, "unit": meaning.unit, "role": meaning.role,
            "sourced": meaning.sourced, "confirmed": meaning.confirmed_by is not None,
        }  # fmt: skip
        if name in personal:
            if name in record.personal.hidden:
                item["personal"] = True
            elif name not in hidden and (far := furthest(_values(frame[name], 0))) is not None:
                item[FURTHEST] = {"max": far}  # that a value is far is no value
        elif name in hidden:
            item["outcome"] = True
            item |= _words_among_numbers(work.exploration(frame)[name], levels)
        else:
            item.update(_values(frame[name], levels))
            if profile is not None and profile.role_suggested == "datetime":
                if (times := dates_of(frame[name]).dropna()).size:
                    item |= {"earliest": str(times.min()), "latest": str(times.max())}
        columns.append(item)
    shown = frame[[c for c in names if c not in hidden and c not in personal]]
    shown = shown.head(max(0, rows)) if len(shown.columns) else shown.head(0)
    return {
        "n_rows": len(frame),
        "columns": columns,
        "sample": json.loads(shown.to_json(orient="records", date_format="iso")),
    }


def _values(series: Any, levels: int) -> dict[str, Any]:
    """The most common values of a column with their counts, and how its numbers lie."""
    import pandas as pd

    counts = series.value_counts(dropna=True)
    top = counts.head(max(0, levels))
    out: dict[str, Any] = {
        "levels": [
            {"value": v, "n": int(n)}
            for v, n in zip(
                json.loads(pd.Series(top.index).to_json(orient="values", date_format="iso")),
                top.tolist(),
                strict=True,
            )
        ],  # fmt: skip
        "levels_total": int(counts.size),
    }
    if pd.api.types.is_bool_dtype(series) or pd.api.types.is_datetime64_any_dtype(series):
        return out
    if pd.api.types.is_numeric_dtype(series):
        out |= _numbers(series.dropna().astype(float))
    elif (numbers := numbers_of(series.dropna())).notna().any():
        # text with some numbers in it: every cell is kept as written until someone decides
        out["cells_that_are_numbers"] = {
            "n": int(numbers.notna().sum()), "of": len(numbers), **_numbers(numbers.dropna())
        }  # fmt: skip
    return out


def _numbers(present: Any) -> dict[str, Any]:
    """The quantiles of numbers, how many are 0, and how far the smallest and the largest lie from
    the median, in widths of the middle half: another unit or a code shows there. No verdict."""
    if not len(present):
        return {}
    named = (("min", 0), ("q1", 0.25), ("median", 0.5), ("q3", 0.75), ("max", 1))
    q = {name: float(present.quantile(at)) for name, at in named}
    out: dict[str, Any] = {"quantiles": q, "zeros": int((present == 0).sum())}
    width = q["q3"] - q["q1"]
    out[FURTHEST] = {
        end: round((q[end] - q["median"]) / width, 1) for end in ("min", "max")
    } if width else "the middle half has no width: q1 and q3 are the same number"  # fmt: skip
    return out


def furthest(item: dict[str, Any]) -> float | None:
    """How far the column's furthest value lies from its median, on the scale of
    ``middle_halves_from_median``, for a model that may not see the value: the distance alone. None
    where there is none to give."""
    found = {**item.get("cells_that_are_numbers", {}), **item}.get(FURTHEST)
    return max(map(abs, found.values())) if isinstance(found, dict) else None


def _words_among_numbers(cells: Any, levels: int) -> dict[str, Any]:
    """The words in an outcome of numbers, which made it text, with their counts: "?" or "n/a". No
    number of it: a cell that holds a digit is only counted. Nothing for an outcome of classes,
    whose words are its distribution."""
    import pandas as pd

    cells = cells.dropna().astype("string").str.strip()
    numbers = pd.to_numeric(cells, errors="coerce")
    words = cells[numbers.isna() & (cells != "")]
    if words.empty or not number_outcome(cells):
        return {}
    digits = words.str.contains(r"\d", regex=True)
    named = words[~digits].value_counts()
    return {"words_among_its_numbers": {
        "of_rows": len(cells),
        "words": [{"value": str(v), "n": int(n)} for v, n in named.head(max(0, levels)).items()],
        "other_words": max(0, len(named) - max(0, levels)),
        "cells_with_a_digit_that_are_no_number": int(digits.sum()),
    }}  # fmt: skip


def _document(d: Document) -> dict[str, Any]:
    return {
        "name": d.name,
        "sha256": d.sha256,
        "source": d.source,
        "characters": len(d.text),
        "file_sha256": d.file_sha256,
    }


# ---- source documents ------------------------------------------------------------------------


def upload_document(record: WorkspaceRecord, filename: str, data: bytes) -> dict[str, Any]:
    """Keep the text of a file the researcher gave, with the hash of the file."""
    text = extract_text(filename, data)
    file_sha256 = hashlib.sha256(data).hexdigest()
    return _document(add_document(record, filename, text, UPLOAD_SOURCE, file_sha256))


def _held(record: WorkspaceRecord, sha256: str) -> tuple[Document, Any]:
    """The document, and the table its lines are checked against (None before any data)."""
    doc = document(record, sha256)
    if doc is None:
        held = "; ".join(f"{d.name}: {d.sha256}" for d in record.items(Document))
        raise CleaningError(
            f"no document {sha256} in the study record. The documents are: {held or 'none'}"
        )
    has_data = any(record.items(DatasetVersion))
    return doc, cleaning(record).frame if has_data else None


def read_document(record: WorkspaceRecord, sha256: str, start: int, length: int) -> dict[str, Any]:
    doc, frame = _held(record, sha256)
    text, start, end, withheld = read_passage(doc, start, length, frame, params_of(record))
    return {"text": text, "start": start, "end": end, "total": len(doc.text), "withheld": withheld}


def find_in_document(record: WorkspaceRecord, sha256: str, query: str) -> dict[str, Any]:
    doc, frame = _held(record, sha256)
    passages, matches, withheld = search_document(doc, query, frame, params_of(record))
    return {"passages": passages, "matches": matches, "withheld": withheld}


def extract_from_document(record: WorkspaceRecord, by: str, **asked: Any) -> dict[str, Any]:
    """Keep one thing a document says. ``findings``: the code findings it explains.
    ``context``: a new version of the data context when a sampling or collection entry filled a
    question the agent had left unknown, else None."""
    work = cleaning(record) if any(record.items(DatasetVersion)) else None
    made, meant = add_extract(record, work, by=by, **asked)
    explained = [] if work is None else [f.id for f in work.findings() if explains(made, f)]
    return {
        "extract": dump(made),
        "meanings": [m.id for m in meant],
        "sourced": sum(m.sourced for m in meant),
        "findings": explained,
        "context": _fill_context(record, by),
    }


def read_levels(
    record: WorkspaceRecord,
    column: str,
    codes: list[dict[str, Any]],
    by: str,
    sourced: bool,
    quote: str | None = None,
    all_read: bool = True,
) -> dict[str, Any]:
    """What the agent read in the values of a column (``dictionary.read_levels``): the findings
    the values that are no answer became, for a step to answer, and the values no cell holds.
    Where the ``quote`` lists the values and leaves some out, those are still to read."""
    if column in record.personal.withheld and codes:
        raise CleaningError(f"the values of {column} are personal data: nothing is read in them")
    if column in cleaning(record).protected:
        return {"levels_read": False, "outcome": "its values are read with data_look_at_outcome"}
    missing = [c for c in codes if c["missing"]]
    spelt = [c for c in codes if c["spelling_of"] and not c["missing"]]
    why = "; ".join(f"{c['value']}: {c['means']}" for c in (*missing, *spelt))
    unnamed = {}
    if quote and column not in record.personal.withheld:
        unnamed = left_out(cleaning(record), column, quote, [c["value"] for c in codes])
    made, absent = levels_core(
        cleaning(record), column, by=by,
        missing=list(dict.fromkeys(c["value"].strip() for c in missing)),
        spellings={c["value"]: c["spelling_of"] for c in spelt},
        reason=f"{'sourced' if sourced else 'assumed'}: {why}", sourced=sourced,
        all_read=all_read and not unnamed,
    )  # fmt: skip
    out: dict[str, Any] = {"levels_read": all_read and not unnamed}
    if unnamed:
        shown = {v: n for v, n in unnamed.items() if n >= cleaning(record).p.min_cell}
        out["not_in_the_quote"] = {
            "values": shown,
            "next": "The source lists the values and not these. Say in codes what each is, or ask "
            "the researcher; where they are answers all the same, say so without this quote",
        }
    if made:
        out["to_treat"] = [
            {"finding": f.id, "kind": f.kind, "rows": f.counts.get("levels")} for f in made
        ]
    return out | ({"held_by_no_cell": absent} if absent else {})


def _from_documents(
    record: WorkspaceRecord, datasheet: dict[str, Any], evidence: list[dict[str, Any]]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """The datasheet with the documents' words on sampling and collection where nothing else is
    said, and the quotes added to the evidence."""
    sheet, held = dict(datasheet), list(evidence)
    for item in extracts(record):
        if item.kind in ("sampling", "collection") and sheet.get(item.kind) in (None, "", UNKNOWN):
            sheet[item.kind] = item.content
            held.append({"ref": item.document, "quote": item.quote})
    return sheet, held


def _fill_context(record: WorkspaceRecord, by: str) -> dict[str, Any] | None:
    before = context_of(record)
    # a context a person corrected is theirs
    if before is None or not before.by.startswith("agent:"):
        return None
    sheet, _ = _from_documents(record, before.datasheet, [])
    if sheet == before.datasheet:
        return None
    why = "a source document says how the rows were sampled or collected"
    return settle_data_context(record, by, reason=why)


def confirm(record: WorkspaceRecord, column: str, role: str, by: str) -> dict[str, Any]:
    """Confirm a column's role; the profile and the checks run again when the roles changed.
    ``stale``: the core ids of what the old roles made that the new ones did not give again, marked
    stale with the change."""
    work = cleaning(record)
    before = roles_of(record, work.version.id)
    made = confirm_role(work, column, role, by)
    stale = rerun_after_roles(record, before, by=made)
    return {**dump(made), "label": label(made), "stale": stale}  # type: ignore[dict-item]


def rerun_after_roles(
    record: WorkspaceRecord,
    before: dict[str, str],
    force: bool = False,
    by: ColumnMeaning | None = None,
) -> list[str]:
    """The profile and the suite again (``study.recheck``) when the roles now differ from
    ``before`` (or ``force``: the outcome changed); the core ids of the findings gone stale, marked
    so with the change, for the role ``by`` settled (the last one written by default).
    Before a seal decision the checks that read the outcome wait for it: a role settled is no
    choice to read every row, and rows read here could not be kept unseen afterwards."""
    work = cleaning(record)
    if not force and roles_of(record, work.version.id) == before:
        return []
    stale = recheck(work).stale
    if stale and (by := by or next(reversed(meanings(work)), None)):
        why = f"the role of column {by.column} changed to {by.role}"
        record.outdated.append(store.Outdated(by, stale, why))
    return stale


def one_row_per_case(record: WorkspaceRecord, by: str) -> dict[str, Any]:
    """Settle that each row is one case: the unit of observation is the row."""
    return dump(declare_one_row_per_case(cleaning(record), by))  # type: ignore[return-value]


def unit_unknown(record: WorkspaceRecord, reason: str) -> dict[str, Any]:
    """Settle that the unit of observation cannot be established: a limitation."""
    return dump(declare_unit_unknown(cleaning(record), reason))  # type: ignore[return-value]


def time_order(
    record: WorkspaceRecord, reason: str, by: str, evidence: list[dict[str, Any]] | None = None
) -> dict[str, Any]:
    """Settle that the rows are in time order, on ``evidence``: the stages after keep it."""
    return dump(declare_time_order(cleaning(record), reason, by, evidence or []))  # type: ignore[return-value]


def run_of(record: WorkspaceRecord, run_id: str) -> dict[str, Any] | None:
    """A run of the sandbox: its command, the hashes, how it ended, its disclosed output."""
    for item in record.items(Run):
        if item.id == core_id(run_id):
            return dump(item)
    return None


def add_finding(record: WorkspaceRecord, evidence_id: list[str], **asked: Any) -> dict[str, Any]:
    made = cleaning(record).add_finding(evidence_id=[core_id(e) for e in evidence_id], **asked)
    return dump(made)  # type: ignore[return-value]


def judge(
    record: WorkspaceRecord,
    finding_id: str,
    status: str,
    reason: str,
    evidence: list[dict[str, Any]],
    by: str,
) -> dict[str, Any]:
    """What the agent says a finding is, from ``evidence`` it cites (``cite``). A run cited ended
    ok on this data version without reading the outcome: such a one is no evidence for cleaning."""
    work, finding = cleaning(record), core_id(finding_id)
    refs = [str(e["ref"]) for e in evidence]
    if read := [i for i in refs if work.reads_outcome(i)]:
        raise CleaningError(
            f"{', '.join(read)} read the outcome: it is no evidence for cleaning. {OUTCOME_FREE}"
        )
    if status == "false_alarm":
        if not set(refs) - lineage(work.finding(finding), list(record.items(Finding))):
            raise CleaningError(
                "a finding does not show that it is itself mistaken: cite the run, or another "
                "finding, that shows it"
            )
        return dump(work.reject_finding(finding, refs, reason, by, check_numbers=True))  # type: ignore[return-value]
    if status == "kept":
        work.keep_as_is(finding, reason, by)
        return dump(work.finding(finding))  # type: ignore[return-value]
    for run_id in [i for i in refs if i.startswith("run-")]:
        work.check_evidence(run_id)
    if status == "error":
        sourced = any(e.get("quote") for e in evidence)
        reason = f"{'sourced' if sourced else 'measured'}: {reason}"
    elif refs == [finding]:
        reason += " (judged from the finding alone)"
    return dump(work.classify(finding, status, reason, by))  # type: ignore[arg-type,return-value]


def classify(
    record: WorkspaceRecord, finding_id: str, status: str, reason: str, by: str
) -> dict[str, Any]:
    return dump(cleaning(record).classify(core_id(finding_id), status, reason, by))  # type: ignore[arg-type,return-value]


def steps(record: WorkspaceRecord) -> list[dict[str, Any]]:
    """The steps of the latest Working Revision."""
    return list(record.steps or [])


def propose(record: WorkspaceRecord, by: str, **asked: Any) -> dict[str, Any]:
    asked["findings"] = [core_id(f) for f in asked.get("findings") or []]
    asked["evidence"] = [core_id(e) for e in asked.get("evidence") or []]
    work = _revising(record)
    made = work.propose(by=by, changes_something=True, **asked)
    _revised(record, work, f"added step {made.kind}")
    effect = work.effect(made.id)
    if concealed(record) & set(made.columns):
        effect.pop("dates", None)  # the years of a personal date are read from its values
    return {**_step(made), "effect": effect}


def stored_as_text(record: WorkspaceRecord) -> list[str]:
    """The columns of the table as cleaned now that hold numbers stored as text: the next stage
    reads them as words, whatever was said of their meaning. The classes of an outcome whose
    event is named are left out; so is all while a step cannot be applied, which verify tells."""
    work = cleaning(record)
    if work.failing():
        return []
    clean = apply_recipe(work.frame, work.recipe(), work.protected)
    left = concealed(record) | ({str(work.outcome)} if work.positive() is not None else set())
    return [str(c) for c in clean if str(c) not in left and numbers_as_text(clean[c])]


def propose_text_structure(record: WorkspaceRecord, by: str, **asked: Any) -> dict[str, Any]:
    """The agent's proposal of the structure a text column carries, checked on the column and
    recorded as a step waiting for the researcher."""
    work = _revising(record)
    try:
        made = structured_text.propose(work, by=by, **asked)
    except structured_text.StructureRefused as error:
        raise StepRefused(error.reason, str(error)) from error
    _revised(record, work, "added a text structure step")
    return {**dump(made["step"]), "check": made["check"], "explanation": made["explanation"]}  # type: ignore[dict-item]


def propose_code(record: WorkspaceRecord, by: str, **asked: Any) -> dict[str, Any]:
    asked["findings"] = [core_id(f) for f in asked.get("findings") or []]
    asked["evidence"] = [core_id(e) for e in asked.get("evidence") or []]
    work = _revising(record)
    made = work.propose_code(by=by, **asked)
    _revised(record, work, "added a step written as code")
    return {**_step(made), "effect": work.effect(made.id)}


def not_counted(
    record: WorkspaceRecord, step_id: str, findings: list[str], evidence: list[str]
) -> list[str]:
    """What was cited for the step and read the outcome, so it is no evidence for cleaning."""
    work = cleaning(record)
    kept = {*(made := work.step(step_id)).findings, *made.evidence}
    return [i for i in [*findings, *evidence]
            if core_id(i) not in kept and work.reads_outcome(core_id(i))]  # fmt: skip


def code_rows(record: WorkspaceRecord, step_id: str) -> dict[str, Any]:
    return cleaning(record).code_rows(step_id, without=concealed(record))


def examples(record: WorkspaceRecord, step_id: str) -> list[dict[str, str]]:
    return cleaning(record).examples(step_id)


def preview(record: WorkspaceRecord, step_id: str) -> dict[str, Any]:
    return cleaning(record).preview(step_id)


#: The tiers of change the agent approves by itself: a change of format, and a change of values
#: that cites evidence. A change of values on an assumption, dropping or merging rows and
#: touching the outcome are the researcher's.
AGENT_DECIDES = ("format", "value")


@dataclass(frozen=True)
class CleaningPolicy:
    """How far the agent approves steps by itself beyond format and evidenced values, from the
    Workspace's configuration (``cleaning.*``). The defaults keep both with the researcher."""

    #: a change of values on an assumption (it keeps its limitation)
    auto_assumption: bool = False
    #: dropping or merging rows waits for the researcher
    confirm_destructive: bool = True

    @classmethod
    def of(cls, values: Mapping[str, Any]) -> CleaningPolicy:
        return cls(
            auto_assumption=bool(values.get("cleaning.auto_assumption", False)),
            confirm_destructive=bool(values.get("cleaning.confirm_destructive", True)),
        )


def researcher_approves(
    record: WorkspaceRecord, step_id: str, policy: CleaningPolicy | None = None
) -> bool:
    """Whether the step waits for the researcher: a step that drops or merges rows,
    touches the outcome, or changes values on an assumption: also one that empties a value no
    source and no person named, whatever was measured of it (``Cleaning._step_evidence``); save
    what ``policy`` leaves to the agent (rows, values on an assumption). How the step is written,
    of the catalogue or as code, changes nothing: its class is what it measurably changed."""
    policy = policy or CleaningPolicy()
    step = next((s for s in cleaning(record).steps() if s.id == step_id), None)
    if step is None:
        return True  # refused when it runs: nothing to decide
    if step.step_class == "rows":
        return policy.confirm_destructive
    if step.step_class not in AGENT_DECIDES:
        return True
    if step.step_class == "value" and step.basis == "assumption":
        return not policy.auto_assumption
    return False


#: What a step changes, from its id prefix in the record: the kinds of evidence a step cites.
EVIDENCE_KINDS = {
    "documentextract": "document",
    "columnmeaning": "document",
    "run": "computation",
    "pattern": "computation",
    "finding": "check",
    "timinganswer": "source_answer",
    "answer": "source_answer",
    "datacontext": "context",
}


def _evidence_kinds(evidence: list[str]) -> list[str]:
    kinds = {EVIDENCE_KINDS.get(ref.split("-", 1)[0].split("~", 1)[0], "other") for ref in evidence}
    return sorted(kinds)


def applied_of(
    step: Any,
    before: Any,
    after: Any,
    impact: Mapping[str, Any] | None,
    *,
    by_agent: bool,
) -> dict[str, Any]:
    """What ``step.applied`` keeps of one approved step: the decision, who approved it,
    the evidence and its kinds, the parameters' hash, the table before and
    after (their clean versions' hashes), the measured impact and the findings it was expected
    to answer, whether it can be undone, and the limitation it carries."""
    impact = dict(impact or {})
    assumption = step.basis == "assumption"
    return {
        "summary": f"Applied {step.kind} on {', '.join(step.columns[:4]) or 'the table'}"
        + (" on an assumption" if assumption else ""),
        "step_id": step.id,
        "kind": step.kind,
        "step_class": step.step_class,
        "columns": list(step.columns),
        "findings": list(step.findings),
        "reason": step.reason,
        "proposed_by": step.proposed_by,
        "approved_by": "agent" if by_agent else "researcher",
        "reviewer": step.reviewer,
        "basis": step.basis,
        "evidence": list(step.evidence),
        "evidence_kinds": _evidence_kinds(list(step.evidence)),
        "params_sha256": hashlib.sha256(
            json.dumps(step.params, sort_keys=True, default=str).encode()
        ).hexdigest(),
        "before": None if before is None else {"id": before.id, "sha256": before.tier2_sha256},
        "after": None if after is None else {"id": after.id, "sha256": after.tier2_sha256},
        "state": step.state,
        "impact": {
            k: impact[k]
            for k in (
                "rows_dropped",
                "rows_added",
                "rows_changed",
                "cells_changed",
                "cells_to_missing",
                "outcome_touched",
            )
            if k in impact
        },  # fmt: skip
        # what the preview's suite expected the step to answer and to raise (checks, no values)
        "predicted_findings": {
            "gone": list((impact.get("findings") or {}).get("gone") or []),
            "new": list((impact.get("findings") or {}).get("new") or []),
        },
        # every clean version is rebuilt from the original file and its recipe: a step undone
        # (``undo``) leaves the table as it was before it
        "reversible": True,
        "limitation": "assumption-based: the change rests on no cited evidence"
        if assumption
        else None,
    }


def approve(
    record: WorkspaceRecord,
    step_id: str,
    reviewer: str,
    reason: str | None,
    *,
    by_agent: bool = False,
) -> dict[str, Any]:
    """Approve a step; the next revision's table is its parent's plus the approved steps.
    ``by_agent``: the agent decided it (``researcher_approves``). The answer carries
    ``applied``: what ``step.applied`` keeps of it (``applied_of``)."""
    work = _revising(record)
    before = work.head()
    try:
        impact = work.preview(step_id)  # measured once and kept: usually seen before approval
    except Exception:  # an impact that cannot be measured leaves the approval as it is
        impact = None
    review = work.approve(step_id, reviewer, reason, by_agent=by_agent)
    _revised(record, work, f"approved step {review.step.kind}")
    version = work.head() if review.step.state == "approved" else None
    return {
        "step": _step(review.step),
        "version": dump(version),
        "constraint": dump(review.constraint),
        "applied": applied_of(review.step, before, version, impact, by_agent=by_agent),
    }


def reject(record: WorkspaceRecord, step_id: str, reviewer: str, reason: str) -> dict[str, Any]:
    work = _revising(record)
    made = work.reject(step_id, reviewer, reason)
    _revised(record, work, f"rejected step {made.kind}")
    return _step(made)


def refuse(record: WorkspaceRecord, any_id: str, reviewer: str, reason: str) -> None:
    """A proposed step or new column refused by its id."""
    if any(f["id"] == core_id(any_id) for f in features(record)):
        reject_feature(record, any_id, reviewer, reason)
    else:
        reject(record, core_id(any_id), reviewer, reason)


def undecided(record: WorkspaceRecord) -> list[str]:
    """The steps and new columns that are proposed and wait for a decision."""
    made = steps(record)
    if _work_or_none(record) is not None:  # with no table read yet nothing can be proposed
        made = [*made, *features(record)]
    return [x["id"] for x in made if x.get("state") == "proposed"]


def remove(record: WorkspaceRecord, step_id: str) -> dict[str, Any]:
    """Take a step out of the Working Revision."""
    work = _revising(record)
    made = work.step(step_id)
    record.steps = [s for s in work.step_dicts() if s["id"] != made.id]
    record.change = "dropped a step"
    return _step(made)


def undo(record: WorkspaceRecord, step_id: str) -> list[str]:
    """Take a step out of the Working Revision with the later steps that depend on it: the ids
    taken out, the undone one first. A later step depends on a step taken out when it works on,
    derives from, or picks its rows by, a column that step changed."""
    work = _revising(record)
    made = work.step(step_id)
    steps = work.step_dicts()
    i = next(n for n, s in enumerate(steps) if s["id"] == made.id)
    removed, touched = [made.id], set(steps[i].get("columns") or [])
    for step in steps[i + 1 :]:
        uses = set(step.get("columns") or []) | set(step.get("derived_from") or [])
        uses |= {w["column"] for w in (step.get("params") or {}).get("where") or []}
        if uses & touched:
            removed.append(step["id"])
            touched |= set(step.get("columns") or [])
    record.steps = [s for s in steps if s["id"] not in removed]
    record.change = f"undid step {made.kind}"
    return removed


def _step(step: Step) -> dict[str, Any]:
    return {"type": "Step", **step.model_dump(mode="json", exclude={"version", "based_on"})}


def versions(record: WorkspaceRecord) -> list[dict[str, Any]]:
    return [dump(v) for v in cleaning(record).versions()]  # type: ignore[misc]


def compare(record: WorkspaceRecord, a: str, b: str) -> dict[str, Any]:
    return cleaning(record).compare(core_id(a), core_id(b))


def step_outcomes(record: WorkspaceRecord) -> dict[str, Any]:
    """What the latest verification says of each approved step's findings: fixed, still present
    or not checked again. ``{}`` before any verification. Read against the findings each
    ``step.applied`` expected to answer, this is the predicted against the actual."""
    from logos_data.objects import Verification

    found = list(record.items(Verification))
    if not found:
        return {}
    latest: Any = found[-1]
    findings = next((c for c in latest.conditions if c.get("name") == "findings"), {})
    fixed = set(findings.get("fixed_ids") or [])
    unfixed = set(findings.get("errors_unfixed") or [])
    unchecked = set(findings.get("not_rechecked") or [])
    work = cleaning(record)
    out: dict[str, Any] = {
        "verification": latest.id,
        "clean_version": latest.clean_version,
        "steps": {},
    }
    for step in work.steps():
        if step.state != "approved":
            continue
        answered = set(step.findings)
        out["steps"][step.id] = {
            "fixed": sorted(answered & fixed),
            "still_present": sorted(answered & unfixed),
            "not_rechecked": sorted(answered & unchecked),
        }
    return out


def verify(record: WorkspaceRecord, version_id: str | None) -> dict[str, Any]:
    work = cleaning(record)
    version: CleanVersion = work.clean_version(core_id(version_id)) if version_id else work.head()
    result = verify_version(work, version)
    return {**dump(result), "clean_version": version.id}  # type: ignore[dict-item]


def decided_since_verified(record: WorkspaceRecord) -> bool:
    """Whether a finding was judged or a limitation written after the last verification of the
    clean version, which still says what the decision settled; False for one never verified."""
    if not any(True for _ in record.items(DatasetVersion)):
        return False
    head, since = cleaning(record).head().id, None
    for item in record.items():
        if isinstance(item, Verification) and item.clean_version == head:
            since = False
        elif isinstance(item, Finding | Limitation) and since is not None:
            since = True
    return bool(since)


def verify_newer_decisions(record: WorkspaceRecord) -> None:
    """Verifies the clean version again when a decision is newer than its verification."""
    if decided_since_verified(record):
        verify(record, None)


#: The Skill that says how to read the findings of each kind of error of the coverage card.
COVERAGE_SKILLS = {
    "missing": "missing-mechanisms",
    "disguised_missing": "codes-and-zeros",
    "zero_inflation": "codes-and-zeros",
    "sparse_levels": "codes-and-zeros",
    "label_variants": "codes-and-zeros",
    "unit_errors": "dataset-context",
    "repeated_units": "unit-of-observation",
    "clustering": "unit-of-observation",
    "leakage": "leakage-and-timing",
    "sorted_by_outcome": "leakage-and-timing",
    "structured_text": "structured-text",
}


def coverage_card(work: Cleaning, keep: bool = True) -> dict[str, Any]:
    """The coverage card with, for each kind of error, the findings its checks gave (each with
    its readings, its status and the Skill that says how to decide) and that kind's Skill: what a
    check found sits on the card beside the fact that it ran."""
    card = dump(work.coverage(keep=keep)) or {}
    hits = [f for f in handoff_core.open_findings(work) if f.kind not in ("clear", "skipped")]
    for entry in card.get("entries", []):
        checks = set(CATALOGUE.get(entry["kind"], ("", ()))[1])
        entry["findings"] = [
            {
                "id": f.id,
                "check": f.check,
                "kind": f.kind,
                "columns": list(f.columns),
                "status": f.status,
                "readings": list(f.statistics.get("readings") or []),
                "skill": f.statistics.get("skill"),
            }
            for f in hits
            if f.check in checks
        ]
        entry["skill"] = COVERAGE_SKILLS.get(entry["kind"])
    return card


def coverage(record: WorkspaceRecord) -> dict[str, Any]:
    return coverage_card(cleaning(record))


# ---- the Workspace's own thresholds ---------------------------------------------------


def params(record: WorkspaceRecord) -> dict[str, Any]:
    """The Workspace's ``Params``, the changes made to them and the bounds no change crosses."""
    return {
        "params": params_of(record).model_dump(mode="json"),
        "changes": [dump(c) for c in record.items(ParamsChange)],
        "integrity": {k: {"side": side, "limit": v} for k, (side, v) in INTEGRITY.items()},
    }


def change_param(
    record: WorkspaceRecord, field: str, value: Any, reason: str, by: str
) -> dict[str, Any]:
    """Change one threshold. ``stale``: what the old thresholds made, marked with the change."""
    computed = computed_under_params(record)
    try:
        made = change_params(record, field, value, reason, by)
    except ParamsRefused as error:
        raise CleaningError(str(error)) from error
    why = f"threshold {field} changed. Nothing reruns by itself"
    record.outdated.append(stale := store.Outdated(made, computed, why))
    return {"change": dump(made), "stale": stale}


def computed_under_params(record: WorkspaceRecord) -> list[str]:
    """The core ids of the objects the thresholds made: the findings of the library, the
    coverage cards and the multiverses. What is built on them follows by ``based_on``."""
    return [
        item.id
        for item in record.items()
        if (isinstance(item, Finding) and item.source == "library")
        or isinstance(item, Coverage | Multiverse)
    ]


async def stale_after_defaults(
    db,
    app_state,
    workspace: Workspace,
    before: dict[str, Any] | None,
    after: dict[str, Any],
    run_id: str,
) -> int:
    """A Run opened with other default thresholds than the Run before (the Platform's or the
    project's configuration changed): what the old ones made is marked stale, as for a change in
    the Workspace, unless the Workspace had set that threshold itself. Nothing reruns by itself.
    A Run opened before Runs kept their configuration ran on the suite's own defaults; the first
    Run (``before`` None) marks nothing."""
    store.forget(app_state, workspace.id)
    if before is None:
        return 0
    record = await store.load(db, app_state, workspace)
    own = {c.field for c in record.items(ParamsChange)}  # type: ignore[attr-defined]
    suite = Params().model_dump()
    moved = sorted(
        key.removeprefix("data.")
        for key, value in after.items()
        if key.startswith("data.")
        and key.removeprefix("data.") not in own
        and before.get(key, suite.get(key.removeprefix("data."))) != value
    )
    if not moved:
        return 0
    cause = objects.ref("workspace.run", run_id, 1)
    why = f"the default of {', '.join(moved)} changed. Nothing reruns by itself"
    return await _stale_in(db, workspace, cause, computed_under_params(record), why)


async def mark_outdated(db, workspace: Workspace, record: WorkspaceRecord) -> None:
    """Mark stale, through the Study Record's own stale mechanism, what the operation on ``record``
    made out of date (``store.Outdated``); nothing runs again by itself."""
    for one in record.outdated:
        cause = objects.ref(
            store.object_kind(one.by),
            store.data_id(one.by.id, workspace.id, record.floor),
            1,
        )
        if one.why is None:
            old = [(store.data_id(i, workspace.id, record.floor), 1) for i in one.ids]
            await objects._mark_stale(db, workspace.project_id, old, cause)
        else:
            one.marked = await _stale_in(db, workspace, cause, one.ids, one.why)


async def _stale_in(
    db, workspace: Workspace, cause: dict[str, Any], computed: list[str], why: str
) -> int:
    workspace_id = workspace.id
    from management.workspace.run_scope import data_floor

    floor = await data_floor(db, workspace_id)
    marks = {store.data_id(c, workspace_id, floor) for c in computed}
    rows = await db.scalars(
        select(StudyRecord)
        .where(
            StudyRecord.workspace_id == workspace_id,
            StudyRecord.seq > floor,
            StudyRecord.object_id.in_(marks),
            StudyRecord.kind.like("object.%"),
        )
        .order_by(StudyRecord.seq.asc())
    )
    upstream: list[tuple[str, int]] = []
    for row in rows:
        key = (row.object_id, row.version)
        if row.kind == "object.stale" or key in upstream:
            continue
        upstream.append(key)
        await append_record(
            db,
            workspace_id,
            kind="object.stale",
            payload={
                "summary": f"{plain.capital(plain.name(row.object_kind))} is out of date: {why}.",
                "by": cause,
            },
            actor_kind="platform",
            actor_user_id=None,
            refs=[objects.ref(row.object_kind, row.object_id, row.version), cause],
            object_id=row.object_id,
            object_kind=row.object_kind,
            version=row.version,
        )
    await objects._mark_stale(db, workspace.project_id, upstream, cause)
    return len(upstream)


# ---- the context of the data -------------------------------------------------------------

CONTEXT_PARTS = (
    "domain", "evidence", "certainty", "alternatives", "datasheet", "unknowns", "history",
    "history_evidence", "prior_processing", "understanding", "compares",
)  # fmt: skip


def data_context(record: WorkspaceRecord) -> dict[str, Any] | None:
    """The latest version of the context of the data, or None."""
    return dump(context_of(record))


def settle_data_context(record: WorkspaceRecord, by: str, **asked: Any) -> dict[str, Any]:
    """The agent settles the context; a part not given stays as the version before has it, topic by
    topic of the understanding and one by one of what is unknown: an unknown leaves only by
    ``now_known``, its words. What rests on the version before goes stale with the change."""
    before = context_of(record)
    kept = {} if before is None else {k: getattr(before, k) for k in CONTEXT_PARTS}
    asked = {**kept, **asked}
    asked["datasheet"] = {**kept.get("datasheet", {}), **asked.get("datasheet", {})}
    topics = (
        {t["topic"]: t for t in [*kept.get("understanding", []), *asked["understanding"]]}
        if "understanding" in asked
        else {}
    )
    asked["understanding"] = list(topics.values())
    known = set(asked.pop("now_known", None) or [])
    if known or "unknowns" in asked:
        open_ = {x["what"]: x for x in [*kept.get("unknowns", []), *asked.get("unknowns", [])]}
        asked["unknowns"] = [x for what, x in open_.items() if what not in known]
    asked.setdefault("domain", "")
    asked.setdefault("certainty", "uncertain" if asked.get("unknowns") else "settled")
    evidence = asked.pop("evidence", None) or []
    sheet = asked.pop("datasheet")
    if evidence:  # a context without evidence of its own is still refused
        sheet, evidence = _from_documents(record, sheet, evidence)
    made = settle_context(record, evidence=evidence, datasheet=sheet, by=by, **asked)
    return _replacing(record, before, made)


def correct_data_context(record: WorkspaceRecord, by: str, **asked: Any) -> dict[str, Any]:
    """A person corrects the context, as ``settle_data_context`` settles it."""
    before = context_of(record)
    return _replacing(record, before, correct_context(record, by=by, **asked))


def _replacing(record: WorkspaceRecord, before: Any, made: Any) -> dict[str, Any]:
    """The context settled; what was built on the version before it goes stale."""
    if before is not None:
        record.outdated.append(store.Outdated(made, [before.id]))
    return {"context": dump(made)}


def label_issues(record: WorkspaceRecord) -> tuple[dict[str, Any], list[Any]]:
    """The finding, and the keys of the rows whose label is doubted."""
    work = cleaning(record)
    found = work.find_label_issues()
    return dump(found.finding), work.frame.index[found.positions].tolist()  # type: ignore[return-value]


def outcome_range(record: WorkspaceRecord, low: float | None, high: float | None) -> dict[str, Any]:
    """The outcome with its smallest and largest value on the rows open for exploration, where the
    checks measured them."""
    work = cleaning(record)
    if work.outcome is None:
        raise CleaningError("no outcome is declared: declare it first (data_declare_outcome)")
    found = worklist.outcome_range(work)
    if found is None and low is None and high is None:
        raise CleaningError(
            f"the checks measured no range of {work.outcome}: it is no number, or they wait for "
            "the seal (data_seal)"
        )
    return found or {"column": work.outcome}


def add_range(record: WorkspaceRecord, **asked: Any) -> dict[str, Any]:
    """The values outside a valid range of a column, as a finding (``context.add_range_check``)."""
    asked["evidence"] = [core_id(e) for e in asked["evidence"]]
    return dump(add_range_check(cleaning(record), **asked))  # type: ignore[return-value]


def hold(record: WorkspaceRecord, rule: dict[str, Any], by: str) -> None:
    """What the data contract says of a column (``contract.Rule``), checked on its rows: a finding
    of those that break it, and the values it reads as missing or as another spelling. A rule said
    again is not counted again; one said otherwise, or taken back, takes the place of the first. A
    range from anywhere else stands beside it, and a finding somebody judged stays as judged. What
    somebody said is wrong of it with no way to tell the rows is a finding in their words."""
    work, column = cleaning(record), rule["column"]
    if column in record.personal.withheld:
        return
    said = {k: rule[k] for k in ("low", "high", "written", "follows")}
    old = [
        f
        for f in work.findings()
        if f.check == "agent:valid_range"
        and f.columns == [column]
        and f.source != "rejected"
        and f.statistics["range_source"]["kind"] == CONTRACT
    ]
    if not any(f.status != "unknown" for f in old):
        same = [f for f in old if all(f.statistics.get(k) == v for k, v in said.items())]
        if not same and any(v is not None for v in said.values()):
            add_range(record, column=column, reason=rule["why"], evidence=[],
                      source={"kind": CONTRACT, "said": rule["why"]}, **said)  # fmt: skip
        for f in old:
            if f not in same:
                work.set_aside(f.id, "what must hold for the column was said otherwise since", by)
    words = rule["said_wrong"].strip()
    told = [f for f in work.findings() if f.check == "agent:said_wrong" and f.columns == [column]]
    if words and not any(f.statistics["said"] == words for f in told):
        work.add_finding(name="said_wrong", kind="said_wrong", columns=[column], evidence_id=[],
                         measured={}, statistics={"said": words}, reason=f'"{words}"')  # fmt: skip
    read = column in {m.column for m in meanings(work) if m.levels_read}
    if read or column in work.protected or not (rule["missing"] or rule["spellings"]):
        return
    codes = [
        {"value": v, "means": rule["why"], "missing": True, "spelling_of": ""}
        for v in rule["missing"]
    ]
    codes += [{"value": s["written"], "means": s["means"], "missing": False,
               "spelling_of": s["means"]} for s in rule["spellings"]]  # fmt: skip
    # the contract is shown the common values only: the others are still to read
    read_levels(record, column, codes, by, sourced=False, all_read=False)


def doubt(record: WorkspaceRecord, values: list[float], reason: str) -> list[dict[str, Any]]:
    """Values of the outcome nobody can say are real, as findings (``context.doubt``)."""
    work = cleaning(record)
    if work.outcome is None:
        raise CleaningError("no outcome is declared: declare it first (data_declare_outcome)")
    return [dump(f) for f in doubt_core(work, values, reason, "agent:data")]


# ---- the picture story and the gate of the outcome --------------------------------------


def _profiled(record: WorkspaceRecord) -> tuple[Cleaning, Profile]:
    work = cleaning(record)
    return work, profile(work.ingested, work.protected, work.p)


def eda(record: WorkspaceRecord) -> dict[str, Any]:
    """The charts in layer order, each a Vega-Lite spec of summaries with its explanation."""
    work, prof = _profiled(record)
    return eda_core.story(prof, work.findings(), p=work.p).as_dict()


def outcome(
    record: WorkspaceRecord,
    expected: list[str],
    note: str | None,
    *,
    allow_unsealed: bool = False,
) -> dict[str, Any]:
    """The chart of the outcome: refused before the seal (unless the Workspace goes without one,
    ``allow_unsealed``). The prediction, or that none was stated, then the look based on it, are
    recorded before the chart is built."""
    work, prof = _profiled(record)
    if work.outcome is None:
        raise CleaningError(
            "no outcome is declared yet: name the column the study wants to explain or predict "
            "(data_declare_outcome)"
        )
    gate = SealGate(work.frame, work.seal, record, allow_unsealed=allow_unsealed)
    if (gate.seal is not None or allow_unsealed) and expected:
        shown = eda_core.outcome_columns(prof.view, work.p)
        unknown = [c for c in expected if c not in shown]
        if unknown:
            raise CleaningError(f"not a column the chart shows: {', '.join(unknown)}")
    # a column known only after the outcome raises no question to hand on
    forbidden = frozenset(handoff_core.forbidden(work))
    view = eda_core.outcome_view(
        prof,
        gate,
        expected=expected,
        note=note,
        findings=work.findings(),
        p=work.p,
        forbidden=forbidden,
    )
    return view.as_dict()


def outcome_shapes(record: WorkspaceRecord) -> dict[str, Any] | None:
    """How the outcome changes along each column its chart compared: counts and middle halves of
    groups of the exploration rows, never a row (``shapes``). None until a prediction opened that
    chart: the look recorded then read these same columns beside the outcome on these same rows,
    so this draws what it read and is no new comparison."""
    work = cleaning(record)
    if work.outcome is None or not handoff_core.outcome_open(work):
        return None
    key = UNSEALED if work.seal is None else work.seal.id
    looks = [k for k in record.items(Look) if k.check == eda_core.OUTCOME_LOOK and k.seal == key]
    read = {c for k in looks for c in k.columns}
    view = _profiled(record)[1].view
    rows = work.exploration(view.typed)
    target, numeric = eda_core._target(view, rows, work.p)
    level = None if numeric else shapes.level_shown(target, work.positive_raw())
    drawn = []
    if numeric or level is not None:
        for column in [c for c in eda_core.outcome_columns(view, work.p) if c in read]:
            found = shapes.shape(
                rows[column], target, numeric=column in view.numeric, level=level,
                fewest=max(work.p.min_cell, shapes.FEWEST),
            )  # fmt: skip
            if found is not None:
                drawn.append({"column": column, **found})
    return {"outcome": work.outcome, "level": level, "rows": len(rows), "columns": drawn}


def chart(record: WorkspaceRecord, run_id: str, spec: dict[str, Any]) -> dict[str, Any]:
    """A Vega-Lite spec the agent wrote (with Altair, in the sandbox) from the numbers of one run:
    refused when the run did not end ok, read the outcome (that chart goes through ``outcome``),
    breaks an honesty rule or the pinned schema, or draws a number the run did not give."""
    run = Exploration(cleaning(record)).run(core_id(run_id))
    if run.reads_outcome or cleaning(record).reads_outcome(run.id):
        raise CleaningError(
            "this run read the outcome: a chart of the outcome goes through the prediction "
            "and the gate (data_look_at_outcome)"
        )
    broken = charts.honesty(spec) + charts.schema_errors(spec)
    if broken:
        raise CleaningError("the chart is refused: " + "; ".join(broken[:5]))
    drawn = [
        repr(v) if isinstance(v, float) else str(v)
        for record_ in charts.data_values(spec)
        for v in record_.values()
        if isinstance(v, int | float) and not isinstance(v, bool)
    ]
    strange = [v for v in drawn if unknown(v, run.output or {})]
    if strange:
        raise CleaningError(
            "the chart draws numbers the run did not give: " + ", ".join(strange[:5])
        )
    return {"run": run.id, "spec": spec, "values": len(charts.data_values(spec))}


# ---- the handoff --------------------------------------------------------------------


def timing_questions(record: WorkspaceRecord) -> list[dict[str, Any]]:
    """The questions, each with what the documents say about when its column is known."""
    said = [e for e in extracts(record) if e.kind == "timing"]
    return [
        {**q, "hints": [dump(e) for e in said if q["column"] in e.columns]}
        for q in handoff_core.timing_questions(cleaning(record), gated=True)
    ]


def ask_timing(record: WorkspaceRecord, columns: list[str]) -> None:
    """Refused for a column nothing can be said of (``handoff.ask_timing``)."""
    for column in columns:
        handoff_core.ask_timing(cleaning(record), column)


def timing_answer(record: WorkspaceRecord, column: str) -> dict[str, Any]:
    """What stands of one column's time, and the rule it hands on, if any."""
    work = cleaning(record)
    [asked] = [q for q in handoff_core.timing_questions(work) if q["column"] == column]
    rules = [c for c in handoff_core.constraints(work)
             if (c["kind"], c["columns"]) == ("forbidden_column", [column])]  # fmt: skip
    return {
        "answer": asked["answer"] and {"column": column, **asked["answer"]},
        "constraint": rules[0] if rules else None,
    }


def purpose_view(record: WorkspaceRecord, by: str, **asked: Any) -> dict[str, Any]:
    return dump(handoff_core.purpose_view(cleaning(record), by=by, **asked))  # type: ignore[return-value]


def doubts_by_group(record: WorkspaceRecord) -> list[str]:
    """Which group of the question holds the rows still in doubt (``handoff.doubts_by_group``)."""
    work = cleaning(record)
    return handoff_core.doubts_by_group(work, work.head())


def handoff(record: WorkspaceRecord) -> dict[str, Any]:
    return handoff_core.handoff(cleaning(record), gated=True, purpose=purpose_of(record))


def research_contract(record: WorkspaceRecord) -> dict[str, Any]:
    """What a published version hands the next stages, frozen with it: the handoff document of
    the data core (outcome, constraints, split, readiness, verification, timing questions,
    candidate questions, limitations), the data context and the column dictionary. Facts only:
    what they mean for a hypothesis is the hypothesis stage's to judge. A Workspace whose checks
    never ran holds no facts to hand on: empty."""
    work = _work_or_none(record)
    if work is None:
        return {}
    context = context_of(record)
    return {
        **handoff_core.handoff(work, gated=False, purpose=purpose_of(record)),
        "context": None
        if context is None
        else {
            "domain": context.domain,
            "certainty": context.certainty,
            "datasheet": context.datasheet,
        },
        "dictionary": [
            {
                "column": m.column,
                "meaning": m.meaning,
                "unit": m.unit,
                "role": m.role,
                "sourced": m.sourced,
                # the source's own words: what a later stage quotes, such as a random assignment
                **({"quote": m.quote} if m.sourced and m.quote else {}),
            }
            for m in meanings(work)
        ],  # fmt: skip
        # what a Workspace downstream reads of this one: the package, never the record
        "facts": shown_facts(record, record.personal.withheld),
    }


#: what a contract says of itself, not of the data: the objects it was made from
_REFERENCES = frozenset({"id", "based_on", "limitation", "evidence", "clean_version", "facts",
                         "critic_findings", "critic_review"})  # fmt: skip


def handed(before: dict[str, Any], now: dict[str, Any]) -> list[dict[str, Any]]:
    """What the next stage reads of two contracts, each beside the other: the same review, with the
    same answers, may be worded another way by a later platform, and that is no difference."""
    both = [before, now]
    said = [{k: (c.get("critic_review") or {}).get(k) for k in ("object_id", "version", "state")}
            for c in both]  # fmt: skip
    if said[0] == said[1]:
        both = [{**c, "limitations": [x for x in c.get("limitations", [])
                                      if x.get("kind") != "critique"]} for c in both]  # fmt: skip
    return [contract_content(c) for c in both]


#: what only explains, once added; said another way or taken away, it is a change
EXPLAINS = ("topic", "unknown", "source")
#: what an approved step brings with it: the person agreed to it there
OF_A_STEP = ("table", "limit")


def _agreed(contract: dict[str, Any]) -> dict[tuple[str, str], Any]:
    """The parts of ``contract_content`` a person agrees to, each by its group and its name in
    words. The leads to look at (patterns, candidate questions) are none of them."""
    out: dict[tuple[str, str], Any] = {}
    ready, checks = contract.get("readiness") or {}, contract.get("verification") or {}
    for key, name in (("outcome", "what is measured"),
                      ("positive_class", "which value counts as the outcome")):  # fmt: skip
        out["use", name] = contract.get(key)
    # a level by its conditions, not by the words they are told in
    out["table", "what the table is good enough for"] = (
        ready.get("level"), ready.get("scoped"),
        [[(c["name"], c["holds"]) for c in x["conditions"]] for x in ready.get("levels") or []],
    )  # fmt: skip
    out["table", "what the checks found"] = (checks.get("clean"), checks.get("limitations"))
    for key in ("dataset_version", "views", "decisions"):
        out["table", key.replace("_", " ")] = contract.get(key)
    for x in contract.get("constraints") or []:
        name = f"{', '.join(x['columns']) or 'the rows'}: {x['rule']}"
        out["use", name] = (x["kind"], x["binding"], x["value"])
    for x in contract.get("limitations") or []:
        if x.get("kind") != "phase_exit_unmet":  # of the work, not of the table: in the readiness
            out["limit", f"the limit “{x['text']}”"] = x.get("columns")
    for x in contract.get("dictionary") or []:
        out["column", f"the meaning of {x['column']}"] = (x["meaning"], x["unit"], x["role"])
    known = contract.get("understanding") or {}
    for q, answer in (known.get("datasheet") or {}).items():
        out["source", f"where the data come from ({q.replace('_', ' ')})"] = answer
    for key, name in (("domain", "what the data are about"), ("certainty", "how sure that is"),
                      ("history", "whether the file was cleaned before")):  # fmt: skip
        out["source", name] = known.get(key)
    if known.get("domain") in (None, UNKNOWN):  # nothing yet to be sure of
        out["source", "how sure that is"] = None
    for x in known.get("prior_processing") or []:
        out["source", f"done to the data before: {x['operation']}"] = True
    for x in known.get("items") or []:
        out["topic", f"what was concluded about {x['topic'].replace('_', ' ')}"] = x
    for x in known.get("unknowns") or []:
        out["unknown", f"what is not known: {x['what']}"] = x["implication"]
    return {k: v for k, v in out.items() if k[0] != "source" or v not in (None, UNKNOWN)}


def changed_to_agree(
    before: dict[str, Any], now: dict[str, Any], steps_approved: bool = False
) -> list[str]:
    """What of ``now`` a person who agreed to the contract ``before`` has not agreed to, in words.
    ``steps_approved``: they approved every step between the two, and what those bring."""
    old, new = map(_agreed, handed(before, now))
    out = []
    for group, name in [*old, *(k for k in new if k not in old)]:
        was, is_ = (x.get((group, name)) for x in (old, new))
        added, gone = (group, name) not in old, (group, name) not in new
        if was == is_ and not added and not gone or added and group in EXPLAINS:
            continue
        # a step may make a column or take one away, and what is said of it goes with it
        if steps_approved and (group in OF_A_STEP or added or gone and group == "column"):
            continue
        out.append(name + (" (new)" if added else " (taken away)" if gone else ""))
    return out


def contract_content(contract: Any) -> Any:
    """What the next stage reads of a research contract, without the ids of the objects behind
    it: two contracts of equal content say the same of the data."""
    if isinstance(contract, dict):
        return {k: contract_content(v) for k, v in contract.items() if k not in _REFERENCES}
    if isinstance(contract, list):
        return [contract_content(v) for v in contract]
    return contract


def readiness_of(
    record: WorkspaceRecord,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """The levels the clean version reaches and the limitations it is handed on with
    (``handoff``), as a label states them; none while the core holds no data version yet."""
    work = _work_or_none(record)
    if work is None:
        return None, []
    ready = handoff_core.readiness(work, work.head(), purpose_of(record))
    about = {x.id: [f for f in x.based_on if f.startswith("finding-")] for x in work.limitations()}
    return ready, [
        {
            "code": "recorded_limitation",
            "text": x["text"],
            "limitations": [x["id"]],
            **({"findings": found} if (found := about.get(x["id"])) else {}),
        }
        for x in handoff_core.handed_limitations(work, work.head(), ready, gated=True)
        if x["kind"] != DOUBT  # the label counts them already
    ]


def purpose_of(record: WorkspaceRecord) -> str:
    """The Workspace's purpose, which sets the conditions of the readiness (predict or test when
    it was opened with none)."""
    return record.purpose or handoff_core.PREDICT


def _work_or_none(record: WorkspaceRecord) -> Cleaning | None:
    """The cleaning, or None while the core holds no data version yet."""
    return cleaning(record) if any(True for _ in record.items(DatasetVersion)) else None


def progress(
    record: WorkspaceRecord, published: bool = False, critique: dict[str, Any] | None = None
) -> dict[str, Any]:
    """A read (nothing it computes is written). The constraints, the
    limitations, the coverage card and the label;
    ``published``: a version published from the Workspace's recipe is active, read as it was
    verified (``PublishedCleaning``). ``critique``: the
    state of the independent critique (``critic.latest``): "stale" once the Study Record marked
    it so (a newer revision or data version); a stale one's limitations leave the label. The
    phases are the platform's (``GET .../phases``)."""
    return copy.deepcopy(
        record.derived(
            "progress",
            lambda: record.read(lambda: _progress(record, critique, published)),
            # what is known of the columns is said in any Workspace: it moves with no line here
            key=(
                published,
                json.dumps(critique, sort_keys=True, default=str),
                str(statements.timing(statements.known_of(record))),
            ),
        )
    )


def _progress(
    record: WorkspaceRecord, critique: dict[str, Any] | None, published: bool
) -> dict[str, Any]:
    state = None if critique is None else critique["state"]
    work = _work_or_none(record)
    if work is None:
        return {
            "critique": state,
            "critique_limitations": [],
            "constraints": [],
            "readiness": None,
            "verification": None,
            "label": None,
            "coverage": None,
            "clean_version": None,
        }
    if published:
        work = _as_published(work)
    head_version = work.head()
    document = handoff_core.handoff(work, gated=True, purpose=purpose_of(record))
    limits = list(critique["limitations"]) if critique and state != "stale" else []
    label = document["verification"]["label"] if document["verification"] else None
    if label is not None and limits:
        label += "; " + "; ".join(limits)
    return {
        "critique": state,
        "critique_limitations": limits,
        "constraints": document["constraints"],
        "readiness": document["readiness"],
        "verification": document["verification"],
        "label": label,
        "coverage": dump(work.coverage(keep=False)),  # a read records nothing
        "clean_version": head_version.id,
    }


# ---- the phases ---------------------------------------------------------------------------------


def phase_rows(
    record: WorkspaceRecord,
    published: bool = False,
    critique: str | None = None,
    *,
    as_published: bool = False,
) -> dict[str, Any]:
    """Each phase's exit conditions as the data core reads them (``handoff.readings``), with the
    work left in it (``worklist``): what the platform's phase service shows. A Workspace opened
    from a dataset version has chosen its data even before the core read it. ``as_published``:
    a published version is read as it was verified (``PublishedCleaning``), for a summary only."""
    work = _work_or_none(record)
    if as_published and published and work is not None:
        work = _as_published(work)
    found = handoff_core.readings(work, published, critique, chosen=record.opened_from is not None)
    if work is None:
        return data_phases.rows(found)
    made, hidden = steps(record), concealed(record)

    def left(key: str) -> list[dict[str, Any]]:
        # a question on an outcome no model is sent a value of would quote its ends
        return [i for i in worklist.worklist(work, key, made) if i["tool"] != "ask_researcher"
                or work.outcome not in hidden or i.get("columns") != [work.outcome]]  # fmt: skip

    return data_phases.rows(found, left)


# ---- features, patterns and the multiverse ------------------------------------------------------


def exploration(record: WorkspaceRecord) -> Exploration:
    return Exploration(cleaning(record))


def features(record: WorkspaceRecord) -> list[dict[str, Any]]:
    """Every feature in its latest state, with its claim and the runs and looks beside it."""
    return [shown(f) for f in exploration(record).features()]


def patterns(record: WorkspaceRecord) -> list[dict[str, Any]]:
    return [shown(p) for p in exploration(record).patterns()]


def questions(record: WorkspaceRecord) -> list[dict[str, Any]]:
    return exploration(record).questions()


def propose_feature(record: WorkspaceRecord, by: str, **asked: Any) -> dict[str, Any]:
    return shown(exploration(record).propose_feature(by=by, **asked))


def feature_waits(record: WorkspaceRecord, feature_id: str) -> bool:
    """Whether the feature waits for the researcher: one that learns from other rows. One
    computed from its own row changes no column and no meaning."""
    try:
        return exploration(record).feature(core_id(feature_id)).learning != "local"
    except CleaningError:
        return False  # refused when it runs: nothing to decide


def approve_feature(
    record: WorkspaceRecord, feature_id: str, reviewer: str, reason: str | None
) -> dict[str, Any]:
    feature, constraint = exploration(record).approve_feature(core_id(feature_id), reviewer, reason)
    return {"feature": shown(feature), "constraint": dump(constraint)}


def reject_feature(
    record: WorkspaceRecord, feature_id: str, reviewer: str, reason: str
) -> dict[str, Any]:
    return shown(exploration(record).reject_feature(core_id(feature_id), reviewer, reason))


def add_pattern(record: WorkspaceRecord, by: str, **asked: Any) -> dict[str, Any]:
    if asked.get("run"):
        asked["run"] = core_id(asked["run"])
    if asked.get("challenge_run"):
        asked["challenge_run"] = core_id(asked["challenge_run"])
    work = exploration(record)
    made = work.add_pattern(by=by, **asked)
    if made.claim != "corrected":
        # its own run gave p values: the correction is arithmetic, no step of the agent
        with contextlib.suppress(ExploreRefused):
            made = work.correct(made.id, made.run)
    return shown(made)


def assess_pattern(
    record: WorkspaceRecord,
    pattern_id: str,
    status: str,
    reason: str,
    evidence: list[str],
    duplicate_of: str | None = None,
) -> dict[str, Any]:
    made = exploration(record).assess_pattern(
        core_id(pattern_id), status, reason, [core_id(e) for e in evidence],
        core_id(duplicate_of) if duplicate_of else None,
    )  # fmt: skip
    return shown(made)


def correct(record: WorkspaceRecord, object_id: str, run: str) -> dict[str, Any]:
    return shown(exploration(record).correct(core_id(object_id), core_id(run)))


def _clean_at(work, record: WorkspaceRecord, at: str | None):
    """The clean version ``at`` names, as its recipe makes it: a Workspace downstream works on
    the version it pinned, also after the data stage took another step. The clean version now
    when it names none, or names the data version itself (a pin made before a publication)."""
    from logos_data.objects import CleanVersion

    if at in (None, work.version.id):
        return work.head()
    for made in record.items(CleanVersion):
        if made.id == at and made.dataset_version == work.version.id:
            return made
    raise CleaningError(
        f"{at} is no clean version of the data this Workspace now works on ({work.version.id}): "
        "ask the researcher to pin the data anew"
    )


def _none_personal(hidden: frozenset[str], columns: list[str]) -> None:
    if barred := sorted(hidden.intersection(columns)):
        raise CleaningError(
            f"{', '.join(barred)}: named personal data, or not yet read for it, so kept from "
            f"every model: go on without it. {CLEARED}"
        )


def exploration_rows(
    record: WorkspaceRecord, columns: list[str], comparisons: int, at: str | None = None
) -> dict[str, Any]:
    """The exploration rows of the clean version ``at`` (the one now by default), in their order,
    with ``columns`` and the outcome, read through the seal's gate: one ``Look`` on them, counting
    ``comparisons``."""
    from logos_dataset.rebuild import table_bytes

    from management.workspace.data.sandbox import levels

    work = cleaning(record)
    if work.outcome is None:
        raise CleaningError("no outcome is declared for this data version")
    clean = _clean_at(work, record, at)
    whole = work.exploration(work.tier2(clean))
    table = whole.drop(columns=work.protected)
    hidden = concealed(record, clean.recipe)
    _none_personal(hidden, [c for c in columns if c != work.outcome])
    columns = [c for c in columns if c != work.outcome]  # it comes with the rows, named or not
    if unknown := [c for c in columns if c not in table.columns]:
        raise CleaningError(
            f"not a column of the clean version: {', '.join(unknown)} (the outcome comes with the "
            "rows)"
        )
    gate = SealGate(work.frame, work.seal, record)
    rows = gate.exploration("question_code", [work.outcome, *columns], comparisons)
    kept = table.loc[table.index.isin(rows.index), columns]
    # the outcome after its own steps too: its unit, its codes, its impossible values
    frame = kept.assign(**{work.outcome: whole.loc[kept.index, work.outcome]})
    return {
        "table": table_bytes(frame),
        "rows": len(frame),
        "outcome": work.outcome,
        "positive": work.positive(clean.recipe),
        "cleaning": [
            {k: step.get(k) for k in ("kind", "columns", "params")}
            for step in clean.recipe
            if not hidden & set(step.get("columns") or [])
        ],
        # what those steps added (a flag for each code they cleared), to read by name
        "added_columns": sorted(set(map(str, table.columns)) - set(map(str, work.frame.columns))),
        "words": [
            *map(str, frame.columns),
            *levels(frame.drop(columns=[c for c in frame if str(c) in hidden]), work.p.min_cell),
        ],
        # the outcome holds personal data: the code reads it, the model its aggregates alone
        "limited": work.outcome in hidden,
    }


def mine(
    record: WorkspaceRecord, method: str, columns: list[str], *, allow_unsealed: bool = False,
    at: str | None = None,
) -> dict[str, Any]:  # fmt: skip
    """A mining method of the data core (``logos_dataset.mining``) on the exploration rows of the
    clean version ``at``, the one now by default (the outcome kept out), recorded as a ``Run``
    whose output holds every test it made, so a pattern can name it and ``correct`` can count
    them. Subgroups read the outcome: through the seal's gate, with a ``Look`` that counts every
    group tested."""
    from logos_dataset import mining
    from logos_dataset.runs import add_run

    work = cleaning(record)
    # the clean table keeps the outcome columns, after their own steps: only subgroups read them
    clean = _clean_at(work, record, at)
    whole = work.exploration(work.tier2(clean))
    table = whole.drop(columns=work.protected)
    _none_personal(concealed(record, clean.recipe), columns)
    unknown = [c for c in columns if c not in table.columns]
    if unknown:
        raise CleaningError(
            f"not a column of the clean version: {', '.join(unknown)} (the outcome is read only "
            "as the target of subgroups)"
        )
    if len(columns) < (1 if method == "subgroups" else 2):
        raise CleaningError(f"{method} needs more columns")
    p, settings = work.p, mining.MiningParams()
    seed = work.seal.seed if work.seal is not None else seed_of(work.version.raw_sha256)
    try:
        if method == "subgroups":
            if work.outcome is None:
                raise CleaningError("subgroups need a declared outcome")
            tests = len(mining.Groups(table[columns], columns, p.min_cell, settings))
            gate = SealGate(work.frame, work.seal, record, allow_unsealed=allow_unsealed)
            rows = gate.exploration("mining_subgroups", [work.outcome, *columns], max(tests, 1))
            # a cell a step emptied has no outcome to compare
            target = whole.loc[whole.index.isin(rows.index), work.outcome].dropna()
            table = table.loc[target.index]
            found = mining.subgroups(
                table.loc[table.index.isin(rows.index), columns], columns,
                target.loc[target.index.isin(table.index)],
                positive=work.positive(clean.recipe), min_cell=p.min_cell,
                q=p.leakage_q, p=settings, seed=seed,
            )  # fmt: skip
        elif method == "rules":
            found = mining.rules(
                table, columns, seed=seed, min_cell=p.min_cell, q=p.leakage_q, p=settings
            )
        elif method in ("clusters", "components"):
            find = mining.clusters if method == "clusters" else mining.components
            found = find(table, columns, seed=seed, min_cell=p.min_cell, p=settings)
        else:
            raise CleaningError(f"no method {method}; one of {', '.join(mining.METHODS)}")
    except mining.MiningRefused as error:
        raise CleaningError(str(error)) from error
    tests = [{"p_value": v} for v in found.pop("p_value", [])]
    # every test once, under ``tests``: the shown items keep theirs under other names
    for item in [*found.get("rules", []), *found.get("subgroups", [])]:
        item["p_raw"] = item.pop("p_value")
    # the call as it can be made again: the method, its columns, seed and parameters, and the
    # digest of the rows it read
    called = (
        f"logos_dataset.mining.{method}(columns={columns!r}, seed={seed}, min_cell={p.min_cell}, "
        f"q={p.leakage_q}, p={settings!r})"
    )
    run = add_run(
        record,
        command=called,
        image="logos_dataset",
        version_id=work.version.id,
        status="ok",
        tables={"exploration_rows": frame_sha256(table[columns])},
        output={**found, "tests": tests},
        reads_outcome=method == "subgroups",
        columns=columns_read(record, concealed(record)),
    )
    return {"run": run.id, **found}


def check_pattern(
    record: WorkspaceRecord, code: str, null: str, larger: bool = True
) -> dict[str, Any]:
    """The agent's own mining code (``mine(df)`` returning the numbers a pattern rests on), run
    in the sandbox by the data core's harness on the clean version's exploration rows (the
    outcome kept out), on tables with no structure (``null``) and on bootstrap resamples; the
    numbers judged and recorded as a ``Run`` a pattern can name, its tests counted."""
    from logos_dataset import mining
    from logos_dataset.runs import add_run
    from logos_dataset.steps import run_code

    if "def mine(" not in code:
        raise CleaningError("the code must define mine(df) returning a dict of numbers")
    if null not in ("shuffle_columns", "gaussian"):
        raise CleaningError("null is shuffle_columns or gaussian")
    work = cleaning(record)
    hidden = concealed(record)
    table = work.exploration(work.tier2(work.head()))
    table = table.drop(columns=[c for c in table if c in work.protected or str(c) in hidden])
    settings = mining.MiningParams()
    seed = work.seal.seed if work.seal is not None else seed_of(work.version.raw_sha256)
    wrapped = mining.harness_code(
        code, seed=seed, null=null, rows=settings.sample, p=settings, larger=larger
    )
    try:
        (numbers,) = run_code(table, wrapped)
    except StepRefused as refused:
        withheld = [c for c in [*work.protected, *hidden] if f"'{c}'" in code or f'"{c}"' in code]
        if not withheld:
            raise
        raise StepRefused(
            refused.reason,
            f"{refused}. df holds no {', '.join(withheld)}: it is kept out of this check. For a "
            "pattern about the outcome run your own permutation test (data_load_outcome, then "
            'exec_command), print {"tests": [{"p_value": ...}]} as the last line, and record the '
            "pattern with that run (data_pattern)",
        ) from refused
    judged = mining.judged(numbers.reset_index(drop=True), larger, settings.exceed)
    if not judged:
        raise CleaningError("mine(df) gave no finite number")
    run = add_run(
        record,
        command=code,
        image="logos_dataset.mining.harness",
        version_id=work.version.id,
        status="ok",
        output={
            "method": "agent code",
            "null": null,
            "claim": "larger" if larger else "smaller",
            "rows": min(len(table), settings.sample),
            "numbers": judged,
            "tests": [{"p_value": v["null_p"]} for v in judged.values()],
        },
        columns=columns_read(record, hidden),
    )
    return {"run": run.id, "rows": min(len(table), settings.sample), "numbers": judged}


def settle_metric(
    record: WorkspaceRecord, metric: str, baseline: str, reason: str, by: str
) -> dict[str, Any]:
    return dump(decide_metric(cleaning(record), metric, baseline, reason, by))  # type: ignore[return-value]


def keep_as_is(record: WorkspaceRecord, finding_id: str, reason: str, by: str) -> dict[str, Any]:
    return dump(cleaning(record).keep_as_is(core_id(finding_id), reason, by))  # type: ignore[return-value]


def values_to_read(record: WorkspaceRecord) -> dict[str, dict[str, int]]:
    """The values nobody has read yet, by column (``worklist.values_to_read``), but those of
    columns no model is sent a value of."""
    hidden = concealed(record)
    return {c: v for c, v in worklist.values_to_read(cleaning(record)).items() if c not in hidden}


def treatment_options(
    record: WorkspaceRecord, finding_ids: list[str]
) -> dict[str, list[dict[str, Any]]]:
    """The options of each finding, keyed by the id it was asked by."""
    from logos_dataset.multiverse import treatment_options as options

    core = [core_id(i) for i in finding_ids]
    made = options(cleaning(record), core)
    return {asked: made[c] for asked, c in zip(finding_ids, core, strict=True)}


def multiverse(record: WorkspaceRecord) -> dict[str, Any]:
    return dump(run_multiverse(cleaning(record)))  # type: ignore[return-value]
