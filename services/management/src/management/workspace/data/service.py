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
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import UUID

from logos_data.facts import facts as data_facts
from logos_data.objects import (
    CleanVersion,
    Column,
    Constraint,
    Coverage,
    DatasetVersion,
    Document,
    Finding,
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
from logos_dataset import charts, structured_text, worklist
from logos_dataset import eda as eda_core
from logos_dataset import handoff as handoff_core
from logos_dataset import phases as data_phases
from logos_dataset.cleaning import Cleaning, CleaningError
from logos_dataset.context import UNKNOWN, context_of, correct_context, settle_context
from logos_dataset.coverage import CATALOGUE
from logos_dataset.decisions import drifting
from logos_dataset.decisions import settle_metric as decide_metric
from logos_dataset.dictionary import (
    SEAL_MIXES_PERIODS,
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
    meanings,
    read_passage,
    roles_of,
    search_document,
)
from logos_dataset.explore import Exploration, ExploreRefused, shown
from logos_dataset.layers import frame_sha256, ingest
from logos_dataset.multiverse import multiverse as run_multiverse
from logos_dataset.numbers import unknown
from logos_dataset.profile import Profile, profile
from logos_dataset.seal import UNSEALED, SealGate, seed_of
from logos_dataset.steps import StepRefused
from logos_dataset.study import SealSpec, check, recheck
from logos_dataset.verify import verify as verify_version
from sqlalchemy import select

from management.workspace import objects, plain
from management.workspace.data import shapes, store
from management.workspace.data.store import SOURCE_PREFIX, WorkspaceRecord
from management.workspace.data.tables import TABLE_NAME
from management.workspace.models import StudyRecord, Workspace
from management.workspace.record import append_record, core_id, study_writes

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
    unreadable: dict[str, int] | None = None,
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
        "recommendation": {
            "method": rec.method,
            "fraction": rec.fraction,
            "columns": rec.columns,
            "reason": rec.reason,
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
    unreadable: dict[str, int] | None = None,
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
    record: WorkspaceRecord, method: str, fraction: float | None, columns: list[str]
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
        fraction = params_of(record).seal_fraction
    if fraction is not None or columns:
        text += f":{'' if fraction is None else fraction}"
    if columns:
        text += ":" + ",".join(columns)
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


def columns_view(record: WorkspaceRecord, levels: int, rows: int) -> dict[str, Any]:
    """Every column of the data version as the model may see it: its profile (storage type,
    suggested and confirmed role, distinct, missing, value labels, declared missing), its meaning
    if one is written, and from the table its ``levels`` most common values with their counts and,
    for numbers, its quantiles with min and max; then ``rows`` rows of the table. A declared
    outcome shows its name and meaning only: its values are read through the seal's gate."""
    work = cleaning(record)
    frame, hidden = work.frame, set(work.protected)
    meant = {m.column: m for m in meanings(work)}
    stored: dict[str, Column] = {}
    for item in record.items(Column):  # the newest profile of each name
        stored[item.name] = item  # type: ignore[attr-defined]
    columns: list[dict[str, Any]] = []
    for name in (str(c) for c in frame.columns):
        profile = stored.get(name)
        item: dict[str, Any] = {"name": name}
        if profile is not None:
            item.update(
                storage_type=profile.storage_type,
                role_suggested=profile.role_suggested,
                role_confirmed=profile.role_confirmed,
                distinct=profile.distinct,
                missing=profile.missing,
                value_labels=profile.value_labels,
                declared_missing=profile.declared_missing,
            )
        meaning = meant.get(name)
        item["meaning"] = None if meaning is None else {
            "meaning": meaning.meaning, "unit": meaning.unit, "role": meaning.role,
            "sourced": meaning.sourced, "confirmed": meaning.confirmed_by is not None,
        }  # fmt: skip
        if name in hidden:
            item["outcome"] = True
        else:
            item.update(_values(frame[name], levels))
        columns.append(item)
    shown = frame.drop(columns=list(hidden)).head(max(0, rows))
    return {
        "n_rows": len(frame),
        "columns": columns,
        "sample": json.loads(shown.to_json(orient="records", date_format="iso")),
    }


def _values(series: Any, levels: int) -> dict[str, Any]:
    """The most common values of a column with their counts, and its quantiles for numbers."""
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
    if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
        present = series.dropna().astype(float)
        if len(present):
            out["quantiles"] = {
                q: float(present.quantile(v))
                for q, v in (("min", 0), ("q1", 0.25), ("median", 0.5), ("q3", 0.75), ("max", 1))
            }
    return out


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
    question the agent had left unknown (``mark_stale_after_context`` follows), else None."""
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
    return settle_data_context(
        record,
        by,
        domain=before.domain,
        certainty=before.certainty,
        evidence=list(before.evidence),
        alternatives=list(before.alternatives),
        datasheet=dict(before.datasheet),
        reason="a source document says how the rows were sampled or collected",
    )


def confirm(record: WorkspaceRecord, column: str, role: str, by: str) -> dict[str, Any]:
    """Confirm a column's role; the profile and the checks run again when the roles changed.
    ``stale``: the core ids of what the old roles made that the new ones did not give again,
    which ``mark_stale_after_role`` marks stale once written."""
    work = cleaning(record)
    before = roles_of(record, work.version.id)
    made = confirm_role(work, column, role, by)
    stale = rerun_after_roles(record, before)
    return {**dump(made), "label": label(made), "stale": stale}  # type: ignore[dict-item]


def rerun_after_roles(
    record: WorkspaceRecord, before: dict[str, str], force: bool = False
) -> list[str]:
    """The profile and the suite again (``study.recheck``) when the roles now differ from
    ``before`` (or ``force``: the outcome changed); the core ids of the findings gone stale.
    Before a seal decision the checks that read the outcome wait for it: a role settled is no
    choice to read every row, and rows read here could not be kept unseen afterwards."""
    work = cleaning(record)
    if not force and roles_of(record, work.version.id) == before:
        return []
    return recheck(work).stale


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
    return {**_step(made), "effect": work.effect(made.id)}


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


def code_rows(record: WorkspaceRecord, step_id: str) -> dict[str, Any]:
    return cleaning(record).code_rows(step_id)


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
    touches the outcome, or changes values on an assumption, save what ``policy`` leaves to the
    agent (rows, values on an assumption). How the step is written, of the catalogue or as code,
    changes nothing: its class is what it measurably changed."""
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
    or derives from, a column that step changed."""
    work = _revising(record)
    made = work.step(step_id)
    steps = work.step_dicts()
    i = next(n for n, s in enumerate(steps) if s["id"] == made.id)
    removed, touched = [made.id], set(steps[i].get("columns") or [])
    for step in steps[i + 1 :]:
        uses = set(step.get("columns") or []) | set(step.get("derived_from") or [])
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
    """Change one threshold. ``computed``: the core ids of what the old thresholds made, which
    ``mark_stale_after_params`` marks stale once the change is written."""
    computed = computed_under_params(record)
    try:
        made = change_params(record, field, value, reason, by)
    except ParamsRefused as error:
        raise CleaningError(str(error)) from error
    return {"change": dump(made), "computed": computed}


def computed_under_params(record: WorkspaceRecord) -> list[str]:
    """The core ids of the objects the thresholds made: the findings of the library, the
    coverage cards and the multiverses. What is built on them follows by ``based_on``."""
    return [
        item.id
        for item in record.items()
        if (isinstance(item, Finding) and item.source == "library")
        or isinstance(item, Coverage | Multiverse)
    ]


async def mark_stale_after_params(
    app_state, workspace_id: UUID, change: dict[str, Any], computed: list[str]
) -> int:
    """Mark stale, through the Study Record's own stale mechanism, every object the old thresholds
    made and what was built on them; nothing runs again by itself. Returns how many objects of
    this Workspace were marked."""
    why = f"threshold {change.get('field')} changed. Nothing reruns by itself"
    return await _mark_stale(app_state, workspace_id, "data.paramschange", change["id"],
                             change.get("version", 1), computed, why)


async def mark_stale_after_role(
    app_state, workspace_id: UUID, meaning: dict[str, Any], computed: list[str]
) -> int:
    """Mark stale what the old roles made that the profile and the checks did not give again
    (``rerun_after_roles``), as for a change of a threshold. Returns how many were marked."""
    if not computed:
        return 0
    why = f"the role of column {meaning.get('column')} changed to {meaning.get('role')}"
    return await _mark_stale(app_state, workspace_id, "data.columnmeaning", meaning["id"],
                             meaning.get("version", 1), computed, why)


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


async def _mark_stale(
    app_state, workspace_id: UUID, kind: str, cause_id: str, version: int,
    computed: list[str], why: str,
) -> int:
    async with study_writes(app_state, workspace_id) as db:
        from management.workspace.run_scope import data_floor

        cause = objects.ref(kind, store.data_id(cause_id, workspace_id,
                                               await data_floor(db, workspace_id)), version)
        workspace = await db.get(Workspace, workspace_id)
        return await _stale_in(db, workspace, cause, computed, why)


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
            actor_kind="user",
            actor_user_id=None,
            refs=[objects.ref(row.object_kind, row.object_id, row.version), cause],
            object_id=row.object_id,
            object_kind=row.object_kind,
            version=row.version,
        )
    await objects._mark_stale(db, workspace.project_id, upstream, cause)
    return len(upstream)


# ---- the context of the data -------------------------------------------------------------


def data_context(record: WorkspaceRecord) -> dict[str, Any] | None:
    """The latest version of the context of the data, or None."""
    return dump(context_of(record))


def settle_data_context(record: WorkspaceRecord, by: str, **asked: Any) -> dict[str, Any]:
    """The agent settles the context. ``replaced``: the core id of the version before, whose
    dependents ``mark_stale_after_context`` marks stale."""
    before = context_of(record)
    evidence = [
        {**e, "ref": core_id(str(e.get("ref") or ""))} for e in asked.pop("evidence", []) or []
    ]
    sheet = asked.pop("datasheet", None) or {}

    def ids(items):
        return [{**e, "ref": core_id(str(e.get("ref") or ""))} for e in items or []]

    asked["history_evidence"] = ids(asked.get("history_evidence"))
    asked["prior_processing"] = [
        {**p, "evidence": ids(p.get("evidence"))} for p in asked.get("prior_processing") or []
    ]
    asked["understanding"] = [
        {**t, "evidence": ids(t.get("evidence"))} for t in asked.get("understanding") or []
    ]
    if evidence:  # a context without evidence of its own is still refused
        sheet, evidence = _from_documents(record, sheet, evidence)
    made = settle_context(record, evidence=evidence, datasheet=sheet, by=by, **asked)
    return {"context": dump(made), "replaced": None if before is None else before.id}


def correct_data_context(record: WorkspaceRecord, by: str, **asked: Any) -> dict[str, Any]:
    """A person corrects the context; ``replaced`` as for ``settle_data_context``."""
    before = context_of(record)
    made = correct_context(record, by=by, **asked)
    return {"context": dump(made), "replaced": None if before is None else before.id}


async def mark_stale_after_context(
    app_state, workspace_id: UUID, context: dict[str, Any], replaced: str | None
) -> None:
    """What was built on the old version of the context goes stale (the Study Record's own stale
    mechanism); nothing runs again by itself."""
    if replaced is None:
        return
    async with study_writes(app_state, workspace_id) as db:
        from management.workspace.run_scope import data_floor

        floor = await data_floor(db, workspace_id)
        cause = objects.ref("data.datacontext", store.data_id(context["id"], workspace_id, floor), 1)
        workspace = await db.get(Workspace, workspace_id)
        old = store.data_id(replaced, workspace_id, floor)
        await objects._mark_stale(db, workspace.project_id, [(old, 1)], cause)


def label_issues(record: WorkspaceRecord) -> dict[str, Any]:
    found = cleaning(record).find_label_issues()
    return dump(found.finding)  # type: ignore[return-value]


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
    ``allow_unsealed``) and without a prediction; the prediction, then the look based on it, are
    recorded before the chart is built."""
    work, prof = _profiled(record)
    if work.outcome is None:
        raise CleaningError("no outcome is declared: run the checks with an outcome")
    gate = SealGate(work.frame, work.seal, record, allow_unsealed=allow_unsealed)
    if (gate.seal is not None or allow_unsealed) and expected:
        shown = eda_core.outcome_columns(prof.view, work.p)
        unknown = [c for c in expected if c not in shown]
        if unknown:
            raise CleaningError(f"not a column the chart shows: {', '.join(unknown)}")
    # a column known only after the outcome raises no question to hand on
    forbidden = frozenset(c for c, a in handoff_core.answers(work).items() if not a.known_before)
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
            "and the gate (data_outcome_chart)"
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


def answer_timing(
    record: WorkspaceRecord,
    column: str,
    known_before: bool,
    reason: str,
    by: str,
    sure: bool = True,
) -> dict[str, Any]:
    answer, constraint = handoff_core.answer_timing(
        cleaning(record), column, known_before, reason, by, sure
    )
    return {"answer": dump(answer), "constraint": dump(constraint)}


def purpose_view(record: WorkspaceRecord, by: str, **asked: Any) -> dict[str, Any]:
    return dump(handoff_core.purpose_view(cleaning(record), by=by, **asked))  # type: ignore[return-value]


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
        "facts": data_facts(record),
    }


def readiness_of(record: WorkspaceRecord) -> dict[str, Any] | None:
    """The levels the clean version reaches (``handoff``); None while the core holds no data
    version yet."""
    work = _work_or_none(record)
    if work is None:
        return None
    return handoff_core.readiness(work, work.head(), purpose_of(record))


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
    ``published``: a version published from the Workspace's recipe is active. ``critique``: the
    state of the independent critique (``critic.latest``): "stale" once the Study Record marked
    it so (a newer revision or data version); a stale one's limitations leave the label. The
    phases are the platform's (``GET .../phases``)."""
    return copy.deepcopy(
        record.derived(
            "progress",
            lambda: record.read(lambda: _progress(record, published, critique)),
            key=(published, json.dumps(critique, sort_keys=True, default=str)),
        )
    )


def _progress(
    record: WorkspaceRecord, published: bool, critique: dict[str, Any] | None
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
    made = steps(record)
    return data_phases.rows(found, lambda key: worklist.worklist(work, key, made))


def carry(record: WorkspaceRecord, done: Any, entered: Any) -> None:
    """A move forward: each exit condition not met becomes a limitation of the data version
    (``logos_dataset.phases.carry``)."""
    if done.carried and _work_or_none(record) is not None:
        data_phases.carry(cleaning(record), done, entered)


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
            {k: step.get(k) for k in ("kind", "columns", "params")} for step in clean.recipe
        ],
        # what those steps added (a flag for each code they cleared), to read by name
        "added_columns": sorted(set(map(str, table.columns)) - set(map(str, work.frame.columns))),
        "words": [*map(str, frame.columns), *levels(frame, work.p.min_cell)],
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
    table = work.exploration(work.tier2(work.head())).drop(columns=work.protected)
    settings = mining.MiningParams()
    seed = work.seal.seed if work.seal is not None else seed_of(work.version.raw_sha256)
    wrapped = mining.harness_code(
        code, seed=seed, null=null, rows=settings.sample, p=settings, larger=larger
    )
    try:
        (numbers,) = run_code(table, wrapped)
    except StepRefused as refused:
        withheld = [c for c in work.protected if f"'{c}'" in code or f'"{c}"' in code]
        if not withheld:
            raise
        raise StepRefused(
            refused.reason,
            f"{refused}. df holds no {', '.join(withheld)}: it is kept out of this check. For a "
            "pattern about the outcome run your own permutation test (data_load_outcome, then "
            'exec_command), print {"tests": [{"p_value": ...}]} as the last line, and record the '
            "pattern with that run (data_add_pattern)",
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
    )
    return {"run": run.id, "rows": min(len(table), settings.sample), "numbers": judged}


def seal_knowing(
    record: WorkspaceRecord, method: str, fraction: float | None, columns: list[str], why: str
) -> dict[str, Any]:
    """The agent's seal: when columns change along the file, a seal that does not keep the order
    needs ``why``, and leaves the limitation that the rows kept aside mix periods."""
    drift = drifting(_prepare_seal(record))
    out_of_order = bool(drift) and method in ("random", "by_group")
    if out_of_order and not why.strip():
        raise CleaningError(
            f"{len(drift)} columns change along the file ({', '.join(drift[:6])}): its rows may "
            "follow time. Read the documents for the order of the rows; then seal by "
            "tail_by_order (no column: the file's order) or by_time, or give why this seal is "
            "right. A seal is kept once the outcome was read on its rows"
        )
    done = seal(record, method, fraction, columns)
    if out_of_order:
        cleaning(record).add_limitation(
            SEAL_MIXES_PERIODS,
            f"a {method} seal over rows that change along the file: the rows kept aside mix the "
            f"periods, so they do not confirm what holds later in time ({why.strip()})",
        )
    return done


def settle_metric(
    record: WorkspaceRecord, metric: str, baseline: str, reason: str, by: str
) -> dict[str, Any]:
    return dump(decide_metric(cleaning(record), metric, baseline, reason, by))  # type: ignore[return-value]


def keep_as_is(record: WorkspaceRecord, finding_id: str, reason: str, by: str) -> dict[str, Any]:
    return dump(cleaning(record).keep_as_is(core_id(finding_id), reason, by))  # type: ignore[return-value]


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
