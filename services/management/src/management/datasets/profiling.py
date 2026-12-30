"""The profile of an uploaded table, computed in the background and kept by the table's hash.

Upload keeps the original file and builds its Intake (the typed table) at once, as before; this
module then runs, one by one, the checks that need neither a column's role nor an outcome, and
keeps each result in ``table_checks``:

- ``column_stats``: what each column holds (valid, unreadable, empty and coded cells, distinct
  values, the common values, the spread of numbers and dates);
- ``privacy``: the columns that look personal, read from their names and from all their cells;
- ``suite``: the Data Workspace's own checks with no role and no outcome (``logos_dataset``'s
  profile and table checks), so the upload and the Survey read one implementation.

A check that fails leaves its own error and nothing else: the original file and the Intake stay.
Nothing here changes a value of the table (no code is turned into a missing cell, no row is
dropped): the profile only describes. The worker picks the checks up from the table, so a check
left running by a restart is taken again.

A package is profiled as the one table its files combine into, the table a Data run reads, and not
file by file. That table has no Intake: its checks are kept under the package's own hash, which
covers the files and how they combine, so a change of either is another table. A package whose
files do not combine has no profile."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import tempfile
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from functools import partial
from pathlib import Path
from typing import Any
from uuid import UUID

import numpy as np
import pandas as pd
from logos_dataset.intake import IntakeError, build_intake
from sqlalchemy import and_, exists, select
from sqlalchemy.ext.asyncio import AsyncSession

from management.datasets.intake import IntakeBroken, load_intake
from management.datasets.models import DatasetVersion, TableCheck
from management.datasets.personal_names import guess_personal_column
from management.datasets.preview import _personal_value

logger = logging.getLogger("management.datasets.profiling")

#: The checks run at upload, cheapest first: the profile is shown as each one ends.
CHECK_ORDER = ("column_stats", "privacy", "suite")
#: A check left ``running`` longer than this was stopped by a restart: it is taken again.
STALE_AFTER = timedelta(minutes=15)
#: Attempts before a failing check is left ``failed`` until someone retries it.
MAX_ATTEMPTS = 2
#: The tables the library checks read whole; a larger one is described but not checked here.
SUITE_MAX_CELLS = 20_000_000
#: The cells of a column read for personal values.
PRIVACY_SCAN_CELLS = 20_000
TOP_VALUES = 10
HISTOGRAM_BINS = 20
TABLE_NAME = "table.parquet"


@dataclass(frozen=True, slots=True)
class CombinedTable:
    """The table a package's files combine into, described as an Intake describes its own."""

    id: UUID
    dataset_id: UUID
    row_count: int
    column_names: list[str]
    #: the package's hash: the table itself is built when it is read, and has no recorded hash
    output_sha256: str
    sheet: str = ""


def combined_table(version: DatasetVersion) -> CombinedTable | None:
    """The combined table of a package version; ``None`` when its files make no table."""
    summary = version.combine_summary or {}
    columns = summary.get("columns")
    if (
        version.layout != "package"
        or not version.package_sha256
        or summary.get("status") != "ok"
        or not columns
    ):
        return None
    return CombinedTable(
        version.id,
        version.dataset_id,
        int(summary.get("rows") or 0),
        [str(c) for c in columns],
        version.package_sha256,
    )


def _suite_version() -> str:
    from logos_data.params import SUITE_VERSION

    return SUITE_VERSION


#: How the upload reads a table for the core checks; a change here computes them again.
SUITE_READ = "as-workspace-intake"


def _suite_params_hash() -> str:
    from logos_data.params import Params

    return hashlib.sha256((Params().model_dump_json() + SUITE_READ).encode()).hexdigest()


def checker_key(check: str) -> tuple[str, str]:
    """A check's version and the hash of its parameters: with the table, its cache key."""
    if check == "suite":
        return _suite_version(), _suite_params_hash()
    return "1", "-"


# ---- the checks ---------------------------------------------------------------------------------


def _number(value: Any) -> float | int | None:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    return value


def _text(value: Any) -> str:
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return str(value)


def _is_code(value: Any, codes: list[str]) -> bool:
    """A cell holding a declared missing code, written ``999`` in the file and read ``999.0``."""
    if str(value) in codes:
        return True
    try:
        number = float(value)
    except (TypeError, ValueError):
        return False
    for code in codes:
        try:
            if float(code) == number:
                return True
        except ValueError:
            continue
    return False


def _histogram(values: pd.Series, integer: bool) -> list[dict[str, Any]]:
    distinct = values.nunique()
    if integer and distinct <= HISTOGRAM_BINS:
        counts = values.value_counts().sort_index()
        return [{"from": _number(k), "to": _number(k), "count": int(c)} for k, c in counts.items()]
    counts, edges = np.histogram(values.to_numpy(dtype="float64"), bins=HISTOGRAM_BINS)
    return [
        {"from": float(edges[i]), "to": float(edges[i + 1]), "count": int(counts[i])}
        for i in range(len(counts))
    ]


def _date_histogram(values: pd.Series) -> list[dict[str, Any]]:
    span_days = (values.max() - values.min()).days
    freq = "MS" if span_days <= 5 * 366 else "YS"
    counts = values.dt.to_period("M" if freq == "MS" else "Y").value_counts().sort_index()
    return [
        {"from": str(period), "to": str(period), "count": int(c)} for period, c in counts.items()
    ]


def column_stats(intake) -> dict[str, Any]:
    """What each column of the Intake holds. ``mismatched``: cells the read could not take as the
    column's type (kept as text in the Intake's ledger); ``coded``: cells that hold a declared
    missing code (still values: nothing is turned into a missing cell)."""
    frame: pd.DataFrame = intake.frame
    rows = len(frame)
    unreadable = Counter(str(e["column"]) for e in intake.exceptions)
    columns = []
    for name in frame.columns:
        column = str(name)
        series = frame[name]
        kind = intake.types.get(column, "text")
        empty = series.isna()
        mismatched = min(unreadable.get(column, 0), int(empty.sum()))
        codes = [str(c) for c in intake.coded_missing.get(column, [])]
        coded = (
            series.map(lambda v, c=codes: _is_code(v, c)) & ~empty
            if codes
            else pd.Series(False, index=series.index)
        )
        present = series[~empty & ~coded]
        stats: dict[str, Any] = {
            "name": column,
            "type": kind,
            "valid": int(len(present)),
            "mismatched": mismatched,
            "missing": int(empty.sum()) - mismatched,
            "coded": int(coded.sum()),
            "codes": codes,
            "unique": int(present.nunique()),
        }
        counts = present.map(_text).value_counts()
        stats["top"] = [{"value": v, "count": int(c)} for v, c in counts.head(TOP_VALUES).items()]
        stats["other"] = int(counts.iloc[TOP_VALUES:].sum()) if len(counts) > TOP_VALUES else 0
        if kind in ("integer", "float") and len(present):
            values = pd.to_numeric(present, errors="coerce").dropna()
            if len(values):
                q = values.quantile([0.25, 0.5, 0.75])
                stats["numeric"] = {
                    "min": _number(values.min()),
                    "max": _number(values.max()),
                    "mean": float(values.mean()),
                    "std": float(values.std()) if len(values) > 1 else 0.0,
                    "q25": float(q.loc[0.25]),
                    "q50": float(q.loc[0.5]),
                    "q75": float(q.loc[0.75]),
                    "zeros": int((values == 0).sum()),
                }
                stats["histogram"] = _histogram(values, kind == "integer")
        elif kind == "datetime" and len(present):
            values = pd.to_datetime(present, errors="coerce").dropna()
            if len(values):
                stats["datetime"] = {
                    "min": values.min().isoformat(),
                    "max": values.max().isoformat(),
                }
                stats["histogram"] = _date_histogram(values)
        columns.append(stats)
    duplicates = int(frame.duplicated().sum()) if rows else 0
    return {"rows": rows, "columns": columns, "exact_duplicate_rows": duplicates}


def privacy_scan(intake) -> dict[str, Any]:
    """The columns that look personal: from the header (a name, a personal identifier, a
    ``<person>_id``) or from the cells (an email address, a phone number), read over up to
    ``PRIVACY_SCAN_CELLS`` cells of each column, not only the first rows."""
    frame: pd.DataFrame = intake.frame
    found: dict[str, dict[str, Any]] = {}
    for name in frame.columns:
        column = str(name)
        present = frame[name].dropna()
        sample = present.head(PRIVACY_SCAN_CELLS).map(_text)
        hits = int(sample.map(_personal_value).sum()) if len(sample) else 0
        by_header = guess_personal_column(column)
        if by_header or hits:
            found[column] = {
                "by": "header" if by_header else "values",
                "matches": hits,
                "scanned": int(len(sample)),
            }
    return {"columns": found}


def suite_findings(intake, platform_version_id: str | None = None) -> dict[str, Any]:
    """The Data Workspace's checks with no role and no outcome, on the Intake's table: the same
    ``logos_dataset`` profile and table checks the Survey runs. No seal is decided and no outcome
    is read: the outcome checks are recorded as skipped. With ``platform_version_id`` the table is
    read as a Data Workspace reads that Intake (its source and file name), so the core gives the
    same data version and the Survey finds these checks already kept (``fact_store``)."""
    from logos_data.record import MemoryRecord
    from logos_dataset.study import check

    from management.workspace.data.store import SOURCE_PREFIX

    frame: pd.DataFrame = intake.frame
    if frame.size > SUITE_MAX_CELLS:
        raise TableTooLarge(f"{frame.size} cells")
    unreadable = dict(Counter(str(e["column"]) for e in intake.exceptions))
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / TABLE_NAME
        path.write_bytes(intake.table_bytes())
        source = f"{SOURCE_PREFIX}{platform_version_id}" if platform_version_id else None
        checked = check(
            path, MemoryRecord(), header=True, unreadable=unreadable or None, source=source
        )
    keep = ("check", "kind", "columns", "counts", "statistics", "status", "reason")
    findings = [
        {k: v for k, v in f.model_dump(mode="json").items() if k in keep}
        for f in checked.findings
        if f.kind not in ("clear", "skipped")
    ]
    return {"findings": findings, "recommendation": checked.profile.recommendation.method}


class TableTooLarge(Exception):
    pass


RUNNERS = {"column_stats": column_stats, "privacy": privacy_scan, "suite": suite_findings}


# ---- the worker ---------------------------------------------------------------------------------


#: The tables a profile is kept for: the hash that names each, and which versions have one.
_PROFILED = (
    (DatasetVersion.output_sha256, (DatasetVersion.kind == "intake",)),
    (
        DatasetVersion.package_sha256,
        (
            DatasetVersion.layout == "package",
            DatasetVersion.combine_summary["status"].as_string() == "ok",
        ),
    ),
)


async def enqueue_new_tables(db: AsyncSession, limit: int = 50) -> int:
    """Queue every check of the current version for the Intakes and the packages whose table has
    none yet."""
    queued = 0
    for check in CHECK_ORDER:
        version, params = checker_key(check)
        for table_hash, which in _PROFILED:
            missing = await db.scalars(
                select(table_hash)
                .where(
                    *which,
                    table_hash.is_not(None),
                    ~exists().where(
                        and_(
                            TableCheck.table_sha256 == table_hash,
                            TableCheck.check == check,
                            TableCheck.checker_version == version,
                            TableCheck.params_hash == params,
                            TableCheck.row_scope == "all",
                            TableCheck.role_hash == "",
                        )
                    ),
                )
                .distinct()
                .limit(limit)
            )
            for table in missing:
                db.add(
                    TableCheck(
                        table_sha256=table, check=check, checker_version=version, params_hash=params
                    )
                )
                queued += 1
    # A check that failed because no original file held the table is tried again once the same
    # content is uploaded anew: the new upload brings a file that can be read.
    stale = await db.scalars(
        select(TableCheck).where(
            TableCheck.status == "failed",
            TableCheck.error_kind == "intake_unreadable",
            exists().where(
                and_(
                    DatasetVersion.kind == "intake",
                    DatasetVersion.output_sha256 == TableCheck.table_sha256,
                    DatasetVersion.created_at > TableCheck.started_at,
                )
            ),
        )
    )
    for row in stale:
        row.status, row.error_kind, row.attempts = "queued", None, 0
        queued += 1
    await db.commit()
    return queued


async def _claim(db: AsyncSession) -> TableCheck | None:
    """The next check to run: queued, or left running by a restart; the cheapest first."""
    now = datetime.now(UTC)
    stale = now - STALE_AFTER
    candidates = list(
        await db.scalars(
            select(TableCheck)
            .where(
                (TableCheck.status == "queued")
                | ((TableCheck.status == "running") & (TableCheck.started_at < stale))
            )
            .order_by(TableCheck.created_at)
            .limit(20)
            .with_for_update(skip_locked=True)
        )
    )
    if not candidates:
        return None
    row = min(candidates, key=lambda r: CHECK_ORDER.index(r.check) if r.check in CHECK_ORDER else 9)
    row.status, row.started_at, row.attempts = "running", now, row.attempts + 1
    await db.commit()
    return row


async def _intake_of(db: AsyncSession, store, table_sha256: str):
    """The Intake version and its table built again from any original file that holds it, the
    newest first: the same content uploaded in several projects is one table, and an older file
    may be gone."""
    intakes = await db.scalars(
        select(DatasetVersion)
        .where(DatasetVersion.kind == "intake", DatasetVersion.output_sha256 == table_sha256)
        .order_by(DatasetVersion.created_at.desc())
    )
    for intake in intakes:
        original = await db.get(DatasetVersion, intake.parent_version_id)
        if original is None:
            continue
        try:
            return intake.id, await load_intake(store, original, intake)
        except IntakeBroken:
            continue
    raise IntakeBroken("no original file holding this table can be read")


async def _combined_of(db: AsyncSession, state, package_sha256: str):
    """The newest package version of this hash and its combined table, read as an Intake reads a
    typed file (``None`` when no package has it). The bytes are those a Data run reads, so the
    core gives both the same data version."""
    from management.workspace.data.tables import ParentUnreadable, cached_parent

    version = await db.scalar(
        select(DatasetVersion)
        .where(DatasetVersion.layout == "package", DatasetVersion.package_sha256 == package_sha256)
        .order_by(DatasetVersion.created_at.desc())
        .limit(1)
    )
    if version is None:
        return None
    try:
        table = await cached_parent(state, db, version)
        intake = await asyncio.to_thread(partial(build_intake, table, TABLE_NAME, header=True))
    except (ParentUnreadable, IntakeError) as error:
        raise IntakeBroken("the combined table of this package cannot be read") from error
    return version.id, intake


@dataclass
class _Loaded:
    table: str
    intake: Any
    version_id: str


async def run_once(state) -> int:
    """Queue what is new and run the checks that wait, one at a time; how many ran."""
    ran = 0
    loaded: _Loaded | None = None
    async with state.session_factory() as db:
        await enqueue_new_tables(db)
    while True:
        async with state.session_factory() as db:
            row = await _claim(db)
            if row is None:
                return ran
            row_id, table, check = row.id, row.table_sha256, row.check
            attempts = row.attempts
        status, result, error = "done", None, None
        try:
            if loaded is None or loaded.table != table:
                async with state.session_factory() as db:
                    found = await _combined_of(db, state, table)
                    if found is None:
                        found = await _intake_of(db, state.file_store, table)
                    version_id, intake = found
                    loaded = _Loaded(table, intake, str(version_id))
            # the core checks read the table as a Data Workspace reads this Intake
            extra = (loaded.version_id,) if check == "suite" else ()
            result = await asyncio.to_thread(RUNNERS[check], loaded.intake, *extra)
        except asyncio.CancelledError:
            raise
        except TableTooLarge:
            status, error = "failed", "table_too_large"
        except IntakeBroken:
            status, error = "failed", "intake_unreadable"
        except Exception as exc:  # the message may quote a cell: only its kind is kept
            logger.warning("profile check %s failed: %s", check, type(exc).__name__)
            status, error = "failed", type(exc).__name__[:120]
        if (
            status == "failed"
            and attempts < MAX_ATTEMPTS
            and error
            not in (
                "table_too_large",
                "intake_unreadable",
            )
        ):
            status = "queued"
        async with state.session_factory() as db:
            row = await db.get(TableCheck, row_id)
            if row is not None:
                row.status, row.result, row.error_kind = status, result, error
                row.computed_at = datetime.now(UTC) if status == "done" else None
                await db.commit()
        ran += 1


async def profile_forever(state, every: float = 5.0) -> None:
    while True:
        try:
            await run_once(state)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Table profiling worker failed")
        await asyncio.sleep(every)


# ---- reading a profile --------------------------------------------------------------------------


async def current_checks(db: AsyncSession, table_sha256: str) -> dict[str, TableCheck]:
    """The row of each upload check, at its current version, for a table."""
    rows = await db.scalars(select(TableCheck).where(TableCheck.table_sha256 == table_sha256))
    out: dict[str, TableCheck] = {}
    for row in rows:
        version, params = checker_key(row.check)
        if (row.checker_version, row.params_hash, row.row_scope, row.role_hash) == (
            version, params, "all", "",
        ):  # fmt: skip
            out[row.check] = row
    return out


#: What a personal column keeps when the project masks personal data: counts, never values.
_VALUE_FIELDS = ("top", "numeric", "datetime", "histogram", "codes")


def personal_columns(
    privacy: dict[str, Any] | None, columns: list[str], decided: dict[str, bool]
) -> set[str]:
    """A column somebody decided on follows that decision; any other is personal when its header
    or the scan of its cells says so."""
    detected = set(((privacy or {}).get("columns") or {}).keys())
    return {
        c for c in columns
        if decided.get(c, c in detected or guess_personal_column(c))
    }  # fmt: skip


def table_profile(
    intake: DatasetVersion | CombinedTable,
    checks: dict[str, TableCheck],
    decided: dict[str, bool],
    *,
    masking: bool,
) -> dict[str, Any]:
    """One table's profile as the reader may see it: each check's state, the column statistics
    (without values for personal columns when the project masks them), the personal columns
    and the library findings."""
    states = []
    for check in CHECK_ORDER:
        row = checks.get(check)
        states.append(
            {
                "check": check,
                "status": row.status if row is not None else "queued",
                "error_kind": row.error_kind if row is not None else None,
                "computed_at": row.computed_at.isoformat() if row and row.computed_at else None,
            }
        )
    done = sum(1 for s in states if s["status"] == "done")
    failed = sum(1 for s in states if s["status"] == "failed")
    privacy_row = checks.get("privacy")
    privacy = (
        privacy_row.result if privacy_row is not None and privacy_row.status == "done" else None
    )
    names = [str(c) for c in intake.column_names or []]
    personal = personal_columns(privacy, names, decided)
    stats_row = checks.get("column_stats")
    stats = stats_row.result if stats_row is not None and stats_row.status == "done" else None
    if stats is not None:
        columns = []
        for column in stats.get("columns", []):
            column = {**column, "personal": column["name"] in personal}
            if masking and column["personal"]:
                column = {k: v for k, v in column.items() if k not in _VALUE_FIELDS}
                column["masked"] = True
            columns.append(column)
        stats = {**stats, "columns": columns}
    suite_row = checks.get("suite")
    findings = None
    if suite_row is not None and suite_row.status == "done" and suite_row.result:
        findings = []
        for finding in suite_row.result.get("findings", []):
            if masking and set(finding.get("columns") or []) & personal:
                finding = {k: v for k, v in finding.items() if k != "statistics"}
            findings.append(finding)
    if done == len(states):
        overall = "ready"
    elif done + failed == len(states):
        overall = "partial"
    elif any(s["status"] == "running" for s in states) or done:
        overall = "profiling"
    else:
        overall = "queued"
    return {
        "version_id": str(intake.id),
        "sheet": intake.sheet or None,
        "rows": intake.row_count,
        "column_count": len(names),
        "table_sha256": intake.output_sha256,
        "status": overall,
        "progress": {"done": done, "failed": failed, "total": len(states)},
        "checks": states,
        "stats": stats,
        "personal_columns": sorted(personal),
        "findings": findings,
    }
