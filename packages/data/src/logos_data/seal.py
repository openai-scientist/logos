"""The seal: which rows stay aside for confirmation, decided before any look at the outcome, and
the gate every read of the outcome passes.

Five methods. ``none`` keeps every row for exploration and labels the study exploratory.
``random`` draws the confirmation rows with a seed taken from the raw file's sha256.
``tail_by_order`` keeps the last rows aside, in file order or in the order of a column.
``by_time`` keeps the latest times aside, never splitting one time between the parts.
``by_group`` keeps whole groups aside, so no group has rows on both sides.

One seal per content: the same raw file, the same readable table, or the same rows in another
order (``rows_sha256``) keep the seal first decided for them (``seal_of``), so reading the file
again with its rows shuffled draws no new seal. A random seal over a table whose rows repeat a
unit (``unit_candidates``) leaves rows of one unit on both sides: ``unit_limitation`` says so.

A check that reads the outcome's values asks the gate for rows. With no seal the gate refuses,
unless the Workspace chose to go without one (``allow_unsealed``): it then gives every row and still
writes a ``Look``, whose ``seal`` is ``UNSEALED``, so the study can claim no more than exploration.
With a seal it gives the exploration rows only, after checking their digest against the seal, and
writes a ``Look`` to the study record."""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from logos_data.layers import frame_sha256, rows_sha256
from logos_data.objects import DatasetVersion, Finding, Limitation, Look, Method, Seal
from logos_data.record import StudyRecord

METHODS: tuple[Method, ...] = ("none", "random", "tail_by_order", "by_time", "by_group")
#: The ``seal`` of a ``Look`` taken with no seal decided (the seal was skipped, not yet made).
UNSEALED = "unsealed"
#: The limitation of a random seal over rows that repeat a unit.
UNITS_SPLIT = "random_seal_splits_units"


class SealError(ValueError):
    """The seal cannot be made as asked on this table."""


class NotSealed(PermissionError):
    """The outcome was asked for before any seal decision."""


class SealBroken(PermissionError):
    """The rows the gate would give are not the exploration rows the seal fixed."""


def seed_of(raw_sha256: str) -> int:
    """The seed of a dataset: the first eight hex digits of its raw file's sha256."""
    return int(raw_sha256[:8], 16)


def rows_digest(positions: np.ndarray) -> str:
    return hashlib.sha256(np.sort(np.asarray(positions, dtype=np.int64)).tobytes()).hexdigest()


def _ordering(values: pd.Series, column: str) -> pd.Series:
    """Values that order the rows: numbers, or times read from text."""
    if values.isna().any():
        raise SealError(f"column {column} has empty cells, which have no place in an order")
    if pd.api.types.is_numeric_dtype(values) or pd.api.types.is_datetime64_any_dtype(values):
        return values
    numbers = pd.to_numeric(values, errors="coerce")
    if numbers.notna().all():
        return numbers
    times = pd.to_datetime(values, errors="coerce", format="mixed")
    if times.notna().all():
        return times
    raise SealError(f"column {column} holds values that are neither numbers nor times")


def orderable(values: pd.Series) -> bool:
    """Whether a column can order the rows of a seal: the one condition both the recommendation
    and ``decide`` apply."""
    try:
        _ordering(values, str(values.name))
    except SealError:
        return False
    return True


def _seals_content(seal: Seal, raw: str, tier1: str, rows: str) -> bool:
    return (
        seal.raw_sha256 == raw
        or seal.tier1_sha256 == tier1
        or (bool(seal.rows_sha256) and seal.rows_sha256 == rows)
    )


def seal_of(record: StudyRecord, version: DatasetVersion, frame: pd.DataFrame) -> Seal | None:
    """The seal first decided for this content: the same raw file, readable table or rows."""
    rows = rows_sha256(frame)
    for s in record.items(Seal):
        if _seals_content(s, version.raw_sha256, version.tier1_sha256, rows):  # type: ignore[arg-type]
            return s  # type: ignore[return-value]
    return None


def unit_limitation(
    seal: Seal, findings: list[Finding], version: DatasetVersion
) -> Limitation | None:
    """The limitation of a random seal over rows that repeat a unit: rows of one unit end on both
    sides, so the confirmation part is not independent of the exploration part."""
    units = sorted({f.columns[0] for f in findings if f.kind == "unit_candidate" and f.columns})
    if seal.method != "random" or not units:
        return None
    return Limitation(
        kind=UNITS_SPLIT,
        text=(
            f"a random seal over rows that repeat a unit ({', '.join(units)}): rows of one unit "
            "are on both sides; seal by_group on the unit to confirm"
        ),
        columns=units,
        based_on=[version.id, seal.id],
    )


def same_decision(a: Seal, b: Seal) -> bool:
    """Two seals of one content that keep the same rows aside."""
    keys = ("method", "fraction", "columns", "seed", "exploration_digest")
    return all(getattr(a, k) == getattr(b, k) for k in keys)


def group_codes(frame: pd.DataFrame, columns: list[str]) -> np.ndarray:
    """One code per row for the combination of its values in ``columns`` (an empty cell is a
    value), numbered in sorted order so the codes do not depend on the row order. A text cell is
    read without its edge spaces, as the unit candidates read it: ``12`` and ``12 `` are one
    group, and an empty text is an empty cell."""
    keys = {}
    for name in columns:
        cells = frame[name]
        if pd.api.types.is_string_dtype(cells) or cells.dtype == object:
            text = cells.astype("string").str.strip()
            cells = text.where(text != "")
        keys[name] = cells.astype(str)
    return pd.DataFrame(keys).groupby(columns, sort=True, dropna=False).ngroup().to_numpy()


def confirmation_mask(
    frame: pd.DataFrame, method: Method, fraction: float, seed: int, columns: list[str]
) -> np.ndarray:
    """True for each row kept aside for confirmation."""
    n = len(frame)
    mask = np.zeros(n, dtype=bool)
    if method == "none":
        return mask
    if not 0 < fraction < 1:
        raise SealError("a confirmation part needs a fraction between 0 and 1")
    k = int(round(n * fraction))
    if k < 1 or k >= n:
        raise SealError(f"a fraction of {fraction} of {n} rows leaves an empty part")
    if method in ("by_time", "by_group") and not columns:
        raise SealError(f"{method} needs a column")
    if method in ("tail_by_order", "by_time") and len(columns) > 1:
        raise SealError(f"{method} orders the rows by one column")
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise SealError(f"no column {missing[0]}")
    if method == "random":
        mask[np.random.default_rng(seed).permutation(n)[:k]] = True
    elif method == "tail_by_order":
        if not columns:
            mask[n - k :] = True
        else:
            order = _ordering(frame[columns[0]], columns[0]).to_numpy()
            mask[np.argsort(order, kind="stable")[n - k :]] = True
    elif method == "by_time":
        times = _ordering(frame[columns[0]], columns[0]).to_numpy()
        cut = np.sort(times, kind="stable")[n - k]
        mask = times >= cut
    elif method == "by_group":
        codes = group_codes(frame, columns)
        sizes = np.bincount(codes)
        chosen = np.zeros(len(sizes), dtype=bool)
        held = 0
        for g in np.random.default_rng(seed).permutation(len(sizes)):
            if held >= k:
                break
            chosen[g] = True
            held += int(sizes[g])
        mask = chosen[codes]
    else:
        raise SealError(f"unknown method {method}")
    if mask.all() or not mask.any():
        raise SealError("the split leaves one part empty")
    return mask


def decide(
    frame: pd.DataFrame,
    version: DatasetVersion,
    method: Method,
    fraction: float = 0.0,
    columns: list[str] | None = None,
) -> Seal:
    """The seal of ``method`` over the table of ``version``."""
    if method not in METHODS:
        raise SealError(f"unknown method {method}")
    fraction = 0.0 if method == "none" else fraction
    columns = [] if method in ("none", "random") else list(columns or [])
    seed = seed_of(version.raw_sha256)
    confirm = confirmation_mask(frame, method, fraction, seed, columns)
    positions = np.arange(len(frame))
    return Seal(
        method=method,
        fraction=fraction,
        columns=columns,
        raw_sha256=version.raw_sha256,
        tier1_sha256=version.tier1_sha256,
        rows_sha256=rows_sha256(frame),
        seed=seed,
        rows=len(frame),
        exploration_rows=int((~confirm).sum()),
        confirmation_rows=int(confirm.sum()),
        exploration_digest=rows_digest(positions[~confirm]),
        confirmation_digest=rows_digest(positions[confirm]),
        label="exploratory" if method == "none" else "confirmatory",
        based_on=[version.id],
    )


class SealGate:
    """The only way a check reads the outcome's values."""

    def __init__(
        self,
        frame: pd.DataFrame,
        seal: Seal | None,
        record: StudyRecord,
        *,
        allow_unsealed: bool = False,
    ) -> None:
        self.frame = frame
        self.seal = seal
        self.record = record
        self.allow_unsealed = allow_unsealed

    def exploration(
        self,
        check: str,
        columns: list[str],
        comparisons: int = 1,
        based_on: list[str] | None = None,
    ) -> pd.DataFrame:
        """The exploration rows, after a ``Look`` based on the seal and on ``based_on`` (such as
        the prediction the researcher made before the look) is recorded. A Workspace that goes
        without a seal (``allow_unsealed``) reads every row, and the Look says so."""
        if self.seal is None and self.allow_unsealed:
            positions = np.arange(len(self.frame))
            self.record.append(
                Look(
                    check=check,
                    columns=list(columns),
                    seal=UNSEALED,
                    rows_read=len(positions),
                    rows_digest=rows_digest(positions),
                    comparisons=max(1, comparisons),
                    sequence=self.record.count(Look),
                    based_on=list(based_on or []),
                )
            )
            return self.frame
        if self.seal is None:
            raise NotSealed("no seal decision yet: the outcome cannot be read")
        s = self.seal
        # only the seal the record holds first for this content opens it: one given from
        # elsewhere, or decided again after it, is refused
        recorded = [
            r
            for r in self.record.items(Seal)
            if _seals_content(r, s.raw_sha256, s.tier1_sha256, s.rows_sha256)  # type: ignore[arg-type]
        ]
        if not recorded or recorded[0].id != s.id:
            raise SealError("this seal is not the one the study record holds for this content")
        if frame_sha256(self.frame) != s.tier1_sha256:
            raise SealBroken("the table is not the content the seal was decided on")
        confirm = confirmation_mask(self.frame, s.method, s.fraction, s.seed, s.columns)
        positions = np.flatnonzero(~confirm)
        digest = rows_digest(positions)
        if len(self.frame) != s.rows or digest != s.exploration_digest:
            raise SealBroken("the table's exploration rows are not those of the seal")
        self.record.append(
            Look(
                check=check,
                columns=list(columns),
                seal=s.id,
                rows_read=len(positions),
                rows_digest=digest,
                comparisons=max(1, comparisons),
                sequence=self.record.count(Look),
                based_on=[s.id, *(based_on or [])],
            )
        )
        return self.frame.iloc[positions]
