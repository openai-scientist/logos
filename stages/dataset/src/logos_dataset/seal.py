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
unit leaves rows of one unit on both sides: ``unit_limitation`` says so, with the numbers.

With a categorical outcome a random or by_group seal is stratified (``strata``): the method runs
within each class of the outcome (for ``by_group``, the class most of a group's rows hold), so the
confirmation part keeps the class shares, within rounding. Only the class of each row is read to
place it; no value leaves. A cut by order or by time is one cut for every row: within each class,
the rarer one's tail would start earlier and the two parts would share periods. When a class has
too few rows to put one on each side, the seal is not stratified and ``strata_limitation`` says so.
No text about the seal names a class or its rows: a class may be held by the sealed part alone.

A check that reads the outcome's values asks the gate for rows. With no seal the gate refuses,
unless the Workspace chose to go without one (``allow_unsealed``): it then gives every row and still
writes a ``Look``, whose ``seal`` is ``UNSEALED``, so the study can claim no more than exploration.
With a seal it gives the exploration rows only, after checking their digest against the seal, and
writes a ``Look`` to the study record."""

from __future__ import annotations

import hashlib
from functools import partial

import numpy as np
import pandas as pd

from logos_data.cells import ids
from logos_data.harmonise import numbers_of
from logos_data.masks import date_formats, parse_dates
from logos_data.objects import (
    Constraint,
    DatasetVersion,
    Finding,
    Limitation,
    Look,
    Method,
    Seal,
)
from logos_data.reads import UNSEALED, roles_of
from logos_data.record import StudyRecord
from logos_dataset.facts import FACTS
from logos_dataset.layers import frame_sha256, rows_sha256

METHODS: tuple[Method, ...] = ("none", "random", "tail_by_order", "by_time", "by_group")
#: The limitation of a seal ordered by dates that can be read in more than one way.
ORDER_UNSURE = "seal_order_unsure"
#: The limitation of a random seal over rows that repeat a unit.
UNITS_SPLIT = "random_seal_splits_units"
#: The kind of the limitation of a seal that is no cut in time, over rows whose time was declared.
SEAL_MIXES_PERIODS = "seal_mixes_periods"
#: The limitation of a seal that could not keep the outcome's class shares.
NOT_STRATIFIED = "seal_not_stratified"
#: The limitation of a seal that keeps aside another share of the rows than asked.
SHARE_OFF = "seal_share_off"
#: The seals that make one cut along the rows.
ORDER_CUTS = ("tail_by_order", "by_time")
#: A date whose own text does not say which number is the day.
_OPEN_ORDER = r"^\s*\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}\b"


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


def _ordering(values: pd.Series, column: str, form: str | None = None) -> pd.Series:
    """Values that order the rows: numbers, or times read from text by the format ``form``."""
    if values.isna().any():
        raise SealError(f"column {column} has empty cells, which have no place in an order")
    if pd.api.types.is_numeric_dtype(values) or pd.api.types.is_datetime64_any_dtype(values):
        return values
    # the first cell tells that a column of words is neither: the others need not be read
    for read in (partial(pd.to_numeric, errors="coerce"),
                 partial(parse_dates, form=form)):  # fmt: skip
        if read(values.iloc[:1]).notna().all():
            made = read(values)
            if made.notna().all():
                return made
    raise SealError(f"column {column} holds values that are neither numbers nor times")


def orders(values: pd.Series, day_first: bool | None = None) -> list[str]:
    """The formats that read every date of a column of text (``date_formats``); none for a column
    of numbers."""
    text = values.dtype == object or pd.api.types.is_string_dtype(values)
    if not text or numbers_of(values).notna().all():
        return []
    return date_formats(values, day_first)


def unsure_dates(values: pd.Series, day_first: bool | None = None) -> str | None:
    """Why the dates of a column cannot be put in order for sure, or None when they can."""
    found = orders(values, day_first)
    if len(found) > 1:
        return f"fit both {' and '.join(found)}"
    text = values.dtype == object or pd.api.types.is_string_dtype(values)
    if text and not found and values.astype("string").str.contains(_OPEN_ORDER).any():
        return "are written in more than one way"
    return None


def order_limitation(
    frame: pd.DataFrame, seal: Seal, day_first: bool | None, version: DatasetVersion
) -> Limitation | None:
    """The limitation of a seal ordered by dates that no one format settles (written in several
    ways, or read either day or month first), or that it read another way than they are."""
    if seal.method not in ORDER_CUTS or not seal.columns:
        return None
    (name,) = seal.columns
    why = unsure_dates(frame[name], day_first)
    if why is None:
        found = orders(frame[name], day_first)
        read = [parse_dates(frame[name], form) for form in (seal.date_format, *found)]
        if not found or read[0].equals(read[1]):
            return None
        why = f"are written {found[0]}"
    return Limitation(
        kind=ORDER_UNSURE,
        text=f"the dates of {name}, which order the seal, {why}; they were read "
        f"{seal.date_format or 'cell by cell, the month first'}, so some rows kept for "
        "confirmation may not be the latest",
        columns=[name],
        based_on=[version.id, seal.id],
    )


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


def version_rows_sha256(version: DatasetVersion, frame: pd.DataFrame) -> str:
    """``rows_sha256`` of ``frame``, the layer 1 of ``version``: once per layer 1 (``FACTS``)."""
    return FACTS.of("rows_sha256", version.tier1_sha256, lambda: rows_sha256(frame))


def seal_of(record: StudyRecord, version: DatasetVersion, frame: pd.DataFrame) -> Seal | None:
    """The seal first decided for this content: the same raw file, readable table or rows;
    ``frame`` is the layer 1 of ``version``."""
    rows = version_rows_sha256(version, frame)
    for s in current_seals(record):
        if _seals_content(s, version.raw_sha256, version.tier1_sha256, rows):
            return s
    return None


def current_seals(record: StudyRecord) -> list[Seal]:
    """The seals of the record in order, but those a later seal replaced (changed before any
    look at the outcome)."""
    seals: list[Seal] = list(record.items(Seal))  # type: ignore[arg-type]
    replaced = {b for s in seals for b in s.based_on}
    return [s for s in seals if s.id not in replaced]


#: The roles of the column dictionary that never name the unit a row belongs to
#: (``dictionary.ROLES``): a unit candidate settled as one of them is no unit.
NOT_A_UNIT = ("outcome", "measure", "time", "weight", "stratum")


def unit_columns(findings: list[Finding], roles: dict[str, str]) -> list[str]:
    """The columns that may still name a unit: each one declared so (role ``unit``), and each
    candidate its values raise until a decision settles it, by a rejection of its finding or by
    its role. A declared unit settles no other: rows named by a visit may repeat a patient."""
    declared = {c for c, role in roles.items() if role == "unit"}
    raised = {
        f.columns[0]
        for f in findings
        if f.kind == "unit_candidate" and f.columns and f.source != "rejected"
    }
    return sorted(declared | {c for c in raised if roles.get(c) not in NOT_A_UNIT})


def units_split(frame: pd.DataFrame, seal: Seal, columns: list[str]) -> dict[str, tuple[int, int]]:
    """Each of ``columns`` with rows of one value on both sides of ``seal``: how many of its values
    are on several rows, and how many are on both sides."""
    aside = seal_mask(frame, seal)
    out = {}
    for c in columns:
        if c in frame.columns and c not in seal.columns:
            both = set(frame.loc[aside, c].dropna()) & set(frame.loc[~aside, c].dropna())
            if both:
                out[c] = (int((frame[c].value_counts() > 1).sum()), len(both))
    return out


def _units_text(split: dict[str, tuple[int, int]], roles: dict[str, str]) -> str:
    def told(columns: list[str]) -> str:
        return "; ".join(
            f"{c}: {split[c][0]} values on several rows, {split[c][1]} of them on both sides"
            for c in columns
        )

    declared = sorted(c for c, role in roles.items() if role == "unit")
    apart = [c for c in split if c not in declared]
    text = []
    if known := [c for c in split if c in declared]:
        text.append(
            "rows of one case are both among the rows set aside and among the others "
            f"({told(known)}), so the rows set aside do not check a result on new cases: set whole "
            "cases aside (by_group)"
        )
    if apart:
        text.append(
            "nobody said whether one value of these names one case, and rows of one value are both "
            f"among the rows set aside and among the others ({told(apart)}): "
            "if one value were one person or thing, its rows would not be independent and the "
            "range around a result would be too narrow. Read what the source document says of "
            "each, then give it the role unit if it names the case, or measure or stratum if it "
            "describes it"
        )
    if declared and apart:
        text.append(
            f"The declared unit ({', '.join(declared)}) does not settle {', '.join(apart)}: "
            "if both name a case, which one must stay independent is the researcher's decision"
        )
    return ". ".join(text)


def unit_limitation(
    seal: Seal, split: dict[str, tuple[int, int]], version: DatasetVersion, roles: dict[str, str]
) -> Limitation | None:
    """The limitation of a seal that leaves rows of one unit on both sides (``units_split``), so
    the confirmation part is not independent of the exploration part. Only a unit someone declared
    lowers the level; one its values raise is told, with what it would mean."""
    if not split:
        return None
    return Limitation(
        kind=UNITS_SPLIT,
        text=_units_text(split, roles),
        columns=list(split),
        based_on=[version.id, seal.id],
    )


def order_declared(record: StudyRecord, version_id: str) -> bool:
    """Whether a person or a source says the rows stand in time order (not the seal's own cut)."""
    return any(
        c.kind == "keep_row_order" and c.value and version_id in c.based_on  # type: ignore[attr-defined]
        for c in record.items(Constraint)
    )


def periods_now(
    limitations: list[Limitation], record: StudyRecord, version_id: str, seal: Seal | None
) -> list[Limitation]:
    """``limitations`` with what a seal that is no cut in time leaves untold, as the declared
    order of the rows and the roles ``time`` stand now. Columns that change along the file
    declare nothing: a file sorted by price changes along it too."""
    out = [x for x in limitations if x.kind != SEAL_MIXES_PERIODS]
    if seal is None or seal.method not in ("random", "by_group"):
        return out
    times = [c for c, role in roles_of(record, version_id).items() if role == "time"]
    if order_declared(record, version_id):
        text = (
            "the rows stand in time order and those set aside come from all of it: rows next to "
            "each other resemble each other, so a result can look better on the rows set aside "
            "than it will on later ones"
        )
    elif seal.method == "random" and times:
        text = (
            f"the rows set aside come from the whole time that {', '.join(times)} covers: they "
            "do not show whether a result still holds later"
        )
    else:
        return out
    return [*out, Limitation(kind=SEAL_MIXES_PERIODS, text=text, based_on=[version_id, seal.id])]


def split_in_use(record: StudyRecord, tier1_sha256: str) -> Seal | None:
    """The split another study of the project keeps of this very table, the first decided
    (``record.in_use``, given by whoever holds the studies): kept here too, the rows stay unseen
    until the first final check of either."""
    others: list[Seal] = getattr(record, "in_use", [])
    return next((s for s in others if s.tier1_sha256 == tier1_sha256), None)


def seal_constraints(seal: Seal, based_on: list[str]) -> list[Constraint]:
    """What a seal asks of the later stages."""
    sealed = [*based_on, seal.id]
    if seal.method == "none":
        return [Constraint(kind="exploratory_only", based_on=sealed)]
    out = [Constraint(kind="sealed_part", value=seal.id, based_on=sealed)]
    if seal.method == "by_group":
        value = {"together": True} if seal.together else None
        out.insert(0, Constraint(kind="split_by_group", columns=seal.columns, value=value,
                                 based_on=sealed))  # fmt: skip
    if seal.method in ORDER_CUTS:
        out.insert(0, Constraint(kind="keep_row_order", columns=seal.columns, based_on=sealed))
    return out


def same_request(a: Seal, b: Seal) -> bool:
    """Two seals asked for in the same words, however the rows were read."""
    return all(
        getattr(a, k) == getattr(b, k)
        for k in ("method", "fraction", "columns", "together", "seed", "strata")
    )


def same_decision(a: Seal, b: Seal) -> bool:
    """Two seals of one content that keep the same rows aside and read them alike."""
    keys = ("method", "fraction", "columns", "together", "seed", "strata", "exploration_digest")
    return all(getattr(a, k) == getattr(b, k) for k in keys)


def group_codes(frame: pd.DataFrame, columns: list[str]) -> np.ndarray:
    """One code per row for the combination of its values in ``columns`` (an empty cell is a
    value: rows nobody can tell apart are kept on one side, though each counts as a unit of its
    own), numbered in sorted order so the codes do not depend on the row order. A cell is read as
    every count of units reads it (``ids``)."""
    named = ids(frame, columns).astype(str)
    return named.groupby(columns, sort=True, dropna=False).ngroup().to_numpy()


def _classes(values: pd.Series) -> np.ndarray:
    """The class of each row as text, an empty cell a class of its own."""
    text = values.astype("string").str.strip()
    return text.fillna("\x00missing").to_numpy(dtype=object)


def confirmation_mask(
    frame: pd.DataFrame,
    method: Method,
    fraction: float,
    seed: int,
    columns: list[str],
    strata: str | None = None,
    form: str | None = None,
    fitted: bool = False,
) -> np.ndarray:
    """True for each row kept aside for confirmation; with ``strata`` (a column of classes), the
    method runs within each class so both parts keep the class shares. ``form``: the format of the
    dates that order the rows (``Seal.date_format``). ``fitted``: ``Seal.fitted``.
    Raises ``SealError`` when a class cannot have a row on each side."""
    if strata is None or method == "none":
        return _plain_mask(frame, method, fraction, seed, columns, form, fitted)
    if strata not in frame.columns:
        raise SealError(f"no column {strata}")
    classes = _classes(frame[strata])
    if method == "by_group":
        # a group stays whole: it goes with the class most of its rows hold
        codes = group_codes(frame, columns)
        modal = pd.Series(classes).groupby(codes).agg(lambda v: v.value_counts().index[0])
        classes = modal.to_numpy()[codes]
    mask = np.zeros(len(frame), dtype=bool)
    for i, level in enumerate(sorted(set(classes))):
        rows = np.flatnonzero(classes == level)
        part = frame.iloc[rows].reset_index(drop=True)
        try:
            mask[rows] = _plain_mask(part, method, fraction, seed + i, columns, form, fitted)
        except SealError as error:
            raise SealError(f"a class of {strata} cannot be split") from error
    return mask


def seal_mask(frame: pd.DataFrame, seal: Seal) -> np.ndarray:
    """The confirmation rows of ``seal`` on ``frame``."""
    return confirmation_mask(
        frame, seal.method, seal.fraction, seal.seed, seal.columns, seal.strata, seal.date_format,
        seal.fitted,
    )  # fmt: skip


def share_limitation(frame: pd.DataFrame, seal: Seal, version: DatasetVersion) -> Limitation | None:
    """The limitation of a by_group seal that whole groups kept from the share asked for (off by
    more than half of it), or that left one group alone on a side."""
    if seal.method != "by_group":
        return None
    kept, codes = seal.confirmation_rows / seal.rows, group_codes(frame, seal.columns)
    aside = seal_mask(frame, seal)
    text = []
    if abs(kept - seal.fraction) > seal.fraction / 2:
        text.append(f"{kept:.0%} of the rows are set aside where {seal.fraction:.0%} was asked, "
                    "as a group is never cut")  # fmt: skip
    for rows, side in ((~aside, "open to explore"), (aside, "set aside")):
        if len(np.unique(codes[rows])) == 1:
            text.append(f"the rows {side} all come from one value of {', '.join(seal.columns)}: "
                        "what they show may hold for it alone")  # fmt: skip
    if not text:
        return None
    return Limitation(
        kind=SHARE_OFF, text="; ".join(text), columns=seal.columns, based_on=[version.id, seal.id]
    )


def strata_limitation(seal: Seal, outcome: str, version: DatasetVersion) -> Limitation:
    """The limitation of a seal that could not keep the outcome's class shares."""
    return Limitation(
        kind=NOT_STRATIFIED,
        text=f"the class shares of {outcome} could not be kept on both sides of the seal",
        columns=[outcome],
        based_on=[version.id, seal.id],
    )


def aside_limitation(
    frame: pd.DataFrame, seal: Seal, column: str, version: DatasetVersion
) -> Limitation | None:
    """The limitation of a seal that kept no share of a class of ``column``, a categorical outcome
    the seal is not stratified by (another outcome than the first): a class with no row on one
    side. None when every class is on both sides, or with no confirmation part."""
    if seal.method == "none":
        return None
    confirm = seal_mask(frame, seal)
    if pd.Series(confirm).groupby(_classes(frame[column])).nunique().eq(2).all():
        return None
    return Limitation(
        kind=NOT_STRATIFIED,
        text=f"the class shares of {column} could not be kept on both sides of the seal",
        columns=[column],
        based_on=[version.id, seal.id],
    )


def _plain_mask(
    frame: pd.DataFrame,
    method: Method,
    fraction: float,
    seed: int,
    columns: list[str],
    form: str | None,
    fitted: bool = False,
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
        which = "unit" if method == "by_group" else "time"
        raise SealError(f"{method} needs a column: name the one that says the {which} of each row")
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
            order = _ordering(frame[columns[0]], columns[0], form).to_numpy()
            mask[np.argsort(order, kind="stable")[n - k :]] = True
    elif method == "by_time":
        times = _ordering(frame[columns[0]], columns[0], form).to_numpy()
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
            if fitted and held + int(sizes[g]) > k:
                continue
            chosen[g] = True
            held += int(sizes[g])
        if fitted and held < k and not chosen.all():  # one more, where that comes nearer
            left = np.flatnonzero(~chosen)
            nearest = left[np.argmin(sizes[left])]
            chosen[nearest] = not held or held + int(sizes[nearest]) - k < k - held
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
    strata: str | None = None,
    day_first: bool | None = None,
    together: bool = False,
) -> Seal:
    """The seal of ``method`` over the table of ``version``, stratified by the classes of
    ``strata`` when the method is no cut by order and every class can have a row on each side
    (``Seal.strata`` says whether). ``day_first``: what the meaning of the ordering column says
    of its dates, when they can be read either way."""
    if method not in METHODS:
        raise SealError(f"unknown method {method}")
    if together and (method != "by_group" or len(columns or []) < 2):
        raise SealError("together says how two or more columns of a by_group seal name one unit")
    fraction = 0.0 if method == "none" else fraction
    columns = [] if method in ("none", "random") else list(columns or [])
    seed = seed_of(version.raw_sha256)
    strata = None if method in ("none", *ORDER_CUTS) else strata
    form, fitted = None, method == "by_group"
    if method in ORDER_CUTS and columns and columns[0] in frame.columns:
        form = next(iter(orders(frame[columns[0]], day_first)), None)
    try:
        confirm = confirmation_mask(frame, method, fraction, seed, columns, strata, form, fitted)
    except SealError:
        if strata is None:
            raise
        strata = None  # a class too small: not stratified, a limitation says so
        confirm = confirmation_mask(frame, method, fraction, seed, columns, fitted=fitted)
    positions = np.arange(len(frame))
    return Seal(
        method=method,
        fraction=fraction,
        columns=columns,
        together=together,
        raw_sha256=version.raw_sha256,
        tier1_sha256=version.tier1_sha256,
        rows_sha256=version_rows_sha256(version, frame),
        seed=seed,
        rows=len(frame),
        exploration_rows=int((~confirm).sum()),
        confirmation_rows=int(confirm.sum()),
        exploration_digest=rows_digest(positions[~confirm]),
        confirmation_digest=rows_digest(positions[confirm]),
        label="exploratory" if method == "none" else "confirmatory",
        strata=strata,
        date_format=form,
        fitted=fitted,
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
        read_already: bool = False,
    ) -> None:
        """``read_already``: the rows were read before this gate, which only records it. Else a
        look that needs no seal takes the ``split_in_use`` before it reads every row."""
        if seal is None and allow_unsealed and not read_already and getattr(record, "in_use", []):
            seal = split_in_use(record, frame_sha256(frame))
            if seal is not None:
                version = next(
                    v for v in reversed(list(record.items(DatasetVersion)))
                    if v.tier1_sha256 == seal.tier1_sha256  # type: ignore[attr-defined]
                )  # fmt: skip
                for item in (seal, *seal_constraints(seal, [version.id])):
                    record.append(item)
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
            for r in current_seals(self.record)
            if _seals_content(r, s.raw_sha256, s.tier1_sha256, s.rows_sha256)
        ]
        if not recorded or recorded[0].id != s.id:
            raise SealError("this seal is not the one the study record holds for this content")
        if frame_sha256(self.frame) != s.tier1_sha256:
            raise SealBroken("the table is not the content the seal was decided on")
        confirm = seal_mask(self.frame, s)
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


# ---- the part of each row of a published version ------------------------------------------------


def _split_groups(frame: pd.DataFrame, part: np.ndarray) -> int:
    """Groups of identical rows that sit on both sides: a copy of a confirmation row in the
    exploration part."""
    hashes = pd.util.hash_pandas_object(frame, index=False).to_numpy()
    rows = pd.DataFrame({"row": hashes, "part": part})
    copies = rows[rows["row"].duplicated(keep=False)]
    if copies.empty:
        return 0
    return int((copies.groupby("row")["part"].nunique() > 1).sum())


def published_part(
    parent: pd.DataFrame,
    seal: Seal,
    recipe: list[dict],
    outcomes: list[str],
    child: pd.DataFrame,
) -> tuple[np.ndarray, dict] | None:
    """The part of each row of ``child`` (True: confirmation), followed from the parent row it
    came from, never computed again on the child: a recipe that drops rows shifts every position
    after them. None when it cannot be followed (the parent is not the content of the seal, a
    step does not keep the parent's row labels, or the recipe does not give ``child`` again):
    a reader then cannot open the confirmation part, and nothing is guessed."""
    from logos_dataset.rebuild import table_bytes, table_from_bytes
    from logos_dataset.steps import apply_recipe

    if seal.method == "none" or frame_sha256(parent) != seal.tier1_sha256:
        return None
    mask = seal_mask(parent, seal)
    if len(parent) != seal.rows or rows_digest(np.flatnonzero(~mask)) != seal.exploration_digest:
        return None
    built = apply_recipe(parent, recipe, outcomes)
    labels = built.index
    if not labels.is_unique or not labels.isin(parent.index).all():
        return None
    if frame_sha256(table_from_bytes(table_bytes(built))) != frame_sha256(child):
        return None
    part = mask[parent.index.get_indexer(labels)]
    return part, {
        "rows": len(part),
        "confirmation_rows": int(part.sum()),
        "exploration_digest": rows_digest(np.flatnonzero(~part)),
        "split_duplicate_groups": _split_groups(child, part),
    }


class PartGate:
    """The only way a reader of a published version opens its rows when the version was sealed:
    the exploration rows, checked against the digest written at publication."""

    def __init__(self, frame: pd.DataFrame, part: np.ndarray | None, recorded: dict | None):
        self.frame = frame
        self.part = part
        self.recorded = recorded

    def exploration(self) -> pd.DataFrame:
        if self.recorded is None or self.part is None:
            raise NotSealed("the version records no part for its rows")
        part = np.asarray(self.part, dtype=bool)
        if len(part) != len(self.frame) or len(self.frame) != self.recorded.get("rows"):
            raise SealBroken("the part does not cover the version's rows")
        positions = np.flatnonzero(~part)
        if rows_digest(positions) != self.recorded.get("exploration_digest"):
            raise SealBroken("the exploration rows are not those recorded at publication")
        return self.frame.iloc[positions]
