"""``check``: one file through the data core, as a library call.

It reads the file into layers 0 and 1, profiles it without its outcome, applies the seal the
researcher states (one per data version: a different one is refused), runs check suite 1.1 and
appends the data version, the columns, the seal, every look, the findings and the constraints to
the study record. Without a seal the checks that read the outcome are recorded as skipped;
``summary`` gives the recommended seal and what was found as text.

The profile and the suite read the roles of the columns (``dictionary.roles_of``), so a change of
a role runs them again (``recheck``): what the old roles made and the new ones do not give again
is returned as stale, for the Workspace to mark so."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from logos_data.objects import Constraint, Finding, Look, Seal, Stored
from logos_data.params import SUITE_VERSION, Params
from logos_data.reads import date_orders_of
from logos_data.record import StudyRecord
from logos_dataset import suite
from logos_dataset.cleaning import Cleaning, declared_outcomes
from logos_dataset.dictionary import roles_of
from logos_dataset.findings import CLEAR, SKIPPED
from logos_dataset.layers import Ingested, ingest
from logos_dataset.profile import Profile, profile, view_of
from logos_dataset.seal import (
    METHODS,
    ORDER_CUTS,
    SealError,
    SealGate,
    aside_limitation,
    decide,
    order_limitation,
    same_decision,
    same_request,
    seal_constraints,
    seal_of,
    split_in_use,
    strata_limitation,
    unit_columns,
    unit_limitation,
    units_split,
)
from logos_dataset.suite import number_outcome


@dataclass
class Checked:
    profile: Profile
    seal: Seal | None
    findings: list[Finding]
    constraints: list[Constraint] = field(default_factory=list)
    looks: int = 0


@dataclass
class Rechecked:
    """The profile and the findings of the roles now, and the findings of the roles before that
    this run did not give again (``stale``: their latest versions' ids)."""

    profile: Profile
    findings: list[Finding]
    stale: list[str]


#: A split as the caller already holds it: method, fraction, columns, ``Seal.together``.
SealSpec = tuple[str, float, list[str], bool]


def parse_seal(text: str) -> SealSpec:
    """``method[:fraction[:col,col[:together]]]`` (``Seal.together``)."""
    method, *rest = text.split(":")
    if method not in METHODS:
        raise SealError(f"unknown seal method {method}; one of {', '.join(METHODS)}")
    fraction = float(rest[0]) if rest and rest[0] else (0.0 if method == "none" else 0.2)
    columns = [c for c in rest[1].split(",") if c] if len(rest) > 1 else []
    return method, fraction, columns, rest[2:3] == ["together"]


def _append_new(record: StudyRecord, items: Sequence[Stored]) -> None:
    known = {item.id for item in record.items()}
    for item in items:
        if item.id not in known:
            record.append(item)
            known.add(item.id)


def _constraints(
    outcome: str | None, positive: str | None, seal: Seal | None, based_on: list[str]
) -> list[Constraint]:
    out: list[Constraint] = []
    if outcome is not None:
        out.append(Constraint(kind="outcome", columns=[outcome], based_on=based_on))
    if positive is not None and outcome is not None:
        out.append(
            Constraint(kind="positive_class", columns=[outcome], value=positive, based_on=based_on)
        )
    return out + (seal_constraints(seal, based_on) if seal is not None else [])


def check(
    path: str | Path,
    record: StudyRecord,
    *,
    outcome: str | None = None,
    positive: str | None = None,
    seal_text: str | SealSpec | None = None,
    source: str | None = None,
    license: str | None = None,
    p: Params | None = None,
    allow_unsealed: bool = False,
    header: bool | None = None,
    roles: dict[str, str] | None = None,
    unreadable: Mapping[str, Any] | None = None,
) -> Checked:
    """``seal_text`` accepts a structured split or ``method[:fraction[:col,col]]``; for
    ``by_group`` and ``by_time`` with no columns, the declared ones, else it is refused. With
    ``allow_unsealed`` and no seal, the checks that read the outcome read every row, each read
    recorded as a ``Look`` (the seal is optional, by the Workspace's purpose). ``header``: whether
    a text file's first row names its columns (None guesses). ``roles``: the role of each column;
    by default those the record holds for the data version (``dictionary.roles_of``).
    ``unreadable``: the cells of each column an earlier read left empty (``layers.ingest``)."""
    p = p or Params()
    ingested = ingest(
        path, record, source=source, license=license, header=header, unreadable=unreadable
    )
    return _checked(
        ingested,
        record,
        outcome=outcome,
        positive=positive,
        seal_text=seal_text,
        p=p,
        allow_unsealed=allow_unsealed,
        roles=roles,
    )


def _checked(
    ingested: Ingested,
    record: StudyRecord,
    *,
    outcome: str | None,
    positive: str | None,
    seal_text: str | SealSpec | None,
    p: Params,
    allow_unsealed: bool,
    roles: dict[str, str] | None,
) -> Checked:
    version = ingested.version
    roles = roles_of(record, version.id) if roles is None else roles
    # every column declared an outcome of this data version is set aside, the outcome first
    protected = [
        o
        for o in dict.fromkeys([outcome, *declared_outcomes(record, version.id)])
        if o is not None and o in ingested.frame.columns
    ]
    day_first = date_orders_of(record, version.id)
    prof = profile(ingested, protected, p, roles, day_first)
    _append_new(record, prof.columns)
    # one seal per content: the same bytes, the same readable table or the same rows in another
    # order, under any name, source or environment keep the seal first decided for them
    seal = seal_of(record, version, ingested.frame)
    if seal_text is not None:
        spec = parse_seal(seal_text) if isinstance(seal_text, str) else seal_text
        method, fraction, columns, together = spec
        if not columns and method in ("by_group", "by_time"):
            columns = prof.recommendation.columns if prof.recommendation.method == method else []
        # a categorical outcome: the seal keeps its class shares on both sides, but for a cut by
        # order, which is one cut for every row
        strata = None
        by_order = (method if seal is None else seal.method) in ORDER_CUTS
        if outcome is not None and outcome in ingested.frame.columns and not by_order:
            strata = None if number_outcome(prof.view.typed[outcome]) else outcome
        asked = decide(ingested.frame, version, method, fraction, columns, strata,
                       day_first=day_first.get(columns[0]) if columns else None,
                       together=together)  # type: ignore[arg-type]  # fmt: skip
        held = split_in_use(record, version.tier1_sha256)
        if held and (held.method, held.fraction, held.columns, held.together) == (
            method, fraction, columns, asked.together
        ):
            asked = held  # the same rows, whatever outcome its class shares were kept of
        if seal is None:
            seal = asked
            _append_new(record, [seal])
        elif not same_decision(seal, asked):
            # the strategy changes only while nothing has read the outcome on its rows
            looked = any(k.seal == seal.id for k in record.items(Look))  # type: ignore[attr-defined]
            if looked and not same_request(seal, asked):
                whose = "this content is already sealed"
                if held and held.id == seal.id:
                    whose = ("another study of this project already keeps these rows aside; this "
                             "one uses the same")  # fmt: skip
                raise SealError(
                    f"{whose} ({seal.method}, {seal.id}) and the outcome was read on its rows: "
                    "the seal is kept"
                )
            if not looked:
                seal = Seal(
                    **{**asked.model_dump(exclude={"id"}), "based_on": [*asked.based_on, seal.id]}
                )
                _append_new(record, [seal])
        if strata is not None and seal.strata is None and seal.method != "none":
            _append_new(record, [strata_limitation(seal, strata, version)])
        unsure = order_limitation(
            ingested.frame, seal, day_first.get(seal.columns[0]) if seal.columns else None, version
        )
        if unsure is not None:
            _append_new(record, [unsure])
        # another outcome of classes: the seal keeps its class shares only by chance
        for other in protected[seal.strata in (None, outcome) :]:
            aside = view_of(ingested, other, p.max_levels)
            if number_outcome(aside.typed[other]):
                continue
            limited = aside_limitation(ingested.frame, seal, other, version)
            if limited is not None:
                _append_new(record, [limited])
    looks_before = record.count(Look)
    gate = SealGate(ingested.frame, seal, record,
                    allow_unsealed=allow_unsealed, read_already=not protected)  # fmt: skip
    seal = gate.seal
    if seal is not None:
        split = units_split(ingested.frame, seal, unit_columns(prof.findings, roles))
        limited = unit_limitation(seal, split, version, roles)
        if limited is not None:
            _append_new(record, [limited])
    findings = suite.run(prof, version, gate, positive=positive, p=p)
    _append_new(record, findings)
    # one already declared stands: sealing later does not say it again
    said = _positive(record, version.id) is not None
    constraints = _constraints(outcome, None if said else positive, seal, [version.id])
    _append_new(record, constraints)
    return Checked(prof, seal, findings, constraints, record.count(Look) - looks_before)


def _positive(record: StudyRecord, version_id: str) -> str | None:
    for c in record.items(Constraint):
        if c.kind == "positive_class" and version_id in c.based_on:  # type: ignore[attr-defined]
            return c.value  # type: ignore[attr-defined]
    return None


def recheck(cleaning: Cleaning, *, allow_unsealed: bool = False) -> Rechecked:
    """The profile and the suite run again on the data version with the roles the record holds
    now (after ``dictionary.confirm_role``), its seal and its outcome as they stand. ``stale``: the
    library findings of the version, in their latest versions, that this run did not give again;
    the Workspace marks them stale, as it does what old thresholds made."""
    record, version = cleaning.record, cleaning.version
    before = [f for f in cleaning.findings() if f.source == "library"]
    prof = profile(
        cleaning.ingested,
        cleaning.protected,
        cleaning.p,
        roles_of(record, version.id),
        date_orders_of(record, version.id),
    )
    _append_new(record, prof.columns)
    gate = SealGate(cleaning.frame, cleaning.seal, record, allow_unsealed=allow_unsealed)
    positive = cleaning.positive_raw()  # the suite reads the table as uploaded
    findings = suite.run(prof, version, gate, positive=positive, p=cleaning.p)
    _append_new(record, findings)
    made = {f.id for f in findings}
    stale = [f.id for f in before if f.id not in made and not made & set(f.based_on)]
    return Rechecked(prof, findings, stale)


def _short(value: object) -> str:
    text = str(value)
    return text if len(text) <= 40 else text[:37] + "..."


def summary(checked: Checked) -> str:
    prof = checked.profile
    view = prof.view
    lines = [
        f"rows {len(view.raw)} x columns {view.raw.shape[1]}; suite {SUITE_VERSION}",
        "roles: " + ", ".join(f"{r} {n}" for r, n in sorted(Counter(view.roles.values()).items())),
    ]
    rec = prof.recommendation
    lines.append(
        f"recommended seal: {rec.method} {rec.fraction} {rec.columns or ''} ({rec.reason})"
    )
    if checked.seal is None:
        lines.append("seal: none decided; the outcome was not read")
    else:
        s = checked.seal
        lines.append(
            f"seal: {s.method} {s.fraction} {s.columns or ''} -> exploration {s.exploration_rows}, "
            f"confirmation {s.confirmation_rows} ({s.label}); looks this run: {checked.looks}"
        )
    hits = [f for f in checked.findings if f.kind not in (SKIPPED, CLEAR)]
    clear = sum(1 for f in checked.findings if f.kind == CLEAR)
    gaps = [f for f in checked.findings if f.kind == SKIPPED]
    lines.append(f"findings {len(hits)}, read and clear {clear}, skipped {len(gaps)}")
    for f in hits:
        numbers = {**f.counts, **{k: v for k, v in f.statistics.items() if k != "skipped"}}
        shown = ", ".join(f"{k}={_short(v)}" for k, v in numbers.items())
        lines.append(f"  [{f.check}] {f.kind} {_short(', '.join(f.columns))}: {shown}")
    for f in gaps:
        lines.append(f"  [{f.check}] skipped {_short(', '.join(f.columns))}: {f.statistics}")
    for c in checked.constraints:
        lines.append(
            f"  constraint {c.kind} {c.columns or ''} {'' if c.value is None else c.value}"
        )
    return "\n".join(lines)
