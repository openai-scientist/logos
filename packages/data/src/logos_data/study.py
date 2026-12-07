"""``check``: one file through the data core, as a library call.

It reads the file into layers 0 and 1, profiles it without its outcome, applies the seal the
researcher states (one per data version: a different one is refused), runs check suite 1.1 and
appends the data version, the columns, the seal, every look, the findings and the constraints to
the study record. Without a seal the checks that read the outcome are recorded as skipped;
``summary`` gives the recommended seal and what was found as text."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from logos_data import suite
from logos_data.findings import CLEAR, SKIPPED
from logos_data.layers import ingest
from logos_data.objects import Constraint, Finding, Look, Seal, Stored
from logos_data.params import SUITE_VERSION, Params
from logos_data.profile import Profile, profile
from logos_data.record import StudyRecord
from logos_data.seal import (
    METHODS,
    SealError,
    SealGate,
    decide,
    same_decision,
    seal_of,
    strata_limitation,
    unit_limitation,
)
from logos_data.suite import _outcome_values


@dataclass
class Checked:
    profile: Profile
    seal: Seal | None
    findings: list[Finding]
    constraints: list[Constraint] = field(default_factory=list)
    looks: int = 0


def parse_seal(text: str) -> tuple[str, float, list[str]]:
    """``method[:fraction[:col,col]]``."""
    method, *rest = text.split(":")
    if method not in METHODS:
        raise SealError(f"unknown seal method {method}; one of {', '.join(METHODS)}")
    fraction = float(rest[0]) if rest and rest[0] else (0.0 if method == "none" else 0.2)
    columns = [c for c in rest[1].split(",") if c] if len(rest) > 1 else []
    return method, fraction, columns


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
    if seal is not None:
        sealed = [*based_on, seal.id]
        if seal.method == "by_group":
            out.append(Constraint(kind="split_by_group", columns=seal.columns, based_on=sealed))
        if seal.method in ("tail_by_order", "by_time"):
            out.append(Constraint(kind="keep_row_order", columns=seal.columns, based_on=sealed))
        if seal.method == "none":
            out.append(Constraint(kind="exploratory_only", based_on=sealed))
        else:
            out.append(Constraint(kind="sealed_part", value=seal.id, based_on=sealed))
    return out


def check(
    path: str | Path,
    record: StudyRecord,
    *,
    outcome: str | None = None,
    positive: str | None = None,
    seal_text: str | None = None,
    source: str | None = None,
    license: str | None = None,
    p: Params | None = None,
    allow_unsealed: bool = False,
) -> Checked:
    """``seal_text`` is ``method[:fraction[:col,col]]``, e.g. ``tail_by_order:0.2``; for
    ``by_group`` and ``by_time`` with no columns, those of the recommendation. With
    ``allow_unsealed`` and no seal, the checks that read the outcome read every row, each read
    recorded as a ``Look`` (the seal is optional, by the Workspace's purpose)."""
    p = p or Params()
    ingested = ingest(path, record, source=source, license=license)
    version = ingested.version
    prof = profile(ingested, outcome, p)
    _append_new(record, prof.columns)
    # one seal per content: the same bytes, the same readable table or the same rows in another
    # order, under any name, source or environment keep the seal first decided for them
    seal = seal_of(record, version, ingested.frame)
    if seal_text is not None:
        method, fraction, columns = parse_seal(seal_text)
        if not columns and method in ("by_group", "by_time"):
            columns = prof.recommendation.columns if prof.recommendation.method == method else []
        # a categorical outcome: the seal keeps its class shares on both sides
        strata = None
        if outcome is not None and outcome in ingested.frame.columns:
            _, numeric = _outcome_values(prof.view, ingested.frame, p.ordinal_max_levels)
            strata = None if numeric else outcome
        asked = decide(ingested.frame, version, method, fraction, columns, strata)  # type: ignore[arg-type]
        if seal is None:
            seal = asked
            _append_new(record, [seal])
        elif not same_decision(seal, asked):
            raise SealError(f"this content is already sealed ({seal.method}, {seal.id})")
        if strata is not None and seal.strata is None and seal.method != "none":
            _append_new(record, [strata_limitation(ingested.frame, seal, strata, version)])
    if seal is not None:
        limited = unit_limitation(seal, prof.findings, version)
        if limited is not None:
            _append_new(record, [limited])
    looks_before = record.count(Look)
    gate = SealGate(ingested.frame, seal, record, allow_unsealed=allow_unsealed)
    findings = suite.run(prof, version, gate, positive=positive, p=p)
    _append_new(record, findings)
    constraints = _constraints(outcome, positive, seal, [version.id])
    _append_new(record, constraints)
    return Checked(prof, seal, findings, constraints, record.count(Look) - looks_before)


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
