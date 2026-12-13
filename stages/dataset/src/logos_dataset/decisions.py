"""The decisions a study owes on what its data shows, read from the record.

A check that finds something settles nothing: someone decides it, with why, and the next stage reads
the decision. ``decisions`` lists them, each raised by something measured or quoted, never by a
threshold of its own:

- ``row_order``: columns drift along the file, or the rows were declared to be in time order.
  The seal keeps the order, or another seal was chosen knowing it (``seal_mixes_periods``).
- ``timing``: a document says when a column is written down. It is known before the outcome, or not.
- ``code``: a code or a word for a missing value among a column's values. Approved steps take that
  very value out, or the value is kept with why. A recoding that names the finding and takes another
  value decides nothing.
- ``duplicates``: rows repeat. An approved step drops them, or they are judged real or kept, with
  why.
- ``class_metric``: the outcome is a class. How to score it, and against which baseline, is settled
  with the shares measured on the exploration rows.

A verification of the recipe as it is now has the last word on a step: a finding it still counts on
the clean table is not decided by the step that says it treats it.

Each is ``open`` or ``decided``. An open one is work for its phase and a limitation of a version
published without it, never an error of integrity."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from logos_data.objects import (
    Constraint,
    DocumentExtract,
    Finding,
    Limitation,
    Step,
    Verification,
)
from logos_data.reads import lineage
from logos_dataset.cleaning import KEPT_AS_IS, Cleaning, CleaningError
from logos_dataset.dictionary import SEAL_MIXES_PERIODS
from logos_dataset.findings import CODE_KINDS
from logos_dataset.rebuild import recipe_sha256
from logos_dataset.seal import ORDER_CUTS
from logos_dataset.steps import flag_columns

#: The limitation that says how a class outcome is to be scored, and against what.
CLASS_METRIC = "class_outcome_metric"
DUPLICATES = "exact_duplicates"


def _entry(
    key: str,
    phase: str,
    how: str | None,
    *,
    reason: str = "",
    columns: list[str] | None = None,
    findings: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "key": key,
        "phase": phase,
        "state": "open" if how is None else "decided",
        "columns": list(columns or []),
        "findings": list(findings or []),
        "how": how or "",
        "reason": reason,
    }


def drifting(cleaning: Cleaning) -> list[str]:
    """The columns measured to change along the file, in the order of the findings."""
    return [
        f.columns[0]
        for f in cleaning.findings()
        if f.kind == "drift" and f.source != "rejected" and f.columns
    ]


def _row_order(cleaning: Cleaning) -> list[dict[str, Any]]:
    drift = drifting(cleaning)
    declared = any(
        c.kind == "keep_row_order" and cleaning.version.id in c.based_on  # type: ignore[attr-defined]
        for c in cleaning.record.items(Constraint)
    )
    seal = cleaning.seal
    if not (drift or declared) or (seal is None and cleaning.outcome is None):
        return []
    if seal is None:
        return [_entry("row_order", "intake", None, columns=drift)]
    if seal.method in (*ORDER_CUTS, "none"):
        return [_entry("row_order", "intake", f"seal {seal.method}", columns=drift)]
    known = [x for x in cleaning.limitations() if x.kind == SEAL_MIXES_PERIODS]
    if not known:
        return [_entry("row_order", "intake", None, columns=drift)]
    how = f"seal {seal.method}, knowing the order"
    return [_entry("row_order", "intake", how, reason=known[-1].text, columns=drift)]


def _timing(cleaning: Cleaning) -> list[dict[str, Any]]:
    from logos_dataset.handoff import answers

    if cleaning.outcome is None:
        return []
    said = {
        c
        for x in cleaning.record.items(DocumentExtract)
        if x.kind == "timing"  # type: ignore[attr-defined]
        for c in x.columns  # type: ignore[attr-defined]
    }
    given = answers(cleaning)
    out = []
    for column in cleaning.frame.columns:
        if column not in said or column in cleaning.protected:
            continue
        answer = given.get(column)
        how = None
        if answer is not None:
            how = "known before the outcome" if answer.known_before else "known only after it"
        reason = "" if answer is None else answer.reason
        out.append(_entry("timing", "understand", how, reason=reason, columns=[column]))
    return out


#: The steps that take named values out of a column: what they take is read from their parameters.
RECODING = ("to_missing", "flag_value", "map_values")


def _taken(step: Step) -> set[str]:
    """The values a recoding step takes out of its columns: a value mapped to itself stays."""
    if step.kind == "map_values":
        pairs = (step.params.get("mapping") or {}).items()
        return {_plain(k) for k, v in pairs if _plain(k) != _plain(v)}
    values = step.params.get("values") or [step.params.get("value")]
    return {_plain(v) for v in values if v is not None}


def treating(finding: Finding, ids: set[str], approved: Iterable[Step]) -> Step | None:
    """The approved step that treats ``finding`` (``ids``: its versions), None when none does. A
    code is treated once recodings of its column took all its values out, together; repeated rows,
    once a step drops them on no column beyond those compared. Another kind of step (code, a cast)
    treats what it names."""
    approved = list(approved)
    named = [s for s in approved if ids & set(s.findings)]
    if finding.kind in CODE_KINDS:
        words = finding.statistics.get("words")
        values = words if words is not None else [finding.statistics.get("value")]
        codes = {_plain(v) for v in values if v is not None}
        on = [s for s in approved if s.kind in RECODING and finding.columns[0] in s.columns]
        takes = [s for s in on if _taken(s) & codes]
        if codes and codes <= {v for s in takes for v in _taken(s)}:
            return takes[-1]
        # a recoding that names the finding and takes another value treats nothing
        return next((s for s in named if s.kind not in RECODING or not codes), None)
    if finding.kind == DUPLICATES:
        compared = set(finding.columns)
        for s in approved:
            if s.kind == "drop_duplicates" and set(_own(s.columns)) <= compared:
                return s
        return next((s for s in named if s.kind != "drop_duplicates"), None)
    return named[0] if named else None


def same_code(finding: Finding, findings: Iterable[Finding]) -> Finding | None:
    """The code whose rows are the pile ``finding`` (``floor_ceiling``) reports: a code on the same
    column, held by exactly as many rows. One fact told by two checks: what decides the code
    decides the pile."""
    if finding.kind != "floor_ceiling" or not finding.columns:
        return None
    piled = finding.counts.get("n_at_end")
    for f in findings:
        if (
            f.kind in ("end_code", "zero_at_end")
            and f.columns[:1] == finding.columns[:1]
            and piled
            and f.counts.get("n_rows") == piled
            and f.source != "rejected"
        ):
            return f
    return None


def _own(columns: list[str]) -> list[str]:
    """``columns`` without the flags ``to_missing`` wrote beside them: a flag follows its cell."""
    flags = flag_columns(columns)
    return [c for c in columns if c not in flags]


def still_present(cleaning: Cleaning) -> set[str]:
    """The findings the latest verification of the recipe as it is now still counts on the clean
    table; empty before one ran on it."""
    now = recipe_sha256(cleaning.recipe())
    current = {v.id for v in cleaning.versions() if v.recipe_sha256 == now}
    ran = [v for v in cleaning.record.items(Verification) if v.clean_version in current]  # type: ignore[attr-defined]
    held = {c["name"]: c for c in ran[-1].conditions} if ran else {}  # type: ignore[attr-defined]
    return {i for i, n in (held.get("findings", {}).get("rechecked") or {}).items() if n}


def _plain(value: Any) -> str:
    """A value as the same text whether it was written 999, 999.0 or "999"."""
    try:
        return f"{float(value):g}"
    except (TypeError, ValueError):
        return str(value).strip().lower()


def waiting(cleaning: Cleaning) -> list[dict[str, Any]]:
    """The decisions on the codes among the values and on the repeated rows."""
    every = list(cleaning.record.items(Finding))
    approved = [s for s in cleaning.steps() if s.state == "approved"]
    keeps = [x for x in cleaning.limitations() if x.kind == KEPT_AS_IS]
    # a keep made before it named its finding holds for its column
    unnamed = {c for x in keeps if len(x.based_on) == 1 for c in x.columns}
    present = still_present(cleaning)
    out = []
    for f in cleaning.findings():
        if f.kind not in (*CODE_KINDS, DUPLICATES) or f.source == "rejected" or not f.columns:
            continue
        ids = lineage(f, every)
        code = f.kind in CODE_KINDS
        how, reason = None, ""
        kept = next((x for x in reversed(keeps) if ids & set(x.based_on)), None)
        step = None if ids & present else treating(f, ids, approved)
        if step is not None:
            why = step.params.get("reason")
            how = step.kind + (f" as {why}" if step.kind == "to_missing" and why else "")
            reason = step.reason
        elif kept is not None:
            how, reason = "kept as it is", kept.text
        elif code and f.columns[0] in unnamed:
            how = "kept as it is"
        elif not code and f.status == "signal" and f.reason:
            # judged real, with why: the repeated rows are cases of their own
            how, reason = "judged real", f.reason
        out.append(
            _entry(
                "code" if code else "duplicates", "treat", how, reason=reason,
                columns=f.columns[:1] if code else f.columns, findings=[f.id],
            )
        )  # fmt: skip
    return out


def class_profile(cleaning: Cleaning) -> Finding | None:
    """The latest measure of the outcome's classes, when the outcome is a class."""
    found = [
        f for f in cleaning.findings()
        if f.kind == "outcome_profile" and f.statistics.get("shares")
    ]  # fmt: skip
    return found[-1] if found else None


def _class_metric(cleaning: Cleaning) -> list[dict[str, Any]]:
    profile = class_profile(cleaning)
    if profile is None:
        return []
    # settled on these very shares: classes measured otherwise since ask again
    shares = {
        f.id: f.statistics.get("shares")
        for f in cleaning.record.items(Finding)
        if f.kind == "outcome_profile"  # type: ignore[attr-defined]
    }
    settled = [
        x
        for x in cleaning.limitations()
        if x.kind == CLASS_METRIC
        and any(shares.get(i) == profile.statistics["shares"] for i in x.based_on)
    ]
    how, reason = (None, "") if not settled else ("settled", settled[-1].text)
    return [
        _entry("class_metric", "explore", how, reason=reason, columns=profile.columns[:1],
               findings=[profile.id])
    ]  # fmt: skip


def settle_metric(
    cleaning: Cleaning, metric: str, baseline: str, reason: str, by: str
) -> Limitation:
    """How a class outcome is to be scored and against which baseline, with the shares the
    exploration rows gave: a limit on every result reported another way."""
    profile = class_profile(cleaning)
    if profile is None:
        raise CleaningError("the outcome has no classes measured: there is nothing to score")
    if not (metric.strip() and baseline.strip() and reason.strip()):
        raise CleaningError("settling the score needs the metric, the baseline and the reason")
    rarest = min(profile.statistics["shares"].items(), key=lambda item: item[1])
    return cleaning.add_limitation(
        CLASS_METRIC,
        f"score {profile.columns[0]} with {metric.strip()}, against {baseline.strip()} ({by}): "
        f"{reason.strip()}; its rarest class, {rarest[0]}, is {rarest[1]:.1%} of the "
        f"{profile.counts.get('n_rows', 0)} rows read",
        profile.columns[:1],
        about=profile.id,
    )


def decisions(cleaning: Cleaning) -> list[dict[str, Any]]:
    """Every decision the data calls for, with its state and why."""
    return [
        *_row_order(cleaning),
        *_timing(cleaning),
        *waiting(cleaning),
        *_class_metric(cleaning),
    ]
