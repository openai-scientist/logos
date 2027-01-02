"""The decisions a study owes on what its data shows, read from the record.

A check that finds something settles nothing: someone decides it, with why, and the next stage reads
the decision. ``decisions`` lists them, each raised by something measured or quoted, never by a
threshold of its own:

- ``timing``: a document says when a column is written down. It is known before the outcome, or not.
- ``class_metric``: the outcome is a class. How to score it, and against which baseline, is settled
  with the shares measured on the exploration rows.

A code among the values or repeated rows are findings like the others: classified with them, and
treated by the steps the researcher approves; what is left is a limitation of the version.

Each is ``open`` or ``decided``. An open one is work for its phase and a limitation of a version
published without it, never an error of integrity."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from logos_data.objects import (
    DocumentExtract,
    Finding,
    Limitation,
    Step,
    Verification,
)
from logos_data.statements import IN_WORDS
from logos_dataset.cleaning import CLASS_METRIC, Cleaning, CleaningError
from logos_dataset.findings import CODE_KINDS
from logos_dataset.rebuild import recipe_sha256
from logos_dataset.steps import cell_key, flag_columns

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
        guessed = answer is None or (answer.value is None and answer.status == "assumed")
        how = None if guessed else IN_WORDS[answer.value]
        reason = "" if answer is None else answer.words
        out.append(_entry("timing", "understand", how, reason=reason, columns=[column]))
    return out


#: The steps that take named values out of a column: what they take is read from their parameters.
RECODING = ("to_missing", "flag_value", "map_values")


def _taken(step: Step, codes: set[str]) -> set[str]:
    """Those of ``codes`` a recoding step takes out of its columns, named or beyond its bounds: a
    value mapped to itself stays, and so does one emptied only ``where`` another column says."""
    if step.params.get("where"):
        return set()
    if step.kind == "map_values":
        pairs = (step.params.get("mapping") or {}).items()
        return codes & {_written(k) for k, v in pairs if _written(k) != _written(v)}
    values = step.params.get("values") or [step.params.get("value")]
    named = {_written(v) for v in values if v is not None}
    low, high = step.params.get("below"), step.params.get("above")
    return {
        c for c in codes
        if c in named
        or (low is not None and _number(c) < low)
        or (high is not None and _number(c) > high)
    }  # fmt: skip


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
        codes = {_written(v) for v in values if v is not None}  # as the cells write them
        on = [s for s in approved if s.kind in RECODING and finding.columns[0] in s.columns]
        takes = [s for s in on if _taken(s, codes)]
        if codes and codes <= {v for s in takes for v in _taken(s, codes)}:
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


def still_present(cleaning: Cleaning) -> set[str]:
    """The findings the latest verification of the recipe as it is now still counts on the clean
    table, whatever step names them; empty before one ran on it."""
    now = recipe_sha256(cleaning.recipe())
    current = {v.id for v in cleaning.versions() if v.recipe_sha256 == now}
    ran = [v for v in cleaning.record.items(Verification) if v.clean_version in current]  # type: ignore[attr-defined]
    held = {c["name"]: c for c in ran[-1].conditions} if ran else {}  # type: ignore[attr-defined]
    return {i for i, n in (held.get("findings", {}).get("rechecked") or {}).items() if n}


def same_code(finding: Finding, findings: Iterable[Finding]) -> Finding | None:
    """The code whose rows are the pile ``finding`` (``floor_ceiling``) reports: a code on the same
    column, held by exactly as many rows. One fact told by two checks: what decides the code
    decides the pile."""
    if finding.kind != "floor_ceiling" or not finding.columns:
        return None
    piled = finding.counts.get("n_at_end")
    for f in findings:
        if (
            f.kind == "end_code"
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


def _written(value: Any) -> str:
    """A value as the cells a step compares hold it: 999 for 999.0."""
    return str(cell_key(value))


def _number(text: str) -> float:
    try:
        return float(text)
    except ValueError:
        return float("nan")  # beyond no bound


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
    rarest = min(profile.statistics["shares"].items(), key=lambda item: item[1])
    return cleaning.add_limitation(
        CLASS_METRIC,
        f"score {profile.columns[0]} with {metric.strip()}, against {baseline.strip()}: "
        f"{reason.strip()}; its rarest class, {rarest[0]}, is {rarest[1]:.1%} of the "
        f"{profile.counts.get('n_rows', 0)} rows read",
        profile.columns[:1],
        about=profile.id,
    )


def decisions(cleaning: Cleaning) -> list[dict[str, Any]]:
    """Every decision the data calls for, with its state and why."""
    return [
        *_timing(cleaning),
        *_class_metric(cleaning),
    ]
