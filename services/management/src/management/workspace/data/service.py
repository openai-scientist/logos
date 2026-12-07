"""The operations of a data Workspace on its core record. Each runs synchronously (in a thread,
from ``jobs``) and returns what a route or a tool sends: counts, summaries, findings and specs,
never a row of data."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

from logos_data.cleaning import Cleaning, CleaningError
from logos_data.explore import Exploration, shown
from logos_data.multiverse import multiverse as run_multiverse
from logos_data.objects import CleanVersion, Constraint, DatasetVersion, Stored
from logos_data.study import check
from logos_data.verify import verify as verify_version

from management.workspace.data.store import SOURCE_PREFIX, WorkspaceRecord, core_id


def dump(item: Stored | None) -> dict[str, Any] | None:
    if item is None:
        return None
    return {"type": type(item).__name__, **item.model_dump(mode="json")}


def latest(record: WorkspaceRecord) -> DatasetVersion:
    versions = list(record.items(DatasetVersion))
    if not versions:
        raise CleaningError("no data version yet: run the checks on a dataset version first")
    return versions[-1]  # type: ignore[return-value]


def cleaning(record: WorkspaceRecord) -> Cleaning:
    return Cleaning(record, latest(record))


def _check(
    record: WorkspaceRecord,
    data: bytes,
    file_name: str,
    source: str,
    *,
    outcome: str | None,
    positive: str | None,
    seal_text: str | None,
) -> dict[str, Any]:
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
        )
    rec = checked.profile.recommendation
    found = [f for f in checked.findings if f.kind not in ("clear", "skipped")]
    return {
        "dataset_version": latest(record).id,
        "findings": len(found),
        "skipped": sum(1 for f in checked.findings if f.kind == "skipped"),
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
) -> dict[str, Any]:
    """Layers 0 and 1, the profile and the suite of a platform dataset version."""
    source = f"{SOURCE_PREFIX}{platform_version_id}"
    return _check(
        record, data, file_name, source, outcome=outcome, positive=positive, seal_text=None
    )


def seal(
    record: WorkspaceRecord, method: str, fraction: float | None, columns: list[str]
) -> dict[str, Any]:
    """Seal the latest data version and run the suite again, its outcome checks now on the
    exploration rows."""
    version = latest(record)
    outcome = positive = None
    for c in record.items(Constraint):
        if version.id in c.based_on and c.kind == "outcome":  # type: ignore[attr-defined]
            outcome = c.columns[0]  # type: ignore[attr-defined]
        if version.id in c.based_on and c.kind == "positive_class":  # type: ignore[attr-defined]
            positive = c.value  # type: ignore[attr-defined]
    text = method
    if fraction is not None or columns:
        text += f":{'' if fraction is None else fraction}"
    if columns:
        text += ":" + ",".join(columns)
    return _check(
        record,
        record.raw(version.raw_sha256),
        str(version.reader_options["file_name"]),
        version.source,
        outcome=outcome,
        positive=positive,
        seal_text=text,
    )


def findings(record: WorkspaceRecord) -> list[dict[str, Any]]:
    return [dump(f) for f in cleaning(record).findings()]  # type: ignore[misc]


def classify(
    record: WorkspaceRecord, finding_id: str, status: str, reason: str, by: str
) -> dict[str, Any]:
    return dump(cleaning(record).classify(core_id(finding_id), status, reason, by))  # type: ignore[arg-type,return-value]


def steps(record: WorkspaceRecord) -> list[dict[str, Any]]:
    return [dump(s) for s in cleaning(record).steps()]  # type: ignore[misc]


def propose(record: WorkspaceRecord, by: str, **asked: Any) -> dict[str, Any]:
    asked["findings"] = [core_id(f) for f in asked.get("findings") or []]
    if asked.get("replaces"):
        asked["replaces"] = core_id(asked["replaces"])
    return dump(cleaning(record).propose(by=by, **asked))  # type: ignore[return-value]


def preview(record: WorkspaceRecord, step_id: str) -> dict[str, Any]:
    return cleaning(record).preview(core_id(step_id))


def approve(
    record: WorkspaceRecord, step_id: str, reviewer: str, reason: str | None
) -> dict[str, Any]:
    review = cleaning(record).approve(core_id(step_id), reviewer, reason)
    return {
        "step": dump(review.step),
        "version": dump(review.version),
        "constraint": dump(review.constraint),
    }


def reject(record: WorkspaceRecord, step_id: str, reviewer: str, reason: str) -> dict[str, Any]:
    return dump(cleaning(record).reject(core_id(step_id), reviewer, reason))  # type: ignore[return-value]


def branch(
    record: WorkspaceRecord,
    name: str,
    reason: str,
    by: str,
    finding: str | None,
    start: str,
) -> dict[str, Any]:
    made = cleaning(record).branch(
        name, reason=reason, by=by, finding=core_id(finding) if finding else None, start=start
    )
    return dump(made)  # type: ignore[return-value]


def versions(record: WorkspaceRecord) -> list[dict[str, Any]]:
    return [dump(v) for v in cleaning(record).versions()]  # type: ignore[misc]


def head(record: WorkspaceRecord, branch_name: str) -> dict[str, Any]:
    return dump(cleaning(record).head(branch_name))  # type: ignore[return-value]


def compare(record: WorkspaceRecord, a: str, b: str) -> dict[str, Any]:
    return cleaning(record).compare(core_id(a), core_id(b))


def verify(record: WorkspaceRecord, version_id: str | None) -> dict[str, Any]:
    work = cleaning(record)
    version: CleanVersion = work.clean_version(core_id(version_id)) if version_id else work.head()
    result = verify_version(work, version)
    return {**dump(result), "clean_version": version.id}  # type: ignore[dict-item]


def coverage(record: WorkspaceRecord) -> dict[str, Any]:
    return dump(cleaning(record).coverage())  # type: ignore[return-value]


def label_issues(record: WorkspaceRecord) -> dict[str, Any]:
    found = cleaning(record).find_label_issues()
    return dump(found.finding)  # type: ignore[return-value]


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
    return shown(exploration(record).add_pattern(by=by, **asked))


def correct(record: WorkspaceRecord, object_id: str, run: str) -> dict[str, Any]:
    return shown(exploration(record).correct(core_id(object_id), core_id(run)))


def multiverse(record: WorkspaceRecord) -> dict[str, Any]:
    return dump(run_multiverse(cleaning(record)))  # type: ignore[return-value]
