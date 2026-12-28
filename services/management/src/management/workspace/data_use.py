"""Whether a data version may be used: the one place that says it, for every Workspace.

``in_use``: the current one. ``superseded``: Data published another in its place; it is whole and
unchanged, so work on it goes on, and is told that a newer one exists. ``withdrawn``: nobody works
on it any more, and what rested on it must move."""

from __future__ import annotations

from typing import Literal

from management.core.errors import APIError
from management.datasets.models import DatasetVersion

Use = Literal["in_use", "superseded", "withdrawn"]
#: ``use_of`` is ``in_use``, for a query
IN_USE = DatasetVersion.status == "active"
#: how each Workspace moves off a withdrawn version
MOVE = {
    "design": "To go on, use the newest data for this plan (refresh). When Data has published "
    "none since, publish a version there first",
    "question": "To go on, have the Data Workspace publish a version, then accept its new link "
    "here: a new Run starts on it",
}


def use_of(version: DatasetVersion | None) -> Use:
    """A version that is no longer there reads as withdrawn."""
    if version is None or version.status == "withdrawn":
        return "withdrawn"
    return "in_use" if version.status == "active" else "superseded"


def withdrawn_text(version: DatasetVersion | None, kind: str) -> str:
    why = f" ({version.status_reason})" if version is not None and version.status_reason else ""
    return f"The data version this work reads was withdrawn{why}. {MOVE[kind]}."


def require_usable(version: DatasetVersion | None, kind: str) -> DatasetVersion:
    if version is None or use_of(version) == "withdrawn":
        raise APIError(409, "HANDOFF_STALE", withdrawn_text(version, kind))
    return version
