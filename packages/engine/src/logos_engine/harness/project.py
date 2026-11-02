"""Read-only tools over the project views the Platform sent with the run.

The views are one frozen input file (``PROJECT_VIEWS``), so a replay reads the same copy. The
tools change nothing and pass no action pipeline. They answer from the file alone: a record holds
no estimate, interval or p value, and a verdict word only when the record is from another dataset
snapshot than this run's (the Platform decided that when it wrote the file)."""

import json
from typing import Any

from logos_contract.artifacts import PROJECT_VIEWS, ProjectViews
from pydantic import BaseModel, Field, ValidationError

from ..agent import Tool
from ..context import RunContext

PROJECT_TOOL_NAMES = ("project_brief", "project_records")
#: Records one call of ``project_records`` returns at most.
PAGE = 20

NO_VIEWS = {"available": False, "note": "this run has no project views: nothing is known yet"}


class _NoArgs(BaseModel):
    pass


class RecordsArgs(BaseModel):
    claim_key: str | None = Field(default=None, description="Only records of this claim key.")
    hypothesis_id: str | None = Field(default=None, description="Only records of this hypothesis.")
    snapshot_sha256: str | None = Field(
        default=None, description="Only records made on this dataset snapshot."
    )
    offset: int = Field(default=0, ge=0, description="Records to skip, for the next page.")


def load_views(ctx: RunContext) -> ProjectViews | None:
    """The views of this run, or None when it has none or the file cannot be read."""
    file = ctx.input(PROJECT_VIEWS)
    if file is None:
        return None
    try:
        return ProjectViews.model_validate(json.loads(file.path.read_bytes()))
    except (OSError, ValueError, ValidationError):
        return None


def _brief(ctx: RunContext, args: _NoArgs) -> dict[str, Any]:
    views = load_views(ctx)
    if views is None:
        return NO_VIEWS
    return {
        "available": True,
        "brief": views.brief,
        "items_cut": views.brief_cut,
        "gaps": views.gaps,
        **({"next": "project_records opens the cut items"} if views.brief_cut else {}),
    }


def _records(ctx: RunContext, args: RecordsArgs) -> dict[str, Any]:
    views = load_views(ctx)
    if views is None:
        return NO_VIEWS
    found = [
        r
        for r in views.records
        if (args.claim_key is None or r.claim_key == args.claim_key)
        and (args.hypothesis_id is None or args.hypothesis_id in r.hypothesis_ids)
        and (args.snapshot_sha256 is None or r.snapshot_sha256 == args.snapshot_sha256)
    ]
    page = found[args.offset : args.offset + PAGE]
    end = args.offset + len(page)
    return {
        "available": True,
        "total": len(found),
        "records": [
            r.model_dump(mode="json", exclude_none=True, exclude_defaults=True) for r in page
        ],
        **({"next_offset": end} if end < len(found) else {}),
    }


def project_tools() -> list[Tool[Any]]:
    """The two tools, for the harness to hand to every agent task."""
    return [
        Tool(
            "project_brief",
            "The brief of the project: what earlier runs tested and where they got stuck, claims "
            "by status, open work and dead ends. Read it before you plan; it holds no estimate.",
            _NoArgs,
            _brief,
            memo=False,
        ),
        Tool(
            "project_records",
            "Records of earlier work in this project, newest last, filtered by claim key, "
            "hypothesis id or dataset snapshot sha256. A verdict word shows only for a record "
            "made on another snapshot than this run's. When the answer has next_offset, read "
            "again with it as the offset.",
            RecordsArgs,
            _records,
            memo=False,
        ),
    ]
