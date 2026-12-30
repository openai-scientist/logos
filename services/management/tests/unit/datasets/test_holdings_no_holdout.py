"""A run that decided to keep no rows aside does not hold its version as sealed."""

import json
from uuid import uuid4

import pytest

from management.datasets.holdings import holdings

VERSION = str(uuid4())


class _Db:
    def __init__(self, workspace, rows):
        self.workspace, self.rows = workspace, rows

    async def scalars(self, _query):
        return [self.workspace]

    async def execute(self, _query):
        found, self.rows = self.rows, []  # the second query asks for the raw file of an intake
        return found


def _rows(workspace_id, methods):
    version = {
        "id": "v",
        "source": f"platform:{VERSION}",
        "raw_sha256": "raw",
        "tier1_sha256": "tier",
    }
    outcome = {"kind": "outcome", "columns": ["y"], "based_on": ["v"]}
    items = [("DatasetVersion", version), ("Constraint", outcome)]
    items += [("Seal", {"id": method, "raw_sha256": "raw", "method": method}) for method in methods]
    return [
        (workspace_id, "run", {"core": json.dumps({"type": kind, "object": item})})
        for kind, item in items
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("methods", "sealed", "outcomes"),
    [
        ([], False, {"y"}),  # not decided yet: the outcome waits for its seal
        (["none"], False, set()),
        (["random"], True, set()),
        (["none", "random"], True, set()),
    ],
)
async def test_only_a_seal_that_keeps_rows_aside_holds_the_version(methods, sealed, outcomes):
    workspace = type("W", (), {"id": uuid4(), "name": "Dataset"})()
    held = await holdings(_Db(workspace, _rows(workspace.id, methods)), uuid4())
    assert bool(held[VERSION].sealed) is sealed
    assert held[VERSION].outcomes == outcomes
