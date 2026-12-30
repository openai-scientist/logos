"""The plan names who approved it, not who submitted the approved version."""

from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest

from management.workspace.design import exports, service

RESEARCHER, MANAGER, PROJECT = uuid4(), uuid4(), uuid4()
NAMES = {RESEARCHER: "Riley Researcher", MANAGER: "Morgan Manager"}


class Db:
    async def get(self, model: type, key: UUID) -> SimpleNamespace:
        if model is exports.User:
            return SimpleNamespace(display_name=NAMES[key])
        return SimpleNamespace(name="Sleep study")


def design(*versions: tuple[str, UUID]) -> service.Design:
    made = service.Design.__new__(service.Design)
    made.object_id = "d1"
    made.title = "Sleep"
    made.created_by = str(RESEARCHER)
    made.versions = [
        {"version": i + 1, "status": status, "by": str(by)}
        for i, (status, by) in enumerate(versions)
    ]
    return made


@pytest.mark.asyncio
async def test_the_approver_is_who_locked_the_plan() -> None:
    made = design(("superseded", RESEARCHER), ("approved", RESEARCHER), ("committed", MANAGER))
    admin = await exports._admin(Db(), PROJECT, made, "committed", 3, "hash")  # type: ignore[arg-type]
    assert admin["designer"] == "Riley Researcher"
    assert admin["approver"] == "Morgan Manager"


@pytest.mark.asyncio
async def test_a_plan_not_locked_has_no_approver() -> None:
    made = design(("superseded", RESEARCHER), ("proposed", RESEARCHER))
    admin = await exports._admin(Db(), PROJECT, made, "proposed", 2, None)  # type: ignore[arg-type]
    assert admin["approver"] is None
