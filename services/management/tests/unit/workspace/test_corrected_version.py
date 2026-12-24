"""A person agrees to a correction once: handing it on asks nothing more, unless something they
did not approve goes with it."""

import asyncio
from types import SimpleNamespace as N
from uuid import uuid4

import pytest

from management.workspace.data import lifecycle


def _step(id, by="researcher"):
    return {"id": id, "state": "approved", "approved_by": by}


@pytest.mark.parametrize(
    ("published", "now", "agreed"),
    [
        ([1], [_step("a"), _step("b")], True),
        ([1], [_step("a"), _step("b", by="agent")], False),
        ([1], [_step("b")], False),
        ([], [_step("a"), _step("b")], False),
    ],
)
def test_a_correction_the_person_approved_needs_no_second_card(published, now, agreed, monkeypatch):
    steps = {1: [_step("a")], 2: now}

    async def recipe_id(*_args):
        return "recipe"

    async def revision_at(_db, _workspace, number):
        return N(steps=steps[number])

    async def scalars(_query):
        return [N(source_details={"recipe_object_id": "recipe", "revision": n}) for n in published]

    monkeypatch.setattr(lifecycle, "recipe_id", recipe_id)
    monkeypatch.setattr(lifecycle, "revision_at", revision_at)
    workspace = N(id=uuid4(), project_id=uuid4())
    found = lifecycle.corrected_by_the_researcher(N(scalars=scalars), workspace, 2)
    assert asyncio.run(found) is agreed
