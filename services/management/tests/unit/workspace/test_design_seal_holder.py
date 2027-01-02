"""Only the last lock of a design holds the sealed rows, and none once it is withdrawn."""

import asyncio
from types import SimpleNamespace

from management.workspace.design.service import _sealed_holder, _withdrawn


def _lock(level: str, family: str | None = None):
    return {
        "level": level,
        "validation": {"sealed": True},
        "data": {"clean_sha256": "c1", "sealed": {"id": "seal-1"}},
        **({"family": {"key": family}} if family else {}),
    }


def _held(*locks):
    data = SimpleNamespace(
        clean_sha256="c1", source_clean_sha256=None, sealed=SimpleNamespace(id="seal-1")
    )
    design = SimpleNamespace(object_id="new", family_key="fam", data=data, asked_as=())
    return _sealed_holder([("old", x) for x in locks], design)


def test_a_design_locked_at_confirmation_holds_the_seal_until_it_is_locked_as_an_exploration():
    assert _held(_lock("confirmation")) == "old"
    assert _held(_lock("confirmation"), _lock("exploration")) is None
    assert _held(_lock("confirmation", "fam")) is None


def test_a_lock_is_withdrawn_only_when_its_last_version_is():
    class Db:
        def __init__(self, *rows):
            self.rows = rows

        async def execute(self, _query):
            return SimpleNamespace(all=lambda: self.rows)

    def found(*rows):
        return asyncio.run(_withdrawn(Db(*rows), "p"))

    one, two = ("old", 1, "committed"), ("old", 2, "committed")
    assert found(one, ("old", 1, "superseded")) == {"old"}
    assert found(one, two, ("old", 1, "superseded")) == set()
    assert found(one, ("old", 1, "superseded"), two) == set()
