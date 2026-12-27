"""Only the latest locked version of a design holds the sealed rows (BR-ED-13)."""

import asyncio
from types import SimpleNamespace

from management.workspace.design.service import sealed_held_by_other


def _row(object_id: str, level: str, seq: int, family: str | None = None, version: int = 1):
    protocol = {
        "level": level,
        "validation": {"sealed": True},
        "data": {"clean_sha256": "c1", "sealed": {"id": "seal-1"}},
        **({"family": {"key": family}} if family else {}),
    }
    return SimpleNamespace(
        object_id=object_id, seq=seq, version=version, payload={"data": {"protocol": protocol}}
    )


class _Db:
    def __init__(self, rows):
        self.rows = rows

    async def scalars(self, _query):
        return sorted(self.rows, key=lambda r: r.seq)


def _design(family: str | None = "fam"):
    data = SimpleNamespace(
        clean_sha256="c1", source_clean_sha256=None, sealed=SimpleNamespace(id="seal-1")
    )
    return SimpleNamespace(object_id="new", family_key=family, data=data)


def _held(rows, design=None, superseded=(), monkeypatch=None):
    from management.workspace import objects

    async def status_of(_db, _study, object_id, version):
        return "superseded" if (object_id, version) in superseded else "committed"

    monkeypatch.setattr(objects, "status_of", status_of)
    return asyncio.run(sealed_held_by_other(_Db(rows), "p", design or _design()))


def test_a_design_locked_at_confirmation_holds_the_seal(monkeypatch):
    assert _held([_row("old", "confirmation", 1)], monkeypatch=monkeypatch) == "old"


def test_a_design_locked_again_as_an_exploration_no_longer_holds_it(monkeypatch):
    """I16: H1 was locked alone at confirmation, then locked as an exploration; the family of
    the three hypotheses could not confirm on the seal."""
    rows = [_row("old", "confirmation", 1), _row("old", "exploration", 5, version=2)]
    assert _held(rows, monkeypatch=monkeypatch) is None


def test_a_lock_withdrawn_before_it_was_handed_on_holds_nothing(monkeypatch):
    rows = [_row("old", "confirmation", 1)]
    assert _held(rows, superseded={("old", 1)}, monkeypatch=monkeypatch) is None


def test_the_same_family_shares_the_seal(monkeypatch):
    assert _held([_row("old", "confirmation", 1, family="fam")], monkeypatch=monkeypatch) is None
