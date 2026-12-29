"""What the design agent reads of the pinned data, and which newer version a plan may follow."""

from types import SimpleNamespace
from uuid import uuid4

import pandas as pd
import pytest
from logos_design.model import ColumnFact, DataFacts, Sealed, Unmet

from management.workspace import data_use
from management.workspace.design import facts, follow

WHY = "a seal over rows that repeat a unit (cons.price.idx): rows of one unit are on both sides"


def _data(**changes) -> DataFacts:
    base = dict(
        handoff_schema_version="1.3", workspace_id="ws", data_version_id="dv-1",
        clean_version_id="cv-1", clean_sha256="a" * 64, rows=41188, outcome="y",
        outcome_kind="binary", positive_class="yes", columns=[], readiness="analysis",
        sealed=Sealed(id="seal-1", method="tail_by_order", rows=8238, fraction=0.2,
                      exploration_rows=32950),
        unmet=[Unmet(name="units_kept_together", why=WHY)], published=True,
    )  # fmt: skip
    base.update(changes)
    return DataFacts(**base)


# ---- both reading paths ------------------------------------------------------------------------

SEAL = dict(id="seal-1", method="by_group", fraction=0.2, columns=["client"], confirmation_rows=2,
            exploration_rows=8, exploration_digest="e", confirmation_digest="c")  # fmt: skip
LOOKS = {
    "kept to the exploration rows": dict(seal="seal-1", rows_digest="e"),
    "the sealed part": dict(seal="seal-1", rows_digest="c"),
    "every row before the seal": dict(seal="unsealed", rows_digest="a"),
    "another seal, the same digest": dict(seal="seal-0", rows_digest="e"),
}


def _document() -> dict:
    return {
        "schema_version": "1.3", "constraints": [], "outcome": "y", "positive_class": None,
        "readiness": {"level": "confirmation", "levels": []}, "dataset_version": {"id": "dv"},
        "clean_version": {"id": "cv", "tier2_sha256": "s", "rows": 10},
    }  # fmt: skip


FRAME = pd.DataFrame({"y": range(10), "age": range(10), "client": range(10)})


def _from_workspace(monkeypatch, look: dict, frame: pd.DataFrame = FRAME) -> DataFacts:
    seal = SimpleNamespace(**SEAL, model_dump=lambda: dict(SEAL))
    told = SimpleNamespace(**look, model_dump=lambda: dict(look))
    work = SimpleNamespace(
        frame=frame, seal=seal, version=SimpleNamespace(id="dv"),
        record=SimpleNamespace(items=lambda kind: [told]),
    )  # fmt: skip
    monkeypatch.setattr(facts, "confirmed_roles", lambda *a: {})
    monkeypatch.setattr(facts, "data_service", SimpleNamespace(
        cleaning=lambda r: work, handoff=lambda r: _document()))  # fmt: skip
    return DataFacts.model_validate(facts._read(None, "ws", True, 1))


async def _from_publication(
    monkeypatch, look: dict, *, split: bool = True, columns=(), constraints=()
) -> DataFacts:
    workspace, version_id = uuid4(), uuid4()
    part = {"seal_id": "seal-1", "method": "by_group", "source_exploration_digest": "e",
            "source_confirmation_digest": "c"}  # fmt: skip
    version = SimpleNamespace(
        parent_version_id=None,
        id=version_id, kind="published", status="active", sha256="p", row_count=10,
        column_names=[*FRAME.columns, *columns],
        source_details={"workspace_id": str(workspace), "seal_part": part},
    )  # fmt: skip
    frozen = {"looks": [look]} | ({"seal": dict(SEAL)} if split else {})
    row = SimpleNamespace(payload={"data": {
        "research_contract": _document() | {"constraints": list(constraints)}, "facts": frozen,
    }})  # fmt: skip

    class Db:
        async def get(self, *a, **k):
            return version

        async def scalar(self, *a):
            return row

    async def done(*a):
        return None

    async def rows(*a):
        whole = FRAME.assign(**dict.fromkeys(columns, 0))
        return whole, whole.iloc[:8]

    monkeypatch.setattr(facts, "data_workspace", done)
    monkeypatch.setattr(data_use, "ensure_publication_use", done)
    monkeypatch.setattr(facts, "_publication_rows", rows)
    monkeypatch.setattr(facts.products, "verified", lambda row: None)
    spec = SimpleNamespace(clean_version_id=str(version_id), sha256="p", rows=10, dictionary=[])
    return await facts.published_input(Db(), None, uuid4(), workspace, spec)


@pytest.mark.parametrize("read", LOOKS)
async def test_both_reading_paths_say_the_same_of_the_sealed_rows(monkeypatch, read):
    look = {"columns": ["y", "age"], "check": "outcome_view", **LOOKS[read]}
    live = _from_workspace(monkeypatch, look)
    published = await _from_publication(monkeypatch, look)
    assert live.looks == published.looks
    assert live.sealed == published.sealed
    assert live.sealed.fraction == 0.2 and live.sealed.columns == ["client"]
    assert live.sealed.spent is (read != "kept to the exploration rows")


async def test_a_column_made_from_a_forbidden_one_is_forbidden_too(monkeypatch):
    look = {"columns": ["y"], "check": "outcome_view", **LOOKS["kept to the exploration rows"]}
    rule = {"kind": "forbidden_column", "columns": ["age"]}
    data = await _from_publication(monkeypatch, look, columns=["age__missing"], constraints=[rule])
    assert data.column("age__missing").forbidden and not data.column("client").forbidden


def test_a_plan_follows_corrected_values_but_never_another_split():
    """A row that was looked at never becomes a sealed one because Data published again."""

    def version(**changed):
        part = {"seal_id": "s", "source_exploration_digest": "e", "rows": 10, **changed}
        return SimpleNamespace(source_details={"seal_part": part})

    facts.ensure_same_split(version(), version(rows=9))
    for other in (version(source_exploration_digest="x"), SimpleNamespace(source_details={})):
        with pytest.raises(facts.APIError, match="other rows sealed"):
            facts.ensure_same_split(version(), other)


def test_what_the_design_reads_of_the_split_tells_no_sealed_value(monkeypatch):
    """The last two rows are sealed: whatever their outcome is, the design is told the same."""
    look = {"columns": ["y"], "check": "outcome_view", **LOOKS["kept to the exploration rows"]}
    other = FRAME.assign(y=[*range(8), 777_001, 777_002])
    told = [facts.data_state(_from_workspace(monkeypatch, look, frame)) for frame in (FRAME, other)]
    assert told[0] == told[1] and "777" not in str(told[1])
    assert told[0]["seal"]["sealed_rows"] == 2 and told[0]["seal"]["sealed_rows_are"] == "unseen"
    assert "never the 2 sealed rows" in told[0]["dry_run_reads"]


async def test_a_locked_plan_stays_on_its_data(monkeypatch):
    """A plan fixed before the correction is the one its sealed rows are opened for."""

    async def stale(_db, _design):
        return True

    async def newer(*_):
        raise LookupError("it goes on")

    monkeypatch.setattr(follow.facts, "data_stale", stale)
    monkeypatch.setattr(follow.facts, "newer_publication", newer)
    here = SimpleNamespace(id=uuid4(), project_id=uuid4())

    async def moves(locked, kind="platform"):
        plan = SimpleNamespace(locked=locked, data=SimpleNamespace(publication_id="old"))
        return await follow._data(None, None, here, plan, follow.Actor(kind, None))

    assert await moves(locked=True) is None
    with pytest.raises(LookupError):
        await moves(locked=False)


def _numbers(**changes) -> DataFacts:
    column = ColumnFact(name="y", kind="continuous")
    return _data(outcome_kind="continuous", positive_class=None, columns=[column]).model_copy(
        update=changes
    )


def _versions(monkeypatch, **tables):
    """The exploration rows of each version, by its publication id."""

    async def rows(_app, _db, data):
        return None, pd.DataFrame({"y": tables[data.publication_id]})

    monkeypatch.setattr(facts, "publication_rows", rows)


async def test_the_event_is_the_one_the_newer_version_declares(monkeypatch):
    """Data swapped 1 and 0 and declared 0: a plan that kept 1 counted the cases that did not."""
    _versions(monkeypatch, old=[1, 1, 1, 0], swapped=[0, 0, 0, 1], fixed=[1, 1, 0, 0],
              fewer=[1, 1, 0], recoded=["yes", "yes", "no"])  # fmt: skip
    old = _data(publication_id="old", positive_class=1)

    async def event(n, declared=None, rows=41188):
        new = _data(publication_id=n, positive_class=declared, rows=rows,
                    outcome_kind="binary" if declared is not None else "continuous")  # fmt: skip
        return await facts._event(None, None, old, new)

    assert await event("swapped", declared=0) == ("binary", 0)
    # one with no event: marks among its numbers made it read as words until Data corrected it
    words = _data(outcome_kind="categorical", positive_class=None)
    assert await facts._event(None, None, words, _numbers()) == ("continuous", None)
    assert await facts._event(None, None, words, _numbers(outcome="z")) == ("continuous", None)
    marked = _data(outcome_kind="categorical", positive_class=None,
                   columns=[ColumnFact(name="y", kind="categorical")])  # fmt: skip
    assert await facts._event(None, None, _numbers(), marked) == ("categorical", None)
    # a mark taken out of a column turns its written numbers into numbers: the same values
    _versions(monkeypatch, written=["0", "1", "1", "?"], read=[0, 1, 1, None], short=[0, 1, 1])
    plan = _data(publication_id="written", positive_class="0", outcome="y")
    for n in ("read", "short"):
        new = _numbers(publication_id=n, outcome="z")
        assert await facts._event(None, None, plan, new) == (plan.outcome_kind, "0")
    _versions(monkeypatch, old=[1, 1, 1, 0], swapped=[0, 0, 0, 1], fixed=[1, 1, 0, 0],
              fewer=[1, 1, 0], recoded=["yes", "yes", "no"])  # fmt: skip
    # Data declares none: the plan's own stays while the new values bear it out
    assert await event("fixed") == ("binary", 1) and await event("fewer") == ("binary", 1)
    for contradicted in ("swapped", "recoded"):
        with pytest.raises(facts.APIError) as asked:
            await event(contradicted)
        assert asked.value.code == "INPUT_INCOMPLETE" and "which one is the event" in str(
            asked.value.message
        )
