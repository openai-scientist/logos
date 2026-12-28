"""What the design agent reads of the pinned data (``facts.data_state``): the split, the rows of
each part, whether the sealed part was opened, which part a dry run reads and why the data is
below confirmation, never a sealed value. Bench run 1221-152436-eb40 stopped at Design because the
agent could not say which rows its dry run would read (question 39)."""

import json
from contextlib import asynccontextmanager
from dataclasses import dataclass
from types import SimpleNamespace
from uuid import uuid4

import pandas as pd
import pytest
from logos_agent import Refused
from logos_design.model import DataFacts, LookFact, Sealed, Unmet

from management.workspace import data_use
from management.workspace.design import facts, follow, toolkit
from management.workspace.design.decision import changed
from management.workspace.design.facts import _unmet, data_state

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


def test_the_design_reads_the_split_and_why_the_data_is_below_confirmation():
    state = data_state(_data())
    assert state["data_version_id"] == "dv-1"
    seal = dict(state["seal"])
    # a person asks whether anyone looked: the answer is here, not in a request to Data
    assert "none read the outcome" in seal.pop("rests_on") and "last" in seal.pop("which_rows")
    assert seal == {
        "id": "seal-1", "method": "tail_by_order", "fraction": 0.2, "columns": [],
        "sealed_rows": 8238, "exploration_rows": 32950, "sealed_rows_are": "unseen",
    }  # fmt: skip
    assert state["dry_run_reads"].startswith("the exploration part (32950 rows); never the 8238")
    assert state["unmet_for_confirmation"] == [{"name": "units_kept_together", "why": WHY}]
    assert "still open" in state["next"] and "data stage" in state["next"]
    reached = data_state(_data(readiness="confirmation", unmet=[]))
    assert "next" not in reached and reached["unmet_for_confirmation"] == []


def test_only_the_conditions_of_the_confirmation_level_that_fail_are_handed_on():
    document = {
        "readiness": {
            "level": "analysis",
            "levels": [
                {"level": "analysis", "conditions": [{"name": "x", "holds": False, "why": "a"}]},
                {"level": "confirmation", "conditions": [
                    {"name": "confirmatory_seal", "holds": True, "why": "seal kept"},
                    {"name": "units_kept_together", "holds": False, "why": WHY},
                ]},
            ],
        }
    }  # fmt: skip
    assert _unmet(document) == [Unmet(name="units_kept_together", why=WHY)]


def test_a_look_before_the_seal_is_named_with_the_way_forward():
    seen = _data(
        sealed=Sealed(id="seal-1", method="tail_by_order", rows=8238, spent=True),
        looks=[LookFact(columns=["y"], part="all", check="sorted_by_outcome")],
    )
    assert data_state(seen)["seal"].get("sealed_rows_are") == "read_with_every_row"
    assert "rests_on" not in data_state(seen)["seal"]
    told = data_state(seen)["next"]
    assert "sorted_by_outcome" in told and "exploration" in told and "new rows" in told


def test_a_split_the_handoff_does_not_describe_is_said_so():
    seal = data_state(_data(sealed=Sealed(id="s", method="random", rows=100)))["seal"]
    assert "fraction" not in seal and "columns" not in seal
    assert seal["not_handed_on"] == "the fraction and the columns the rows were split by"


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


def _from_workspace(monkeypatch, look: dict) -> DataFacts:
    seal = SimpleNamespace(**SEAL, model_dump=lambda: dict(SEAL))
    told = SimpleNamespace(**look, model_dump=lambda: dict(look))
    work = SimpleNamespace(
        frame=FRAME, seal=seal, version=SimpleNamespace(id="dv"),
        record=SimpleNamespace(items=lambda kind: [told]),
    )  # fmt: skip
    monkeypatch.setattr(facts, "confirmed_roles", lambda *a: {})
    monkeypatch.setattr(facts, "data_service", SimpleNamespace(
        cleaning=lambda r: work, handoff=lambda r: _document()))  # fmt: skip
    return DataFacts.model_validate(facts._read(None, "ws", True, 1))


async def _from_publication(monkeypatch, look: dict, *, split: bool = True) -> DataFacts:
    workspace, version_id = uuid4(), uuid4()
    part = {"seal_id": "seal-1", "method": "by_group", "source_exploration_digest": "e",
            "source_confirmation_digest": "c"}  # fmt: skip
    version = SimpleNamespace(
        id=version_id, kind="published", status="active", sha256="p", row_count=10,
        column_names=list(FRAME.columns),
        source_details={"workspace_id": str(workspace), "seal_part": part},
    )  # fmt: skip
    frozen = {"looks": [look]} | ({"seal": dict(SEAL)} if split else {})
    row = SimpleNamespace(payload={"data": {"research_contract": _document(), "facts": frozen}})

    class Db:
        async def get(self, *a, **k):
            return version

        async def scalar(self, *a):
            return row

    async def done(*a):
        return None

    async def rows(*a):
        return FRAME, FRAME.iloc[:8]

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


async def test_a_publication_without_its_split_leaves_it_out(monkeypatch):
    look = {"columns": ["y"], "check": "outcome_view", **LOOKS["the sealed part"]}
    published = await _from_publication(monkeypatch, look, split=False)
    assert published.sealed.fraction is None and published.sealed.rows == 2


async def test_a_design_with_no_decision_yet_reads_the_data_state(monkeypatch):
    design = SimpleNamespace(
        data=_data(), status="draft", decisions=None, revision=1,
        question=SimpleNamespace(text="q"),
    )  # fmt: skip

    @asynccontextmanager
    async def reads(*a):
        class Db:
            async def get(self, *a, **k):
                return SimpleNamespace(project_id="p")

        yield Db()

    async def found(*a, **k):
        return design

    async def same(db, project, data):
        return data

    monkeypatch.setattr(toolkit, "study_reads", reads)
    monkeypatch.setattr(toolkit.service, "design_of", found)
    monkeypatch.setattr(toolkit.service, "filled", lambda design: None)
    monkeypatch.setattr(toolkit.facts, "with_current_exposure", same)
    context = SimpleNamespace(user_id=uuid4(), role="design", model="m", app_state=None,
                              workspace_id=uuid4(), design_id=None)  # fmt: skip
    (read,) = [t for t in toolkit.design_toolkit(context) if t.name == "design_read"]
    said = json.loads((await read.fn("D-1")).data["design"])
    assert said["next"] == "decisions" and "data_state" in said
    assert said["data_state"]["unmet_for_confirmation"] == [
        {"name": "units_kept_together", "why": WHY}
    ]


def test_a_refused_decision_names_its_field():
    @dataclass
    class Design:
        decisions: object = None

    with pytest.raises(Refused, match=r"variables\.0\.before: Field required"):
        changed(Design(), {"variables": [{"column": "carat", "changed_by_exposure": "no"}]})


async def test_a_corrected_outcome_is_told_and_a_changed_unit_is_doubted(monkeypatch):
    """A price kept in thousands would leave the size that matters in the old unit."""
    some = FRAME["y"].where(FRAME.index != 0, FRAME["y"] + 1)
    versions = {"some": some, "all": FRAME["y"] + 1, "none": FRAME["y"]}

    async def rows(_app, _db, data):
        frame = FRAME.assign(y=versions.get(data.publication_id, FRAME["y"]))
        return frame, frame.iloc[:8]

    monkeypatch.setattr(facts, "publication_rows", rows)
    old = _amount(publication_id="old")
    told = {
        n: await facts.outcome_change(None, None, old, _amount(publication_id=n)) for n in versions
    }
    assert told["none"] == ""
    assert told["some"].startswith("1 of 8 values of y changed") and "unit" not in told["some"]
    assert told["all"].startswith("8 of 8 values of y changed") and "same unit" in told["all"]


def test_a_plan_follows_corrected_values_but_never_another_split():
    """A row that was looked at never becomes a sealed one because Data published again."""

    def version(**changed):
        part = {"seal_id": "s", "source_exploration_digest": "e", "rows": 10, **changed}
        return SimpleNamespace(source_details={"seal_part": part})

    facts.ensure_same_split(version(), version(rows=9))
    for other in (version(source_exploration_digest="x"), SimpleNamespace(source_details={})):
        with pytest.raises(facts.APIError, match="other rows sealed"):
            facts.ensure_same_split(version(), other)


async def test_data_withdrawn_with_nothing_in_its_place_says_what_to_do(monkeypatch):
    version = SimpleNamespace(status="withdrawn", status_reason="A column was swapped")

    async def same(_db, _project, data):
        return data

    async def held(*_):
        return version

    async def none(*_):
        return None

    monkeypatch.setattr(facts, "with_current_exposure", same)
    monkeypatch.setattr(facts, "replacement", none)
    plan = SimpleNamespace(data=SimpleNamespace(publication_id=str(uuid4())))
    with pytest.raises(facts.APIError) as said:
        await facts.newer_publication(None, SimpleNamespace(get=held), uuid4(), plan)
    assert "was withdrawn (A column was swapped)" in said.value.message
    assert "publish a version there first" in said.value.message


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


def _versions(monkeypatch, **tables):
    """The exploration rows of each version, by its publication id."""

    async def rows(_app, _db, data):
        return None, pd.DataFrame({"y": tables[data.publication_id]})

    monkeypatch.setattr(facts, "publication_rows", rows)


def _amount(**changes) -> DataFacts:
    return _data(outcome_kind="continuous", positive_class=None, **changes)


async def test_a_new_unit_is_doubted_when_rows_left_the_table_or_some_are_zero(monkeypatch):
    prices = [0, 12000, 15000, 9000, 20000, 18000]
    _versions(monkeypatch, old=prices, fewer=[0, 12, 15, 9, 20], zero=[p / 1000 for p in prices],
              dropped=prices[:4], one=[0, 12000, 15000, 9001])  # fmt: skip
    old = _amount(publication_id="old", rows=8)
    told = {
        n: await facts.outcome_change(None, None, old, _amount(publication_id=n, rows=r))
        for n, r in (("fewer", 7), ("zero", 8), ("dropped", 6), ("one", 6))
    }
    # by hand: 12, 15, 9 and 20 are new, 0 is not; the middle of six values is (12000+15000)/2
    assert "are 5 now, 6 before, and 4 of their values of y are not" in told["fewer"]
    assert "was 13500 and is 12" in told["fewer"] and facts.UNIT_DOUBT in told["fewer"]
    assert told["zero"].startswith("5 of 6 values") and facts.UNIT_DOUBT in told["zero"]
    assert told["dropped"] == ""
    assert "1 of their values" in told["one"] and facts.UNIT_DOUBT not in told["one"]


async def test_swapped_codes_are_told_as_codes_and_never_as_a_unit(monkeypatch):
    _versions(monkeypatch, old=[1, 1, 1, 0], new=[0, 0, 0, 1])
    told = await facts.outcome_change(
        None, None, _data(publication_id="old", positive_class=1),
        _data(publication_id="new", positive_class=0),
    )  # fmt: skip
    assert told.startswith("The value of y counted as the event is 0 now; it was 1.")
    assert "4 of 4 values" in told and "codes" in told and "unit" not in told


async def test_a_version_that_cannot_be_read_any_more_leaves_the_unit_in_doubt(monkeypatch):
    async def gone(*_):
        raise facts.ParentUnreadable("publication_unavailable", "gone")

    monkeypatch.setattr(facts, "publication_rows", gone)
    old, new = _amount(publication_id="old"), _amount(publication_id="new")
    assert facts.UNIT_DOUBT in await facts.outcome_change(None, None, old, new)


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
    # Data declares none: the plan's own stays while the new values bear it out
    assert await event("fixed") == ("binary", 1) and await event("fewer") == ("binary", 1)
    for contradicted in ("swapped", "recoded"):
        with pytest.raises(facts.APIError) as asked:
            await event(contradicted)
        assert asked.value.code == "INPUT_INCOMPLETE" and "which one is the event" in str(
            asked.value.message
        )


async def test_whether_the_question_came_after_a_look_is_what_the_newer_one_says(monkeypatch):
    from management.workspace.design import intake

    async def pinned(*_):
        return {}

    monkeypatch.setattr(intake, "pinned_data", pinned)
    given = {}
    for was, look in (("theory", "before"), ("theory", "after"), ("exploration", "before")):
        spec = {"origin": {"kind": was}, "contrast": {"kind": "none"}}
        found = intake.Newer(None, SimpleNamespace(document={}), {"id": "h", "look": look}, [])
        fields = await intake.moved_fields(None, None, found, {"data": {}}, spec)
        given[was, look] = (fields["hypotheses"][0].get("origin") or {}).get("kind")
    assert given == {("theory", "before"): "theory", ("theory", "after"): None,
                     ("exploration", "before"): "exploration"}  # fmt: skip
