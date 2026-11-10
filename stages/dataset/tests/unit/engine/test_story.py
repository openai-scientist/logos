"""The stage story is built by code from the card and the workspace."""

from __future__ import annotations

import copy

from logos_contract.artifacts import StageStory, marks_of
from logos_engine.harness import DecisionEntry, Workspace
from logos_engine.harness.journal import HarnessState, Journal

from logos_dataset import story
from logos_dataset.workspace import put, question_columns
from tests.fixtures import pair
from tests.support import mapped, prepared


def _logged(ctx, ws: Workspace, *actions: str) -> Workspace:
    """The same objects with a decision log of one researcher-approved line per action."""
    entries = [
        DecisionEntry(
            action=a,
            level="must_ask",
            policy_version="v",
            actor="agent",
            presence="present",
            args_digest="d",
            outcome="done",
            chosen="approve",
            answered_by="researcher",
        )
        for a in actions
    ]
    state = HarnessState(versions={n: ws.versions(n) for n in ws.names()}, entries=entries)
    return Workspace(ctx, Journal(ctx, state, persist=False))  # type: ignore[arg-type]


def test_a_withheld_count_of_empty_cells_gives_no_share_in_the_story(tmp_path):
    ctx, ws = prepared(tmp_path)
    mapped(ctx, ws)
    card = copy.deepcopy(ws.get("data_card"))
    pay = next(v for v in card["variables"] if v["name"] == "Pay")
    pay["summary"].update(n_missing=3, n_valid=card["n_rows"] - 3)
    put(ws, "data_card", card)
    built = story.build_story(_logged(ctx, ws, "dataset.ask"))
    position = next(v["position"] for v in card["variables"] if v["name"] == "Pay")
    assert {f.key: f for f in built.facts}[f"missing.v{position}"].value is None


def test_the_story_holds_the_row_flow_missing_shares_and_label_sources(tmp_path):
    ctx, ws = prepared(tmp_path)
    mapped(ctx, ws)
    built = story.build_story(_logged(ctx, ws, "dataset.set_dictionary_row", "dataset.ask"))

    facts = {f.key: f for f in built.facts}
    assert facts["rows.read"].value > 0 and facts["columns.read"].unit == "columns"
    assert any(k.startswith("rows.part.") for k in facts)
    assert any(k.startswith("missing.v") for k in facts)
    assert any(f.key.startswith("label_source.") and f.value == "model" for f in built.facts)
    assert {f.kind for f in built.figures} == {"row_flow", "missing_map"}
    # the unconfirmed meanings come out as a construct limit whose number is a fact
    construct = [lim for lim in built.limitations if lim.kind.value == "construct"]
    assert construct and all(k in facts for k in marks_of(construct[0].text))


def test_every_journal_line_is_one_decision_and_a_researcher_answer_is_confirmed(tmp_path):
    ctx, ws = prepared(tmp_path)
    mapped(ctx, ws)
    built = story.build_story(_logged(ctx, ws, "dataset.a", "dataset.b", "dataset.c"))
    assert [d.action for d in built.decisions] == ["dataset.a", "dataset.b", "dataset.c"]
    assert all(d.confirmed and d.chosen == "approve" for d in built.decisions)
    assert story.build_story(ws).decisions == []


def test_the_story_is_the_same_bytes_when_built_twice_and_validates(tmp_path):
    ctx, ws = prepared(tmp_path)
    mapped(ctx, ws)
    logged = _logged(ctx, ws, "dataset.a")
    first, second = story.build_story(logged), story.build_story(logged)
    assert first.model_dump_json() == second.model_dump_json()
    StageStory.model_validate_json(first.model_dump_json())


def test_a_small_count_is_withheld_and_a_large_one_is_shown(tmp_path):
    ctx, ws = prepared(tmp_path)
    mapped(ctx, ws)
    parts = {k: n for k, n in ws.get("split")["parts"].items() if n > 0}
    name, smallest = min(parts.items(), key=lambda kv: kv[1])
    shown = {f.key: f.value for f in story.build_story(ws).facts}
    assert shown[f"rows.part.{name}"] == smallest

    ctx, ws = prepared(tmp_path, settings={"min_cell": smallest + 1})
    mapped(ctx, ws)
    held = {f.key: f.value for f in story.build_story(ws).facts}
    assert held[f"rows.part.{name}"] is None and held["rows.read"] is not None


def _emptied(columns: list[str]) -> bytes:
    """The primary table with most cells of each of ``columns`` empty."""
    frame = pair.primary_frame()
    for column in columns:
        frame.loc[frame.index[: int(len(frame) * 0.7)], column] = None
    return frame.to_csv(index=False).encode("utf-8")


def _missing_limits(built) -> list[str]:
    return [lim.text for lim in built.limitations if "is missing in" in lim.text]


def test_a_missing_share_is_a_limit_only_for_a_column_of_the_question(tmp_path):
    ctx, ws = prepared(tmp_path, primary=_emptied(["Bonus", "Education"]))
    mapped(ctx, ws)
    assert {"Bonus", "Education"}.isdisjoint(question_columns(ws))
    built = story.build_story(ws)
    flagged = {v["name"] for v in ws.get("data_card")["variables"] if "high_missing" in v["flags"]}
    assert {"Bonus", "Education"} <= flagged
    assert _missing_limits(built) == []
    named = {f.value for f in built.facts if f.key.startswith("name.")}
    assert {"Bonus", "Education"} <= named  # the columns stay in the facts and the missing map

    # positive control: the same share in a column of the question gives a limit
    ctx, ws = prepared(tmp_path, primary=_emptied(["RemoteWork"]))
    mapped(ctx, ws)
    assert "RemoteWork" in question_columns(ws)
    assert len(_missing_limits(story.build_story(ws))) == 1
