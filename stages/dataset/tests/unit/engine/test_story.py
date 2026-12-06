"""The stage story is built by code from the card and the workspace."""

from __future__ import annotations

import copy

from logos_engine.harness import DecisionEntry, Workspace
from logos_engine.harness.journal import HarnessState, Journal

from logos_dataset import story
from logos_dataset.workspace import put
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


def test_story_publishes_column_label_provenance_without_label_values(tmp_path):
    ctx, ws = prepared(tmp_path)
    mapped(ctx, ws)
    rows = copy.deepcopy(ws.get("dictionary"))
    sources = {"RemoteWork": "codebook", "JobSat": None}
    for row in rows:
        if row["column"] in sources:
            row["source_marks"]["meaning"] = sources[row["column"]]
    put(ws, "dictionary", rows)

    figure = next(f for f in story.build_story(ws).figures if f.kind == "label_provenance")
    published = {row["column"]: row for row in figure.data["columns"]}
    assert published["RemoteWork"] == {
        "column": "RemoteWork",
        "source": "codebook",
        "confirmed": True,
    }
    assert published["JobSat"] == {"column": "JobSat", "source": None, "confirmed": False}
