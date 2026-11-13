"""The data card and the documents do not wait for the split of the rows: the description of the
columns reads neither, so it starts while the split is still drawn, and the split joins the card
before the screening of the prelude begins."""

from __future__ import annotations

import asyncio
import copy
import threading
from typing import Any

from logos_engine.harness import Actor, Workspace, bound_workspace
from logos_engine.harness.schedule import Scheduler, chain

from logos_dataset import describe, documents, prelude, screen
from logos_dataset.prelude import PRELUDE_UNITS
from logos_dataset.settings import DatasetSettings
from logos_dataset.tools import dictionary
from tests.fakes import case_params
from tests.fixtures import pair
from tests.support import StubCtx, input_file, prepared


def _fresh(folder):
    """A run before its prelude, on the small survey file."""
    folder.mkdir(parents=True, exist_ok=True)
    own = input_file(folder, "in-primary", "survey_2025.csv", pair.primary_csv())
    params = {
        **case_params(
            "How does the work setting relate to job satisfaction?",
            kind="explain",
            intent="Understand what drives developer satisfaction",
        ),
        "dataset": {"original_filename": "survey_2025.csv", "name": "Survey 2025"},
    }
    ctx = StubCtx(DatasetSettings(split_effect_size=0.5), params, [own])
    return ctx, Workspace(ctx)  # type: ignore[arg-type]


HELD_FOR = 10.0  # how long the split waits for the documents before it gives up


def _run(ctx: Any, ws: Any) -> None:
    with bound_workspace(ws):
        asyncio.run(Scheduler(ctx, ws, 2).run(chain(PRELUDE_UNITS)))


def test_the_documents_are_written_while_the_split_is_still_drawn(tmp_path, monkeypatch):
    ctx, ws = _fresh(tmp_path)
    documents_written = threading.Event()
    ws.watch(lambda name: documents_written.set() if name == documents.DOCUMENTS else None)
    real = prelude.split_of
    seen: dict[str, bool] = {}

    def held_split(*args, **kwargs):
        out = real(*args, **kwargs)
        # a card that waited for the split never writes the documents: this times out
        seen["documents_first"] = documents_written.wait(HELD_FOR)
        return out

    monkeypatch.setattr(prelude, "split_of", held_split)
    _run(ctx, ws)
    assert seen["documents_first"] is True
    assert ws.get("data_card")["split"] is not None  # the split joined the card afterwards


def test_the_split_is_in_the_card_when_the_screening_of_the_prelude_begins(tmp_path, monkeypatch):
    ctx, ws = _fresh(tmp_path)
    seen: list[Any] = []
    real = screen.start_background

    def watched(workspace, compute):
        seen.append((workspace.get("data_card") or {}).get("split"))
        real(workspace, compute)

    monkeypatch.setattr(screen, "start_background", watched)
    _run(ctx, ws)
    screen.settle(ctx, ws)
    assert len(seen) == 1 and seen[0] is not None


def test_the_description_reads_no_field_of_the_split(tmp_path):
    ctx, ws = prepared(tmp_path)
    card = copy.deepcopy(ws.get("data_card"))
    assert card["split"] is not None  # control: the card holds a split
    names = [v["name"] for v in card["variables"]][:3]
    with_split = describe.batch_request(ctx, None, card, names, "")
    without = describe.batch_request(ctx, None, {**card, "split": None}, names, "")
    assert with_split["task"] == without["task"]


def test_the_description_keeps_a_split_that_joins_the_card_while_the_model_answers(
    tmp_path, monkeypatch
):
    ctx, ws = prepared(tmp_path)
    drawn = ws.get("data_card")["split"]
    ws.put("data_card", {**ws.get("data_card"), "split": None}, Actor.code)  # not joined yet

    def joins_while_the_model_answers(ctx, client, card, batches, notes, logs):
        ws.update("data_card", lambda held: {**held, "split": drawn}, Actor.code)

    monkeypatch.setattr(describe, "describe_batches", joins_while_the_model_answers)
    monkeypatch.setattr(describe, "dataset_fields", lambda *args: None)
    monkeypatch.setattr(dictionary, "with_lead_feedback", lambda notes, ctx: notes)
    ctx.llm = lambda role: None
    with bound_workspace(ws):
        dictionary._describe_columns(ctx, dictionary.DescribeArgs())
    assert ws.get("data_card")["split"] == drawn
