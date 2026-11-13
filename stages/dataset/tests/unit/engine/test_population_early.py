"""Who the question is about is asked by the prelude, right after the card about the words and
before any map: the options come from the labels of the columns and the researcher's own
question, the answer is stored, and the map takes it when it is stored."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from logos_contract.runs import InteractionMode
from logos_engine.context import Answer
from logos_engine.harness import Workspace, bound_workspace
from logos_engine.harness.schedule import Scheduler, chain

from logos_dataset import confirmations, population, screen, words
from logos_dataset.prelude import PRELUDE_UNITS
from logos_dataset.settings import DatasetSettings
from logos_dataset.workspace import question_rows
from tests import support
from tests.fakes import case_params
from tests.fixtures import pair
from tests.support import StubCtx, asks, call, meanings, prepared

PEOPLE = "How does the work setting relate to job satisfaction among employed people?"
NOBODY = "How does the work setting relate to job satisfaction?"
EXPOSURE = {"label": "e", "kind": "exposure", "columns": ["RemoteWork"], "coverage": "exact"}
OUTCOME = {"label": "o", "kind": "outcome", "columns": ["JobSat"], "coverage": "exact"}
GUESS = {"label": "who", "kind": "population", "columns": ["Employment"], "coverage": "proxy"}
MAP_ROWS = [
    {"kind": "exposure", "requirement": "e", "column": "RemoteWork", "note": ""},
    {"kind": "outcome", "requirement": "o", "column": "JobSat", "note": ""},
]


class Paused(Exception):
    """The run stopped while a question was open."""


class Researcher:
    """The engine's ``ask`` as a stored position: a question is matched with the answer stored at
    its position and text, so a rerun gets it back with no second gate. ``script`` says what
    each gate that opens does (``answer`` or ``pause``); ``pick`` is the option id the
    researcher chooses (the recommended one when none)."""

    def __init__(self, script: list[str] | None = None, pick: str | None = None) -> None:
        self.script, self.pick = list(script or []), pick
        self.entries: list[dict[str, Any]] = []
        self.position = 0
        self.calls: list[str] = []
        self.gates: list[str] = []

    def rerun(self) -> None:
        self.position = 0

    def __call__(self, question, options, recommended, why, *, header="", counted=True, **_):
        n, self.position = self.position, self.position + 1
        self.calls.append(question)
        if n >= len(self.entries) or self.entries[n]["question"] != question:
            self.entries[n:] = [{"question": question, "answer": None}]
        entry = self.entries[n]
        if entry["answer"] is None:
            self.gates.append(question)
            if (self.script.pop(0) if self.script else "answer") == "pause":
                raise Paused
            if population.QUESTION in question:
                chosen = self.pick or recommended
            else:
                chosen = confirmations.KEEP_ALL
            entry["answer"] = Answer(option_id=chosen, label=chosen, text="", by="researcher")
        return entry["answer"]


def _frame(extra: bool = False) -> pd.DataFrame:
    frame = pair.primary_frame()
    return frame.assign(EmployedStatus=lambda f: f["Employment"]) if extra else frame


def _with_words(frame: pd.DataFrame) -> bytes:
    """The table with two text columns that hold the word ``None`` in many rows: the researcher is
    asked what it means."""
    rows = range(len(frame))
    frame = frame.assign(
        Pets=["None" if i % 3 == 0 else ("cat" if i % 2 else "dog") for i in rows],
        Diet=["None" if i % 4 == 0 else ("meat" if i % 2 else "veg") for i in rows],
    )
    return frame.to_csv(index=False).encode()


def _fresh(
    folder: Path,
    question: str | None = PEOPLE,
    primary: bytes | None = None,
    away: bool = False,
    kind: str = "explain",
) -> tuple[StubCtx, Any]:
    """A run before its prelude, on the small survey file."""
    folder.mkdir(parents=True, exist_ok=True)
    content = primary or pair.primary_csv()
    own = support.input_file(folder, "in-primary", "survey_2025.csv", content)
    params = {
        **case_params(question, kind=kind, intent="Understand what drives developer satisfaction"),
        "dataset": {"original_filename": "survey_2025.csv", "name": "Survey 2025"},
    }
    ctx = StubCtx(DatasetSettings(split_effect_size=0.5), params, [own])
    if away:
        ctx.request.interaction_mode = InteractionMode.auto
    return ctx, Workspace(ctx)  # type: ignore[arg-type]


def _units(ctx: Any, ws: Any) -> None:
    with bound_workspace(ws):
        asyncio.run(Scheduler(ctx, ws, 2).run(chain(PRELUDE_UNITS)))
        screen.settle(ctx, ws)


def _who(ws: Any) -> list[dict[str, Any]]:
    return [r for r in question_rows(ws) if r["kind"] == "population"]


def _map(ctx: Any, ws: Any, question: str = PEOPLE) -> Any:
    asks(ws, question)
    return call(ctx, ws, "map_question", question=question, requirements=[EXPOSURE, OUTCOME, GUESS])


# -- the options before a map --


def test_the_labels_of_a_column_that_share_a_word_with_the_question_are_offered_before_a_map(
    tmp_path,
):
    _, ws = prepared(tmp_path, validation=False)
    variables = ws.get("data_card")["variables"]
    employed = int((_frame()["Employment"] == "Employed").sum())
    other = len(_frame()) - employed
    offered = population.offers_in(variables, PEOPLE)
    # "employed" sits in "Not employed" too: each label is its own option, never merged with it
    assert [o["label"] for o in offered] == [
        f"Employment = Employed ({employed} rows)",
        f"Employment = Not employed ({other} rows)",
    ]
    # control: a question with no word of a label offers nothing
    assert population.offers_in(variables, NOBODY) == []


def test_a_column_named_like_the_question_is_not_offered_before_a_map_but_is_after_it(tmp_path):
    _, ws = prepared(tmp_path, validation=False, primary=_frame(True).to_csv(index=False).encode())
    variables = ws.get("data_card")["variables"]
    before = population.matches_in(variables, PEOPLE, [])
    after = population.matches_in(variables, PEOPLE, MAP_ROWS)
    # the same labels in both columns: before a map the name "EmployedStatus" says it carries what
    # the question asks about; the map says it does not
    assert [m[1] for m in before] == ["Employment"]
    assert [m[1] for m in after] == ["EmployedStatus", "Employment"]
    # control: the columns that carry the exposure and the outcome are named like the question
    assert not {"RemoteWork", "JobSat"} & {m[1] for m in before}


def test_the_question_of_a_run_that_looks_for_its_own_is_none_before_the_map(tmp_path):
    _, ws = prepared(tmp_path, validation=False, kind="explore_dataset")
    with bound_workspace(ws):
        assert population.question_of(ws) is None
    (tmp_path / "asked").mkdir()
    _, ws = prepared(tmp_path / "asked", validation=False)
    with bound_workspace(ws):
        assert population.question_of(ws) == NOBODY


# -- what an earlier answer stands for --


def _offered(*levels: str) -> list[dict[str, Any]]:
    return [
        {"id": f"c{i}", "column": "Employment", "levels": [v], "label": v}
        for i, v in enumerate(levels, 1)
    ]


def _stored(offered: list[dict[str, Any]], column: str | None, level: str, early: bool):
    return {
        "offered": population.key_of(offered),
        "column": column,
        "levels": None if column is None else [level],
        "by": "researcher",
        "early": early,
    }


def test_an_answer_stands_for_the_offers_it_was_given_for_and_an_early_one_while_its_choice_stays():
    both = _offered("Employed", "Not employed")
    only = _offered("Employed")
    assert not population.stands(None, both)
    assert population.stands(_stored(both, "Employment", "Employed", False), both)
    # other offers: an answer given with a map is asked again, one given before it stands while
    # the choice is still offered
    assert not population.stands(_stored(both, "Employment", "Employed", False), only)
    assert population.stands(_stored(both, "Employment", "Employed", True), only)
    assert not population.stands(_stored(both, "Employment", "Not employed", True), only)
    # everyone is a choice every offer has
    assert population.stands(_stored(both, None, "", True), only)


# -- the prelude asks it --


def test_the_researcher_is_asked_who_the_question_is_about_before_any_map_and_it_is_stored(
    tmp_path,
):
    ctx, ws = _fresh(tmp_path)
    ctx.ask = researcher = Researcher()
    _units(ctx, ws)
    [asked] = researcher.calls
    assert population.QUESTION in asked and PEOPLE in asked
    assert question_rows(ws) == []  # no map exists when it is asked
    stored = ws.get(population.ANSWER)
    assert (stored["column"], stored["levels"], stored["by"], stored["early"]) == (
        "Employment",
        ["Employed"],
        "researcher",
        True,
    )


def test_a_table_with_no_label_of_the_question_is_asked_nothing(tmp_path):
    ctx, ws = _fresh(tmp_path, NOBODY)
    ctx.ask = researcher = Researcher()
    _units(ctx, ws)
    assert researcher.calls == [] and ws.get(population.ANSWER) is None


def test_a_run_that_looks_for_its_own_question_asks_nothing_early(tmp_path):
    ctx, ws = _fresh(tmp_path, None, kind="explore_dataset")
    ctx.ask = researcher = Researcher()
    _units(ctx, ws)
    assert researcher.calls == [] and ws.get(population.ANSWER) is None


def test_a_researcher_who_is_away_is_asked_nothing_and_the_first_option_stands_by_code(tmp_path):
    ctx, ws = _fresh(tmp_path, away=True)
    ctx.ask = researcher = Researcher()
    _units(ctx, ws)
    assert researcher.calls == []
    assert any(population.QUESTION in q for q in ctx.assumed)
    stored = ws.get(population.ANSWER)
    assert (stored["column"], stored["levels"], stored["by"]) == (
        "Employment",
        ["Employed"],
        "code",
    )


def test_the_card_about_the_words_comes_first_and_the_question_about_who_after_it(tmp_path):
    ctx, ws = _fresh(tmp_path, primary=_with_words(_frame()))
    ctx.ask = researcher = Researcher()
    _units(ctx, ws)
    [card, who] = researcher.calls
    assert "Pets" in card and population.QUESTION not in card
    assert population.QUESTION in who
    assert words.open_words(ws) == []  # the card was written at the end of the prelude
    assert ws.get(population.ANSWER)["column"] == "Employment"


# -- the map takes the answer --


def test_a_map_stored_later_takes_the_answer_given_before_it_and_nothing_is_asked_again(tmp_path):
    ctx, ws = _fresh(tmp_path)
    ctx.ask = researcher = Researcher(pick="c2")  # the second label: "Not employed"
    _units(ctx, ws)
    meanings(ws)
    _map(ctx, ws)  # the model's row is a guess with no level
    [row] = _who(ws)
    assert (row["column"], row["levels"], row["coverage"], row["coverage_by"]) == (
        "Employment",
        ["Not employed"],
        "exact",
        "researcher",
    )
    with bound_workspace(ws):
        assert population.pending(ws) is None  # the tool of the loop has nothing left to ask
    assert len(researcher.calls) == 1


def test_everyone_in_the_table_leaves_no_population_row_when_the_map_comes(tmp_path):
    ctx, ws = _fresh(tmp_path)
    ctx.ask = Researcher(pick=population.EVERYONE)
    _units(ctx, ws)
    assert ws.get(population.ANSWER)["column"] is None
    meanings(ws)
    _map(ctx, ws)
    assert _who(ws) == []  # the model's guess is gone and nothing narrows the question


def test_a_map_that_offers_other_columns_than_the_early_answer_asks_again_in_the_loop(tmp_path):
    ctx, ws = _fresh(tmp_path, primary=_frame(True).to_csv(index=False).encode())
    ctx.ask = Researcher()
    _units(ctx, ws)
    assert ws.get(population.ANSWER)["column"] == "Employment"
    meanings(ws)
    _map(ctx, ws)
    with bound_workspace(ws):
        # the map names no EmployedStatus: its labels lead the offers now, and Employment is not one
        offered = population.pending(ws)
    assert offered is not None and offered[0]["column"] == "EmployedStatus"


# -- a run that stops with the question open --


def test_a_run_that_stops_at_the_open_question_asks_it_again_once_and_never_twice(tmp_path):
    ctx, ws = _fresh(tmp_path, primary=_with_words(_frame()))
    ctx.ask = researcher = Researcher(["answer", "pause", "answer"])

    # run 1: the card is answered, the question about who is open and the run stops
    with pytest.raises(Paused):
        _units(ctx, ws)
    assert ws.get(population.ANSWER) is None
    assert confirmations.recorded(ws) == {"answers": [], "asked": []}

    # run 2: the card comes back with its stored answer and no gate; the question gets its answer
    researcher.rerun()
    _units(ctx, ws)
    [card, who] = researcher.gates[:2]
    assert researcher.gates == [card, who, who]  # the card opened one gate, the question two
    assert len(researcher.calls) == 4
    assert ws.get(population.ANSWER)["by"] == "researcher"
    assert len(confirmations.recorded(ws)["answers"]) == 2

    # run 3: both are answered and written: nothing is asked
    researcher.rerun()
    _units(ctx, ws)
    assert len(researcher.calls) == 4
