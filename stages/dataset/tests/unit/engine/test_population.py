"""Who a question is about: the labels a model may name, the rows code counts for them, and what a
population column does not change."""

import pytest
from logos_engine.harness import bound_workspace

from logos_dataset import handoff
from tests.fixtures import pair
from tests.support import asks, call, meanings, prepared

EXPOSURE = {"label": "e", "kind": "exposure", "columns": ["RemoteWork"], "coverage": "exact"}
OUTCOME = {"label": "o", "kind": "outcome", "columns": ["JobSat"], "coverage": "exact"}
QUESTION = "How does the work setting relate to job satisfaction?"


def _who(*levels, column="Employment", coverage="exact", label="employed"):
    found = {"label": label, "kind": "population", "columns": [column], "coverage": coverage}
    return {**found, "levels": list(levels)} if levels else found


@pytest.fixture
def state(tmp_path):
    ctx, ws = prepared(tmp_path, validation=False)
    meanings(ws)
    return ctx, ws


def _map(ctx, ws, *requirements, question=QUESTION, exposure=EXPOSURE):
    asks(ws, question)
    return call(
        ctx,
        ws,
        "map_question",
        question=question,
        requirements=[exposure, OUTCOME, *requirements],
    )


def test_code_counts_the_table_and_the_population(state):
    ctx, ws = state
    frame = pair.primary_frame()
    employed = frame[frame["Employment"] == "Employed"]
    answer = _map(ctx, ws, _who("Employed"))
    assert ws.get("split")["n_rows"] == len(frame)
    complete = int((employed["RemoteWork"].ne("") & employed["JobSat"].ne("")).sum())
    assert answer["population"] == [
        {
            "requirement": "employed",
            "column": "Employment",
            "levels": ["Employed"],
            "rows": len(employed),
            "complete": complete,
            "of_rows": len(frame),
        }
    ]
    with bound_workspace(ws):
        row = next(r for r in handoff.build_snapshot(ws).question_map if r["kind"] == "population")
    assert (row["levels"], row["n_population"], row["n_population_complete"]) == (
        ["Employed"],
        len(employed),
        complete,
    )
    assert row["n_table"] == len(frame)


PEOPLE = "How does the work setting relate to job satisfaction among employed people?"


def _facts(ws):
    from logos_dataset.population import population_facts

    return population_facts(ws)


def test_accepting_the_stage_confirms_the_population_it_showed_and_nothing_else(state):
    from logos_dataset.tools.fitness import accepted_at_the_end

    ctx, ws = state
    _map(ctx, ws, _who("Employed"), question=PEOPLE)
    by_kind = {r["kind"]: r["coverage_by"] for r in ws.get("question_map")}
    assert by_kind["population"] != "researcher"  # control: the map alone confirms nothing
    with bound_workspace(ws):
        accepted_at_the_end(ws)
    after = {r["kind"]: r["coverage_by"] for r in ws.get("question_map")}
    assert after["population"] == "researcher"
    assert after["exposure"] == by_kind["exposure"]
    assert after["outcome"] == by_kind["outcome"]


def _counted(tmp_path, frame):
    tmp_path.mkdir()
    ctx, ws = prepared(tmp_path, validation=False, primary=frame.to_csv(index=False).encode())
    meanings(ws)
    _map(ctx, ws, _who("Employed"), question=PEOPLE)
    return _facts(ws), ws.get("pair_complete")["population"], ws.get("split")["n_complete"]


@pytest.mark.parametrize(
    ("levels", "stored"),
    [
        (["Employed", "Not employed"], False),  # every observed level restricts no row
        (["Employed"], True),  # control: a strict subset of the levels is accepted
    ],
)
def test_a_population_that_lists_every_level_of_its_column_is_refused(state, levels, stored):
    ctx, ws = state
    answer = _map(ctx, ws, _who(*levels, coverage="proxy"), question=PEOPLE)
    assert ("error" not in answer) is stored
    kinds = [r["kind"] for r in ws.get("question_map") or []]
    assert ("population" in kinds) is stored
