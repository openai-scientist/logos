"""Who a question is about: the labels a model may name, the rows code counts for them, and what a
population column does not change."""

import pytest
from logos_engine.harness import bound_workspace

from logos_dataset import handoff
from logos_dataset.workspace import put, question_rows
from tests.fixtures import pair
from tests.support import asks, call, held_values, meanings, prepared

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


def _refusal(found):
    assert "error" in found, found
    return found["error"]


def test_a_label_the_column_does_not_hold_is_refused_and_the_real_labels_come_back(state):
    ctx, ws = state
    reason = _refusal(_map(ctx, ws, _who("Developer")))
    assert "Developer" in reason and "Employed" in reason and "Not employed" in reason
    assert question_rows(ws) == []
    assert _map(ctx, ws, _who("Employed"))["ok"]  # control: a label the column holds
    assert next(r for r in question_rows(ws) if r["kind"] == "population")["levels"] == ["Employed"]


def test_a_population_covered_exactly_must_say_who_it_is(state):
    ctx, ws = state
    assert "levels" in _refusal(_map(ctx, ws, _who()))
    assert "levels" in _refusal(_map(ctx, ws, _who(coverage="derived")))
    assert _map(ctx, ws, _who(coverage="proxy"))["ok"]  # control: a proxy claims less


def test_a_population_nobody_can_name_stays_a_gap(state):
    ctx, ws = state
    gap = {"label": "developers", "kind": "population", "columns": [], "coverage": "gap"}
    assert _map(ctx, ws, gap)["ok"]
    assert "one column" in _refusal(_map(ctx, ws, {**gap, "levels": ["Employed"]}))


@pytest.mark.parametrize("kind", ["outcome", "covariate"])
def test_only_a_population_or_an_exposure_names_levels(state, kind):
    ctx, ws = state
    named = {"label": "x", "kind": kind, "columns": ["Education"], "coverage": "exact"}
    assert "only" in _refusal(_map(ctx, ws, {**named, "levels": ["Other"]}))
    assert _map(ctx, ws, named)["ok"]  # control: the same requirement without levels


def test_levels_belong_to_one_column(state):
    ctx, ws = state
    both = {**_who("Employed"), "columns": ["Employment", "Education"]}
    assert "one column" in _refusal(_map(ctx, ws, both))


def test_an_outcome_cannot_say_who_the_question_is_about(state):
    ctx, ws = state
    assert "outcome" in _refusal(_map(ctx, ws, _who("5", column="JobSat")))


def test_a_column_that_lists_no_levels_cannot_be_named_by_levels(state):
    ctx, ws = state
    assert "no levels" in _refusal(_map(ctx, ws, _who("3", column="Bonus")))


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


def test_a_map_with_no_levels_has_no_population_counts(state):
    ctx, ws = state
    assert "population" not in _map(ctx, ws)


def _with_blanks(tmp_path, blanks_every=3):
    frame = pair.primary_frame()
    frame.loc[frame.index % blanks_every == 0, "Education"] = ""
    ctx, ws = prepared(tmp_path, validation=False, primary=frame.to_csv(index=False).encode())
    meanings(ws)
    return ctx, ws, frame


def test_a_blank_population_cell_does_not_make_a_row_incomplete(tmp_path):
    ctx, ws, frame = _with_blanks(tmp_path)
    filled = int((frame["RemoteWork"].ne("") & frame["JobSat"].ne("")).sum())
    assert _map(ctx, ws, _who("Other", column="Education"))["ok"]
    assert ws.get("split")["n_complete"] == filled


def test_a_blank_covariate_cell_still_makes_a_row_incomplete(tmp_path):
    ctx, ws, frame = _with_blanks(tmp_path)
    needed = frame["RemoteWork"].ne("") & frame["JobSat"].ne("") & frame["Education"].ne("")
    covariate = {"label": "c", "kind": "covariate", "columns": ["Education"], "coverage": "exact"}
    assert _map(ctx, ws, covariate)["ok"]
    assert ws.get("split")["n_complete"] == int(needed.sum())


def test_a_column_that_is_a_covariate_too_stays_in_the_complete_rows(tmp_path):
    ctx, ws, frame = _with_blanks(tmp_path)
    needed = frame["RemoteWork"].ne("") & frame["JobSat"].ne("") & frame["Education"].ne("")
    covariate = {"label": "c", "kind": "covariate", "columns": ["Education"], "coverage": "exact"}
    assert _map(ctx, ws, covariate, _who("Other", column="Education"))["ok"]
    assert ws.get("split")["n_complete"] == int(needed.sum())


PEOPLE = "How does the work setting relate to job satisfaction among employed people?"


def _facts(ws):
    from logos_dataset.population import population_facts

    return population_facts(ws)


def test_the_researcher_is_shown_the_counts_of_the_population_and_of_each_candidate_column(state):
    ctx, ws = state
    frame = pair.primary_frame()
    employed = int((frame["Employment"] == "Employed").sum())
    _map(ctx, ws, _who("Employed"), question=PEOPLE)
    done = int(
        (
            (frame["Employment"] == "Employed")
            & frame["RemoteWork"].ne("")
            & frame["JobSat"].ne("")
        ).sum()
    )
    population, candidates = _facts(ws)
    assert population == (
        f"Accepting confirms the question is about Employment = Employed: {employed} of "
        f"{len(frame)} rows of the table, {done} of them complete on the question; the table keeps "
        "every row."
    )
    assert candidates == (
        f"Columns with a label from your question: Employment (Employed {employed}, "
        f"Not employed {len(frame) - employed})."
    )


def test_the_counts_of_the_population_come_right_after_the_head_of_the_verdict(state, monkeypatch):
    from logos_dataset.tools import fitness

    ctx, ws = state
    _map(ctx, ws, _who("Employed"), question=PEOPLE)
    shown = _facts(ws)
    monkeypatch.setattr(fitness, "verdict_lines", lambda _: ["The verdict:", "- a limit"])
    assert fitness.end_of_stage_lines(ws) == [
        "The verdict:",
        *[f"- {fact}" for fact in shown],
        "- a limit",
    ]
    monkeypatch.setattr(fitness, "verdict_lines", lambda _: [])  # no verdict: nothing to answer for
    assert fitness.end_of_stage_lines(ws) == []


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


def test_the_counts_and_the_lines_do_not_depend_on_the_order_of_rows_or_columns(tmp_path):
    frame = pair.primary_frame().assign(Status=lambda f: f["Employment"])  # a tie on the counts
    base = _counted(tmp_path / "a", frame)
    assert _counted(tmp_path / "again", frame) == base  # the same input gives the same answer
    shuffled = frame.sample(frac=1, random_state=7).reset_index(drop=True)
    assert _counted(tmp_path / "rows", shuffled) == base
    assert _counted(tmp_path / "columns", frame[frame.columns[::-1]]) == base
    assert "Employment (" in base[0][1] and "Status (" in base[0][1]  # control: both are listed


def test_a_column_the_map_already_uses_for_the_answer_is_no_candidate_for_the_population(state):
    ctx, ws = state
    question = "How does the remote setting relate to job satisfaction among employed people?"
    _map(ctx, ws, _who("Employed"), question=question)
    [_, candidates] = _facts(ws)
    assert "Employment (" in candidates and "RemoteWork" not in candidates
    # control: the word does match a level of that column, which would list it if it were free
    assert any(v.lower() == "remote" for v in held_values(ws, "RemoteWork"))


def test_a_question_with_no_word_of_a_column_label_lists_no_candidate(state):
    ctx, ws = state
    _map(ctx, ws, _who("Employed"))
    assert len(_facts(ws)) == 1 and _facts(ws)[0].startswith("Accepting confirms")


def test_a_map_with_no_population_levels_has_no_population_line(state):
    ctx, ws = state
    _map(ctx, ws, question=PEOPLE)
    assert [f for f in _facts(ws) if f.startswith("Accepting confirms")] == []
    assert any(f.startswith("Columns with a label") for f in _facts(ws))  # control: candidates


THREE = ["Remote", "Hybrid", "In-person"]


def _four_levels(tmp_path, extra=True):
    """The work setting with a fourth answer the question does not name, in every tenth row."""
    frame = pair.primary_frame()
    if extra:
        frame.loc[(frame.index % 10 == 0) & (frame["RemoteWork"] != ""), "RemoteWork"] = (
            "Your choice"
        )
    ctx, ws = prepared(tmp_path, validation=False, primary=frame.to_csv(index=False).encode())
    meanings(ws)
    return ctx, ws


def _setting(coverage, levels=THREE):
    exposure = {"label": "e", "kind": "exposure", "columns": ["RemoteWork"], "coverage": coverage}
    return {**exposure, "levels": levels}


def test_a_column_with_a_level_the_question_does_not_name_cannot_be_exact(tmp_path):
    ctx, ws = _four_levels(tmp_path)
    reason = _refusal(_map(ctx, ws, exposure=_setting("exact")))
    assert "Your choice" in reason and "derived" in reason
    assert question_rows(ws) == []
    assert _map(ctx, ws, exposure=_setting("derived"))["ok"]  # control: a recode is derived


def test_a_derived_column_names_the_levels_it_could_not_place_in_a_plan_requirement(tmp_path):
    from logos_dataset import derived

    ctx, ws = _four_levels(tmp_path)
    _map(ctx, ws, exposure=_setting("derived"))
    [needed] = ws.get("plan_requirements")
    assert needed["column"] == "RemoteWork" and "Your choice" in needed["what"]
    put(ws, "source_attributes", {"sampling": "census", "represents": "yes", "confirmed": True})
    assert "plan_requirement" in derived.verdict(ws)[2]
    _map(ctx, ws)  # a map that no longer recodes the column drops the requirement
    assert ws.get("plan_requirements") == []


def test_a_column_whose_levels_are_all_named_stays_exact_with_no_requirement(tmp_path):
    ctx, ws = _four_levels(tmp_path, extra=False)
    assert _map(ctx, ws, exposure=_setting("exact"))["ok"]
    assert ws.get("plan_requirements") == []


def test_a_column_cannot_define_the_population_twice(state):
    ctx, ws = state
    again = _who("Not employed", label="not employed")
    assert "once" in _refusal(_map(ctx, ws, _who("Employed"), again))
