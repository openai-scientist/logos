"""A requirement of the question map that the data meet with several columns (a block of
inputs) keeps each column: its rows are recorded one by one and handed on one by one, never all
under the column written last."""

from __future__ import annotations

from logos_contract.handoff_decisions import QUESTION_COLUMN

from logos_dataset import handoff, ledger
from logos_dataset.workspace import dictionary_of, put
from tests.support import call, meanings, prepared

QUESTION = "How does the work setting relate to job satisfaction?"
BLOCK = ["RemoteWork", "YearsCode"]


def _mapped(tmp_path):
    ctx, ws = prepared(tmp_path)
    meanings(ws)
    put(
        ws,
        "dictionary",
        [{**r, "key_confirmed": True} if r["role"] == "key" else r for r in dictionary_of(ws)],
    )
    done = call(
        ctx,
        ws,
        "map_question",
        question=QUESTION,
        requirements=[
            {"label": "setting", "kind": "exposure", "columns": BLOCK, "coverage": "exact"},
            {
                "label": "satisfaction",
                "kind": "outcome",
                "columns": ["JobSat"],
                "coverage": "exact",
            },
        ],
    )
    assert "error" not in done, done
    return ctx, ws


def test_each_column_of_a_block_is_recorded_and_handed_on_as_its_own(tmp_path):
    _, ws = _mapped(tmp_path)
    rows = handoff.build_snapshot(ws).model_dump(mode="json")["question_map"]
    exposure = [r["column"] for r in rows if r["kind"] == "exposure"]
    assert exposure == BLOCK
    subjects = {
        r.subject
        for r in ledger.held(ws)
        if r.kind == QUESTION_COLUMN and r.subject.startswith("exposure:")
    }
    assert subjects == {f"exposure:setting#{c}" for c in BLOCK}


def test_a_requirement_of_one_column_keeps_the_subject_of_its_requirement(tmp_path):
    _, ws = _mapped(tmp_path)
    subjects = {
        r.subject
        for r in ledger.held(ws)
        if r.kind == QUESTION_COLUMN and r.subject.startswith("outcome:")
    }
    assert subjects == {"outcome:satisfaction"}


def test_the_outcome_question_names_every_column_of_a_short_block_exposure(tmp_path):
    from logos_dataset.tools.question import _exposure_shown

    _, ws = _mapped(tmp_path)
    shown = _exposure_shown(ws)
    assert all(c in shown for c in BLOCK) and "2 columns" in shown and "more" not in shown


#: The first-semester record of a dropout study: one exposure the data meet with six columns.
FIRST_SEMESTER = [
    f"Curricular units 1st sem ({x})"
    for x in ("credited", "enrolled", "evaluations", "approved", "grade", "without evaluations")
]


def test_the_outcome_gate_keeps_the_outcome_and_the_whole_block_within_its_length(tmp_path):
    import io

    import pandas as pd
    from logos_engine.ask_text import ASK_MAX_CHARS, IN_REPORT, capped
    from logos_engine.harness import bound_workspace

    from logos_dataset.tools.question import OutcomeArgs, _describe_outcome
    from tests.fixtures import pair

    frame = pd.read_csv(io.BytesIO(pair.primary_csv()))
    for n, name in enumerate(FIRST_SEMESTER):
        frame[name] = [(i + n) % 7 for i in range(len(frame))]
    ctx, ws = prepared(tmp_path, primary=frame.to_csv(index=False).encode())
    meanings(ws)
    # An outcome read at the length a model reads one (a live run's was this long).
    read = (
        "How satisfied the respondent is with their current job, on a scale from 1 to 10, as "
        "they rated it in the survey; a blank where the question was skipped or not shown, "
        "which happens for people not employed at the time of the survey."
    )
    put(
        ws,
        "dictionary",
        [
            {**r, "key_confirmed": True}
            if r["role"] == "key"
            else {**r, "meaning": read}
            if r["column"] == "JobSat"
            else r
            for r in dictionary_of(ws)
        ],
    )
    done = call(
        ctx,
        ws,
        "map_question",
        question=QUESTION,
        requirements=[
            {
                "label": "First-semester academic record",
                "kind": "exposure",
                "columns": FIRST_SEMESTER,
                "coverage": "exact",
            },
            {
                "label": "satisfaction",
                "kind": "outcome",
                "columns": ["JobSat"],
                "coverage": "exact",
            },
        ],
    )
    assert "error" not in done, done
    with bound_workspace(ws):
        said = _describe_outcome(OutcomeArgs(column="JobSat"))
    prompt = f"Decision: Choose the outcome column of your study.\nThe data shows: {said}"
    shown = capped(prompt, ASK_MAX_CHARS, IN_REPORT)
    assert "JobSat" in shown and "Filled in" in shown
    # The block is named with how many columns it has, its first ones, and where the rest are.
    assert "First-semester academic record (6 columns: " in shown, shown
    assert all(c in shown for c in FIRST_SEMESTER[:4]) and "and 2 more" in shown


def test_the_outcome_question_names_each_exposure_of_a_two_block_question(tmp_path):
    from logos_dataset.tools.question import _exposure_shown

    ctx, ws = prepared(tmp_path)
    meanings(ws)
    put(
        ws,
        "dictionary",
        [{**r, "key_confirmed": True} if r["role"] == "key" else r for r in dictionary_of(ws)],
    )
    done = call(
        ctx,
        ws,
        "map_question",
        question=QUESTION,
        requirements=[
            {"label": "known at entry", "kind": "exposure", "columns": BLOCK, "coverage": "exact"},
            {"label": "added later", "kind": "exposure", "columns": ["Pay"], "coverage": "exact"},
            {
                "label": "satisfaction",
                "kind": "outcome",
                "columns": ["JobSat"],
                "coverage": "exact",
            },
        ],
    )
    assert "error" not in done, done
    shown = _exposure_shown(ws)
    assert shown.startswith("The exposures are known at entry (2 columns: ")
    assert "added later (column Pay, exact)" in shown
