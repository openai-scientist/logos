"""The outcome the researcher approved outlives the stage run: define_outcome keeps it for the
project, and a later stage run on the same file with the same question proposes it as theirs,
says so in the question, and still lets them choose another. Another question offers nothing."""

from __future__ import annotations

import hashlib
import json

from logos_contract.artifacts import ANSWER_KEPT, PROJECT_VIEWS, EarlierAnswer, ProjectViews
from logos_contract.runs import ArtifactRef
from logos_engine import InputFile
from logos_engine.harness import bound_workspace

from logos_dataset import items
from logos_dataset.case import earlier_outcome_of
from logos_dataset.prelude import prelude_intent
from logos_dataset.tools.question import OutcomeArgs, _describe_outcome
from tests.support import as_researcher, call, meanings, prepared

QUESTION = "How does the work setting relate to job satisfaction?"
KEPT = f"dataset.{ANSWER_KEPT}"


def _views(folder, *answers: EarlierAnswer) -> InputFile:
    body = ProjectViews(run_id="this-run", earlier_answers=list(answers))
    content = json.dumps(body.model_dump(mode="json", by_alias=True)).encode()
    path = folder / "views.json"
    path.write_bytes(content)
    ref = ArtifactRef(
        artifact_id="views",
        schema=PROJECT_VIEWS,
        version=1,
        sha256=hashlib.sha256(content).hexdigest(),
        download_url="http://platform.test/v",
    )
    return InputFile(ref=ref, path=path)


def _earlier(word: str, question: str = QUESTION) -> EarlierAnswer:
    return EarlierAnswer(
        topic="outcome",
        column="outcome",
        word=word,
        run_id="this-run",
        record_id="rec-1",
        question=question,
    )


def _started(tmp_path, *answers: EarlierAnswer):
    """A stage run whose prelude read the project views holding ``answers``."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    ctx, ws = prepared(tmp_path)
    if answers:
        ctx.inputs = [*ctx.inputs, _views(tmp_path, *answers)]
        with bound_workspace(ws):
            prelude_intent(ctx, ws)
    return ctx, ws


def _two_outcomes(ctx, ws) -> None:
    meanings(ws)
    result = call(
        ctx,
        ws,
        "map_question",
        question=QUESTION,
        requirements=[
            {
                "label": "setting",
                "kind": "exposure",
                "columns": ["RemoteWork"],
                "coverage": "exact",
            },
            {
                "label": "satisfaction",
                "kind": "outcome",
                "columns": ["JobSat"],
                "coverage": "exact",
            },
            {"label": "pay", "kind": "outcome", "columns": ["Pay"], "coverage": "exact"},
        ],
    )
    assert "error" not in result, result


def test_the_outcome_the_researcher_approved_is_kept_for_the_project(tmp_path):
    ctx, ws = _started(tmp_path / "a")
    _two_outcomes(ctx, ws)
    with as_researcher():
        assert "error" not in call(ctx, ws, "define_outcome", column="Pay")
    kept = [p for t, p, _ in ctx.emitted if t == KEPT]
    assert kept == [{"topic": "outcome", "column": "outcome", "word": "Pay", "question": QUESTION}]
    # positive control: an outcome no researcher approved is not kept as theirs
    ctx, ws = _started(tmp_path / "b")
    _two_outcomes(ctx, ws)
    assert "error" not in call(ctx, ws, "define_outcome", column="Pay")
    assert not [p for t, p, _ in ctx.emitted if t == KEPT]


def test_a_later_stage_run_proposes_the_researchers_outcome_and_says_whose_it_is(tmp_path):
    ctx, ws = _started(tmp_path, _earlier("Pay"))
    assert earlier_outcome_of(ws) == {
        "column": "Pay",
        "where": "earlier in this run",
        "run_id": "this-run",
        "record_id": "rec-1",
    }
    _two_outcomes(ctx, ws)
    assert items.question_call(ws) == ("define_outcome", OutcomeArgs(column="Pay"))
    with bound_workspace(ws):
        same = _describe_outcome(OutcomeArgs(column="Pay"))
        other = _describe_outcome(OutcomeArgs(column="JobSat"))
    said = "You approved Pay as the outcome of this same question on this file earlier in this run"
    assert f"{said}; approving keeps your answer." in same
    assert f"{said}; this proposes JobSat instead." in other


def test_positive_control_without_that_answer_two_outcomes_are_left_to_the_agent(tmp_path):
    ctx, ws = _started(tmp_path)
    _two_outcomes(ctx, ws)
    assert earlier_outcome_of(ws) is None and items.question_call(ws) is None
    with bound_workspace(ws):
        assert "You approved" not in _describe_outcome(OutcomeArgs(column="Pay"))


def test_positive_control_an_answer_to_another_question_offers_nothing(tmp_path):
    ctx, ws = _started(tmp_path, _earlier("Pay", "What drives the pay of developers?"))
    assert earlier_outcome_of(ws) is None
    _two_outcomes(ctx, ws)
    assert items.question_call(ws) is None
