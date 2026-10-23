"""The brief and the data card as inputs: what is read, what the model sees, what is refused."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from logos_contract.artifacts import DATASET_BRIEF, DATASET_DATA_CARD
from logos_engine import StepError

from logos_hypothesis.dataset_inputs import read_dataset
from logos_hypothesis.kit import DATASET_RULE, read_job
from tests.conftest import TOPIC, research_case
from tests.fixtures.dataset import (
    OBJECTIVE,
    DatasetFiles,
    FakeRun,
    brief_dict,
    card_dict,
    run_with,
)


def test_both_inputs_make_a_context(tmp_path: Path) -> None:
    ctx = read_dataset(run_with(tmp_path, DatasetFiles.make()))
    assert ctx is not None
    assert ctx.brief.objective.text == OBJECTIVE
    assert ctx.allowed == {"satisfaction", "remote", "tenure", "role", "shoe_size"}


def test_no_input_is_no_dataset(tmp_path: Path) -> None:
    assert read_dataset(FakeRun(tmp_path, {})) is None


@pytest.mark.parametrize("schema", [DATASET_BRIEF, DATASET_DATA_CARD])
def test_one_input_alone_is_refused(tmp_path: Path, schema: str) -> None:
    files = DatasetFiles.make()
    only = {schema: files.brief if schema == DATASET_BRIEF else files.card}
    with pytest.raises(StepError) as err:
        read_dataset(FakeRun(tmp_path, only))
    assert err.value.code == "INVALID_PARAMS"


def test_a_brief_for_another_card_is_refused(tmp_path: Path) -> None:
    files = DatasetFiles.make()
    other = json.dumps({**card_dict(), "title": "Another survey"}).encode()
    with pytest.raises(StepError, match="another data card") as err:
        read_dataset(run_with(tmp_path, DatasetFiles(other, files.brief)))
    assert err.value.code == "INVALID_PARAMS"


def test_an_invalid_card_is_refused(tmp_path: Path) -> None:
    files = DatasetFiles.make()
    broken = json.dumps({**card_dict(), "n_columns": 99}).encode()
    brief = json.dumps(brief_dict(broken)).encode()
    with pytest.raises(StepError, match="not valid"):
        read_dataset(run_with(tmp_path, DatasetFiles(broken, brief)))
    assert files  # the valid pair is unaffected


def test_the_block_shows_allowed_variables_only(tmp_path: Path) -> None:
    block = read_dataset(run_with(tmp_path, DatasetFiles.make())).block  # type: ignore[union-attr]
    assert "Remote work survey (200 rows; unit of observation: one respondent)" in block
    assert f"Objective: {OBJECTIVE}" in block
    assert "Chosen question Q1: Do remote workers report higher satisfaction?" in block
    assert "outcome: satisfaction" in block and "covariates: tenure" in block
    assert "Not measured in the dataset: commute time" in block
    assert "remote — Works remotely [nominal; single; 190 valid; levels: On site, Remote]" in block
    for hidden in ("respondent_id", "comment", "email"):
        assert hidden not in block


def test_the_cap_drops_variables_outside_the_question_first_and_last_first(
    tmp_path: Path,
) -> None:
    full = read_dataset(run_with(tmp_path, DatasetFiles.make())).block  # type: ignore[union-attr]
    capped = read_dataset(  # type: ignore[union-attr]
        run_with(tmp_path, DatasetFiles.make(), block_chars=len(full) - 10)
    ).block
    assert "shoe_size" not in capped  # the last variable, and not in the question
    assert "role —" in capped
    assert capped.endswith("… 1 more variables not shown")
    for kept in ("satisfaction —", "remote —", "tenure —"):
        assert kept in capped
    # a cap too small for the head keeps every variable of the question
    tiny = read_dataset(run_with(tmp_path, DatasetFiles.make(), block_chars=1)).block  # type: ignore[union-attr]
    assert "role —" not in tiny and "shoe_size" not in tiny
    assert all(f"{n} —" in tiny for n in ("satisfaction", "remote", "tenure"))
    assert tiny.endswith("… 2 more variables not shown")


def _job_ctx(tmp_path: Path, case: dict | None = None, **params):
    run = run_with(tmp_path, DatasetFiles.make())
    run.params = {"case": research_case(**(case or {})), **params}
    run.request = SimpleNamespace(inputs=SimpleNamespace(feedback=[]))
    run.profile = SimpleNamespace(domain=None)
    run.settings.prompt_domain = "ml"
    return run


def test_a_dataset_run_takes_the_case_problem_not_the_brief_objective(tmp_path: Path) -> None:
    job = read_job(_job_ctx(tmp_path, {"domains": []}, guidance=["go"]))
    assert job.topic == TOPIC and job.topic != OBJECTIVE
    # no domains in the case: the brief supplies them; the rules and the lead line follow
    assert job.domains == ("psychology",)
    assert job.constraints == (
        DATASET_RULE,
        "Not measured in the dataset: commute time",
        "Research lead: go",
    )
    # the domains of the case win over the domains of the brief
    job = read_job(_job_ctx(tmp_path, {"domains": ["education"]}))
    assert job.domains == ("education",) and job.dataset is not None


def test_the_case_constraints_come_first_and_the_case_is_kept(tmp_path: Path) -> None:
    case = {
        "constraints": ["Use public data only"],
        "context": "A pilot at two universities",
        "references": [{"citation": "Smith 2020, Sleep and exams", "note": "the key study"}],
        "charter": {
            "objectives": ["map the evidence"],
            "scope_out": ["graduate students"],
            "success_criteria": ["at least one testable claim"],
            "assumptions": ["students are adults"],
        },
    }
    job = read_job(_job_ctx(tmp_path, case, guidance=["go"]))
    assert (
        job.constraints[0] == "Use public data only" and job.constraints[-1] == "Research lead: go"
    )
    assert job.case.intent_kind == "explain" and job.case.context == "A pilot at two universities"
    assert job.case.assumptions == ("students are adults",)
    assert job.case.objectives == ("map the evidence",)
    assert job.case.scope_out == ("graduate students",)
    assert job.case.success_criteria == ("at least one testable claim",)
    assert [r.citation for r in job.case.references] == ["Smith 2020, Sleep and exams"]


def test_a_run_without_dataset_needs_a_settled_case(tmp_path: Path) -> None:
    run = _job_ctx(tmp_path)
    run._inputs = {}
    job = read_job(run)
    assert job.dataset is None and job.constraints == () and job.topic == TOPIC
    for bad, message in (
        ({}, "inputs.params.case is missing"),
        ({"case": research_case(status="draft")}, "is not settled"),
        ({"case": research_case(problem={"text": "sleep"})}, "case.problem.text is invalid"),
    ):
        run.params = bad
        with pytest.raises(StepError, match=message):
            read_job(run)


def test_dataset_block_shows_decisions_and_blank_means() -> None:
    from logos_contract.artifacts import DataCard, DatasetBrief

    from logos_hypothesis.dataset_inputs import build_block

    card = DataCard.model_validate(
        {
            **card_dict(),
            "decisions": [
                {
                    "question": "Is a blank tenure zero years?",
                    "variables": ["tenure"],
                    "option": "zero",
                    "label": "Blank = 0",
                    "by": "researcher",
                }
            ],
        }
    )
    card.variable("tenure").blank_means = "0"
    raw = card.model_dump_json().encode()
    brief = DatasetBrief.model_validate(brief_dict(raw))
    block = build_block(card, brief, ["tenure", "satisfaction"], 20_000)
    assert "Decisions:\n  Is a blank tenure zero years? -> Blank = 0 (researcher)" in block
    assert "; blank = 0]" in block


def test_the_block_shows_missing_codes_and_the_split(tmp_path: Path) -> None:
    card = card_dict()
    card["variables"][3]["missing_values"] = ["99", "-1"]
    card["split"] = {
        "seed": 4242,
        "exploration_fraction": 0.3,
        "n_exploration": 60,
        "n_confirmation": 140,
    }
    card_bytes = json.dumps(card).encode()
    brief = json.dumps(brief_dict(card_bytes)).encode()
    block = read_dataset(run_with(tmp_path, DatasetFiles(card_bytes, brief))).block  # type: ignore[union-attr]
    assert "missing codes: 99, -1" in block
    assert "seed 4242" in block and "exploration rows only before the plan is locked" in block


def test_a_brief_objective_that_differs_from_the_case_problem_is_labelled_superseded(
    tmp_path: Path,
) -> None:
    job = read_job(_job_ctx(tmp_path, {"version": 3}))  # the case problem is TOPIC, not OBJECTIVE
    lines = job.dataset.block.splitlines()
    assert f"Objective at the dataset stage (superseded by research case v3): {OBJECTIVE}" in lines
    assert f"Objective: {OBJECTIVE}" not in lines


def test_a_brief_objective_equal_to_the_case_problem_keeps_its_plain_line(tmp_path: Path) -> None:
    ctx = _job_ctx(tmp_path, {"problem": {"text": f"  {OBJECTIVE} "}})
    block = read_job(ctx).dataset.block
    assert f"Objective: {OBJECTIVE}" in block.splitlines() and "superseded" not in block
