"""The brief and the data card as inputs: what is read and what is refused."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from logos_contract.artifacts import DATASET_BRIEF
from logos_engine import StepError

from logos_hypothesis.dataset_inputs import read_dataset
from logos_hypothesis.kit import DATASET_RULE, read_job
from tests.fixtures.dataset import (
    OBJECTIVE,
    DatasetFiles,
    FakeRun,
    brief_dict,
    card_dict,
    run_with,
)

TOPIC = "Effect of sleep duration on exam performance in university students"


def research_case(**overrides: Any) -> dict[str, Any]:
    """A settled research case as the Platform sends it in ``inputs.params.case``."""
    case: dict[str, Any] = {
        "status": "settled",
        "intent": {"kind": "explain", "text": "Understand what drives exam performance"},
        "problem": {"text": TOPIC},
        "domains": ["education", "psychology"],
    }
    return {**case, **overrides}


def test_both_inputs_make_a_context(tmp_path: Path) -> None:
    ctx = read_dataset(run_with(tmp_path, DatasetFiles.make()))
    assert ctx is not None
    assert ctx.brief is not None and ctx.brief.chosen.text == OBJECTIVE
    assert ctx.card.title == "Remote work survey"


def test_no_input_is_no_dataset(tmp_path: Path) -> None:
    assert read_dataset(FakeRun(tmp_path, {})) is None


def test_the_brief_alone_is_refused(tmp_path: Path) -> None:
    with pytest.raises(StepError) as err:
        read_dataset(FakeRun(tmp_path, {DATASET_BRIEF: DatasetFiles.make().brief}))
    assert err.value.code == "INVALID_PARAMS"


def test_the_card_alone_makes_a_context_without_a_brief(tmp_path: Path) -> None:
    ctx = read_dataset(run_with(tmp_path, DatasetFiles.make(), brief=False))
    assert ctx is not None and ctx.brief is None


def test_a_brief_for_another_card_is_refused(tmp_path: Path) -> None:
    files = DatasetFiles.make()
    other = json.dumps({**card_dict(), "title": "Another survey"}).encode()
    with pytest.raises(StepError, match="another data card") as err:
        read_dataset(run_with(tmp_path, DatasetFiles(other, files.brief)))
    assert err.value.code == "INVALID_PARAMS"


def test_an_invalid_card_is_refused(tmp_path: Path) -> None:
    broken = json.dumps({**card_dict(), "n_columns": 99}).encode()
    brief = json.dumps(brief_dict(broken)).encode()
    with pytest.raises(StepError, match="not valid"):
        read_dataset(run_with(tmp_path, DatasetFiles(broken, brief)))


def _job_ctx(tmp_path: Path, case: dict | None = None, **params):
    run = run_with(tmp_path, DatasetFiles.make())
    run.params = {"case": research_case(**(case or {})), **params}
    run.request = SimpleNamespace(inputs=SimpleNamespace(feedback=[]))
    return run


def test_a_dataset_run_takes_the_case_problem_not_the_brief_objective(tmp_path: Path) -> None:
    job = read_job(_job_ctx(tmp_path, {"domains": []}, guidance=["go"]))
    assert job.topic == TOPIC and job.topic != OBJECTIVE
    # no domains in the case: the brief supplies them; the rule and the lead line follow
    assert job.domains == ("psychology",)
    assert job.constraints == (DATASET_RULE, "Research lead: go")
    # the domains of the case win over the domains of the brief
    job = read_job(_job_ctx(tmp_path, {"domains": ["education"]}))
    assert job.domains == ("education",) and job.dataset is not None


def test_the_case_constraints_come_first(tmp_path: Path) -> None:
    case = {"constraints": ["Use public data only"]}
    job = read_job(_job_ctx(tmp_path, case, guidance=["go"]))
    assert (
        job.constraints[0] == "Use public data only" and job.constraints[-1] == "Research lead: go"
    )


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


def test_a_dataset_run_without_brief_uses_the_case_problem(tmp_path: Path) -> None:
    run = _job_ctx(tmp_path, {"domains": []})
    run._inputs.pop(DATASET_BRIEF)
    job = read_job(run)
    assert job.dataset is not None and job.dataset.brief is None
    assert job.topic == TOPIC and job.domains == ()
    assert job.constraints == (DATASET_RULE,)
