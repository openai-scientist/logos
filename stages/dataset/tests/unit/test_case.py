"""The researcher's own objective, read from the draft case."""

from logos_contract.case import ResearchCase

from logos_dataset.case import objective_of


def _case(problem: dict | None) -> ResearchCase:
    return ResearchCase.model_validate(
        {
            "intent": {"kind": "explore_dataset", "text": "Look at the survey"},
            "problem": problem,
            "dataset_version_id": "dsv-1",
        }
    )


def test_a_researcher_problem_is_the_objective() -> None:
    case = _case({"text": "  Does remote work change satisfaction?  ", "source": "researcher"})
    assert objective_of(case) == "Does remote work change satisfaction?"


def test_a_problem_this_stage_proposed_is_not_the_researchers_objective() -> None:
    case = _case({"text": "Is tenure linked to salary?", "source": "dataset_proposed"})
    assert objective_of(case) is None


def test_no_problem_means_no_objective() -> None:
    assert objective_of(_case(None)) is None
