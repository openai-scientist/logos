"""A reviewer whose provider refused the request never counts as a review that found nothing."""

import asyncio
from types import SimpleNamespace

from management.workspace.model_errors import PROVIDER_ERROR, ended, is_provider_error
from management.workspace.readable import BY_ID, OBJECT_CHARS, REVIEW_CHARS, chars, fit_object
from management.workspace.review import ran

TOO_LONG = "[Error] Your input exceeds the context window of this model. Please adjust your input."


class _Runtime:
    def __init__(self, output: str | None, status: str = "done") -> None:
        self.outcome = SimpleNamespace(output=output, status=status, reason=None)

    async def run(self, text: str, turn_id=None):
        return self.outcome


def test_the_providers_error_as_an_answer_ends_the_review_as_failed():
    status, said = asyncio.run(ran(_Runtime(TOO_LONG), "Compare."))
    assert status == PROVIDER_ERROR
    assert said == TOO_LONG


def test_an_answer_and_an_interrupted_run_keep_their_status():
    assert ended(SimpleNamespace(output="No finding.", status="done")) == ("done", "No finding.")
    assert ended(SimpleNamespace(output=None, status="interrupted")) == ("interrupted", "")
    # an answer that speaks of an error is an answer
    assert not is_provider_error("The [Error] column holds 12 codes.")
    assert not is_provider_error(None)


def test_the_evidence_of_a_date_outcome_fits_the_reviewer():
    finding = {
        "id": "finding-1",
        "counts": {"levels": {f"2016-10-11 13:{n}": 1 for n in range(95_000)}, "n_rows": 99_441},
    }
    read = fit_object({"finding-1": finding}, rest=BY_ID)
    assert read["finding-1"]["counts"]["n_rows"] == 99_441
    assert chars(read) < 3_000


def test_a_study_larger_than_one_read_names_what_the_reviewer_did_not_see():
    row = {"id": "s", "text": "x" * 500}
    work = {"questions": [row], "searches": [row] * 2_000, "sources": [row] * 100}
    read = fit_object(work, REVIEW_CHARS, "say so")
    assert OBJECT_CHARS < REVIEW_CHARS
    assert chars(read) <= REVIEW_CHARS
    assert read["questions"] == [row] and read["sources"] == [row] * 100
    assert read["how_to_read_the_rest"] == "say so"
