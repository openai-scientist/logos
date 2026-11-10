"""The references: a record is citable only when doi.org answers readable metadata of its work."""

import httpx
import pytest

from logos_paper.literature import build_references, same_work
from tests.support.study import load, resolve

RECORD = "p-7ae2df1eb091"  # "The Relationship Between Remote Work and Job Satisfaction"


@pytest.fixture(scope="module")
def literature():
    return load().literature


def _resolver(literature, change):
    """The fixture's resolver, with the answer for the record's DOI passed through ``change``."""
    references, _ = build_references(literature, resolve, 1)
    doi = next(r.doi for r in references if r.record_id == RECORD)

    def resolver(asked: str, timeout_seconds: float):
        answer = resolve(asked, timeout_seconds)
        return change(answer) if asked == doi else answer

    return resolver


def _raises(exc):
    def change(_):
        raise exc

    return change


def test_titles_of_short_words_name_one_work_only_when_equal():
    assert same_work("Is AI fun?", "Is AI fun")
    assert not same_work("Is AI fun?", "Is ML fun?")
    assert same_work("Remote work and job satisfaction", "Remote Work and Job Satisfaction.")


def test_a_record_whose_doi_answers_its_work_is_citable(literature):
    references, problems = build_references(literature, resolve, 1)
    reference = next(r for r in references if r.record_id == RECORD)
    assert reference.resolved
    assert reference.authors == ["Doe, J.", "Roe, R."]
    assert reference.year == 2021
    assert not [p for p in problems if "doi.org" in p]


@pytest.mark.parametrize(
    ("change", "said"),
    [
        (_raises(httpx.ConnectError("down")), "did not resolve"),
        (_raises(httpx.InvalidURL("bad")), "did not resolve"),
        (lambda csl: {**csl, "issued": {"date-parts": [["spring"]]}}, "unreadable metadata"),
        (lambda csl: {**csl, "author": ["Jane Doe"]}, "unreadable metadata"),
        (
            lambda csl: {**csl, "title": "Soil nitrogen in alpine meadows after grazing"},
            "names another work",
        ),
    ],
    ids=["no-answer", "invalid-url", "bad-year", "bad-author", "another-work"],
)
def test_a_record_whose_doi_answers_badly_stays_unresolved_and_the_others_stay_citable(
    literature, change, said
):
    good, _ = build_references(literature, resolve, 1)
    references, problems = build_references(literature, _resolver(literature, change), 1)
    reference = next(r for r in references if r.record_id == RECORD)
    assert not reference.resolved
    assert reference.authors == []
    assert [p for p in problems if p.startswith(RECORD) and said in p]
    assert sum(r.resolved for r in references) == sum(r.resolved for r in good) - 1
