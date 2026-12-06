from logos_contract.artifacts.discovery import Candidate, Candidates, SearchBrief

from logos_discovery.render import render
from tests.support import columns, file

BRIEF = SearchBrief.model_validate(
    {
        "concepts": [
            {"name": "income", "synonyms": ["pay"]},
            {"name": "health", "synonyms": ["wellbeing"]},
        ],
        "queries": ["income health"],
    }
)


def candidate(**overrides) -> Candidate:
    values = {
        "candidate_id": "C1",
        "source": "zenodo",
        "repository": "Zenodo",
        "record_id": "1",
        "doi": "10.5281/zenodo.1",
        "title": "Income and health",
        "source_url": "https://zenodo.org/records/1",
        "access": "open",
        "license": "cc-by-4.0",
        "file": file("data.csv", 2048),
        "n_rows": 500,
        "n_columns": 2,
        "columns": list(columns("income", "bmi")),
        "concept_columns": {"income": "income", "health": None},
        "coverage": 0.5,
        "fit": "partial",
        "why": "It has income.",
        "limits": "No health measure.",
    }
    return Candidate(**{**values, **overrides})


def test_an_open_candidate_shows_its_file_coverage_and_columns():
    text = render(Candidates(brief=BRIEF, candidates=[candidate()], gaps=["fake: ConnectError"]))
    assert "## C1. Income and health" in text
    assert "- DOI: 10.5281/zenodo.1" in text
    assert "- License: cc-by-4.0" in text
    assert "- File: data.csv (csv, 2.0 KB)" in text
    assert "- Rows: 500" in text
    assert "- Coverage: 1 of 2 concepts" in text
    assert "| health | not found |" in text
    assert "| income | numeric |" in text
    assert "Why: It has income." in text
    assert "Limits: No health measure." in text
    assert "## Gaps\n\n- fake: ConnectError" in text


def test_a_manual_candidate_shows_its_access_note_and_the_license_warning():
    manual = candidate(
        access="manual",
        access_note="Request access at the archive.",
        file=None,
        license=None,
        doi=None,
        n_rows=None,
        n_columns=None,
        columns=[],
        concept_columns={},
        coverage=None,
    )
    text = render(Candidates(brief=BRIEF, candidates=[manual]))
    assert "- Access: manual" in text
    assert "- Access note: Request access at the archive." in text
    assert "license unknown: check before you publish" in text
    assert "- File:" not in text
    assert "- Coverage: unknown" in text
    assert "## Gaps" not in text


def test_only_the_first_thirty_columns_are_listed_and_the_text_is_deterministic():
    many = candidate(columns=list(columns(*[f"c{i}" for i in range(40)])))
    candidates = Candidates(brief=BRIEF, candidates=[many])
    text = render(candidates)
    assert "| c29 |" in text and "| c30 |" not in text
    assert "The first 30 of 40 columns." in text
    assert render(candidates) == text
