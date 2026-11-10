from logos_contract.artifacts.discovery import Candidate

from logos_discovery.rank import coverage, rank


def candidate(title: str, **overrides) -> Candidate:
    values = {
        "candidate_id": "",
        "source": "zenodo",
        "repository": "Zenodo",
        "record_id": title,
        "title": title,
        "source_url": f"https://x/{title}",
        "access": "open",
        "license": "cc-by-4.0",
        "n_rows": 100,
        "coverage": 1.0,
        "fit": "strong",
        "why": "x",
    }
    return Candidate(**{**values, **overrides})


def test_coverage_counts_concepts_with_a_column():
    assert coverage({"a": "x", "b": None, "c": "y"}, 4, True) == 0.5
    assert coverage({}, 4, False) is None


def test_the_order_is_coverage_fit_access_license_rows_then_title():
    rows = [
        candidate("g no columns", coverage=None, fit="partial"),
        candidate("f half coverage", coverage=0.5),
        candidate("e partial fit", fit="partial"),
        candidate("d manual", access="manual"),
        candidate("c no license", license=None, n_rows=900),
        candidate("b unknown rows", n_rows=None),
        candidate("a few rows", n_rows=5),
        candidate("a many rows", n_rows=500),
    ]
    ranked = rank(rows, 20)
    assert [c.title for c in ranked] == [
        "a many rows",
        "a few rows",
        "b unknown rows",
        "c no license",
        "d manual",
        "e partial fit",
        "f half coverage",
        "g no columns",
    ]
    assert [c.candidate_id for c in ranked] == [f"C{i}" for i in range(1, 9)]


def test_a_tie_is_broken_by_title():
    ranked = rank([candidate("b"), candidate("a")], 5)
    assert [c.title for c in ranked] == ["a", "b"]


def test_weak_is_dropped_and_max_shown_is_kept():
    rows = [candidate(t) for t in "abcd"] + [candidate("w", fit="weak")]
    assert [c.title for c in rank(rows, 3)] == ["a", "b", "c"]
