"""Coverage and order of the candidates: plain code, no model text."""

from collections.abc import Iterable, Mapping

from logos_contract.artifacts.discovery import Candidate

__all__ = ["coverage", "rank"]

_FIT = {"strong": 0, "partial": 1}
_ACCESS = {"open": 0, "token": 1, "manual": 2}


def coverage(
    concept_columns: Mapping[str, str | None], concepts: int, has_columns: bool
) -> float | None:
    """The share of concepts that have a column; None when the hit lists no columns."""
    if not has_columns or concepts == 0:
        return None
    return sum(column is not None for column in concept_columns.values()) / concepts


def rank(candidates: Iterable[Candidate], max_shown: int) -> list[Candidate]:
    """Drop ``weak`` candidates, order the rest, keep ``max_shown`` and number them C1, C2, ...

    Order: coverage (none counts as 0), fit, access (open first), license known, rows (most
    first, unknown last), then title.
    """
    kept = [c for c in candidates if c.fit != "weak"]
    kept.sort(
        key=lambda c: (
            -(c.coverage or 0.0),
            _FIT.get(c.fit, 2),
            _ACCESS.get(c.access, 3),
            c.license is None,
            c.n_rows is None,
            -(c.n_rows or 0),
            c.title.lower(),
        )
    )
    return [
        c.model_copy(update={"candidate_id": f"C{i}"}) for i, c in enumerate(kept[:max_shown], 1)
    ]
