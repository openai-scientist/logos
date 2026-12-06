"""Screening: eligibility decisions, the second and third screener, kappa and the contract check."""

import pytest

from logos_hypothesis.evidence.models import (
    Screening,
)
from logos_hypothesis.evidence.screening import (
    cohen_kappa,
)


def screening(record_id, decisions, include=True, reason=None, title_only=False) -> dict:
    return Screening(
        record_id=record_id,
        decisions=decisions,
        title_only=title_only,
        include=include,
        reason=reason,
    ).model_dump(mode="json")


# -- kappa ----------------------------------------------------------------------------------------


def test_kappa_of_a_known_table():
    # 20 yes/yes, 5 yes/no, 10 no/yes, 15 no/no: po 0.7, pe 0.5, kappa 0.4
    pairs = [(True, True)] * 20 + [(True, False)] * 5 + [(False, True)] * 10 + [(False, False)] * 15
    assert cohen_kappa(pairs) == pytest.approx(0.4)


# -- kappa against hand-computed 2x2 tables -------------------------------------------------------


def _table(both_yes: int, only_first: int, only_second: int, both_no: int):
    return (
        [(True, True)] * both_yes
        + [(True, False)] * only_first
        + [(False, True)] * only_second
        + [(False, False)] * both_no
    )


def test_kappa_of_the_planted_run_table():
    # Both yes 111, first yes second no 4, first no second yes 48, both no 82; n = 245.
    # po = 193/245; first yes = 115/245; second yes = 159/245;
    # pe = (115 * 159 + 130 * 86) / 245^2 = 29465 / 60025; po = 47285 / 60025;
    # kappa = (47285 - 29465) / (60025 - 29465) = 17820 / 30560 = 0.5831
    assert cohen_kappa(_table(111, 4, 48, 82)) == pytest.approx(0.58311, abs=1e-4)


def test_kappa_of_a_balanced_table_with_two_disagreement_cells():
    # 30, 10, 10, 50; n = 100: po 0.8; first yes 0.4; second yes 0.4; pe = 0.16 + 0.36 = 0.52;
    # kappa = 0.28 / 0.48 = 0.5833
    assert cohen_kappa(_table(30, 10, 10, 50)) == pytest.approx(0.58333, abs=1e-4)


def test_kappa_of_a_small_table():
    # 9, 1, 2, 8; n = 20: po 0.85; first yes 10/20; second yes 11/20;
    # pe = 0.5 * 0.55 + 0.5 * 0.45 = 0.5; kappa = 0.35 / 0.5 = 0.7
    assert cohen_kappa(_table(9, 1, 2, 8)) == pytest.approx(0.7)
