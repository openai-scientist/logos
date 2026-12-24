"""Phase 7 is done only with a clean verification and the independent critique of this data
version: run, or not run for want of an independent model (a limitation). Without one, or with
one gone stale, it is not done."""

import pytest

from logos_data.objects import Verification
from logos_dataset.cleaning import Cleaning
from tests.bank_like import checked_bank
from tests.phasing import progress


def _verified(tmp_path) -> Cleaning:
    record, version = checked_bank(tmp_path)
    cleaning = Cleaning(record, version)
    head = cleaning.head()
    record.append(
        Verification(
            clean_version=head.id,
            conditions=[{"name": n, "holds": True} for n in ("rebuild", "steps")],
            rebuilt_sha256=None,
            limitations=[],
            clean=True,
            label="Clean",
            based_on=[head.id],
        )
    )
    return cleaning


def _verify(phases) -> dict:
    return next(p for p in phases if p["key"] == "verify")


@pytest.mark.parametrize(
    ("critique", "decision"),
    [
        (None, "open"),
        ("running", "open"),
        ("stale", "open"),
        ("done", "complete"),
        ("not_independent", "complete"),
    ],
)
def test_the_verification_waits_for_the_critic_review(tmp_path, critique, decision):
    phase = _verify(progress(_verified(tmp_path), critique=critique))
    assert phase["decision"] == decision and phase["critique"] == critique


def test_a_critic_review_without_a_clean_verification_is_not_done(tmp_path):
    record, version = checked_bank(tmp_path)
    phase = _verify(progress(Cleaning(record, version), critique="done"))
    assert phase["decision"] != "complete"
