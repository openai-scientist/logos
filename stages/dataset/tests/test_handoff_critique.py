"""Phase 7 is done with a clean verification and, where the study ends at Data, the independent
critique of this data version: run, or not run for want of an independent model (a limitation)."""

import pytest

from logos_data.objects import Verification
from logos_dataset.cleaning import Cleaning
from logos_dataset.handoff import ENDS_AT_DATA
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
    ("purpose", "critique", "decision"),
    [
        (ENDS_AT_DATA, None, "open"),
        (ENDS_AT_DATA, "running", "open"),
        (ENDS_AT_DATA, "stale", "open"),
        (ENDS_AT_DATA, "done", "complete"),
        (ENDS_AT_DATA, "not_independent", "complete"),
        # a later Workspace of the study is reviewed: here nothing waits but a review that runs
        ("predict_or_test", None, "complete"),
        ("predict_or_test", "stale", "complete"),
        ("predict_or_test", "running", "open"),
    ],
)
def test_the_verification_waits_for_the_review_where_the_study_ends(
    tmp_path, purpose, critique, decision
):
    cleaning = _verified(tmp_path)
    cleaning.record.purpose = purpose
    phase = _verify(progress(cleaning, critique=critique))
    assert phase["decision"] == decision and phase["critique"] == critique
