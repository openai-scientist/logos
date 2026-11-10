"""One commit may not change both the encoding of a table and the independent recompute."""

import check_encoding_commits as check

BOTH = f"@aaa\n\n{check.ENCODING}\n{check.RECOMPUTE}\n"
ENCODING_ONLY = f"@bbb\n\n{check.ENCODING}\n"
RECOMPUTE_ONLY = f"@ccc\n\n{check.RECOMPUTE}\n"


def test_a_commit_that_changes_both_is_named():
    assert check.offenders(ENCODING_ONLY + BOTH + "@ddd\n\nREADME.md\n") == ["aaa"]


def test_two_commits_in_a_row_pass():
    assert check.offenders(ENCODING_ONLY + RECOMPUTE_ONLY) == []


def test_the_history_since_the_first_commit_it_covers_is_clean():
    assert check.main() == 0
