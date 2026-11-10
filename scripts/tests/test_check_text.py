"""The code-text check finds each kind of citation and each name that carries an id, and the
repository holds none."""

import check_text as check


def kinds(text: str) -> list[str]:
    return [kind for _, kind, _ in check.text_problems(text)]


def test_each_kind_of_citation_outside_the_repository_is_found():
    assert kinds("see plans/evidence/run3/summary.md") == ["working note"]
    assert kinds("the plan plans/2026-11-08-dataset-upgrade-spec.md says") == ["working note"]
    assert kinds("The bars are fixed in ``t247-bench-b-bars.md``.") == ["bar file"]
    assert kinds("done in T247") == ["task id"]
    assert kinds("planned in commit 25") == ["task id"]


def test_ordinary_text_is_not_a_citation():
    assert kinds("the run t18 and the paper W1 of OpenAlex") == []
    assert kinds('"plans/**",  # local, gitignored working notes') == []
    assert kinds("a T-test on 200 rows") == []


def test_a_name_that_carries_an_id_is_found_and_a_name_of_what_it_holds_is_not():
    source = "G1_MAX = 0.05\ndef _g1():\n    pass\nclass T247Rows:\n    pass\nFALSE_CLAIM_MAX = 1\n"
    found = [name for _, _, name in check.symbol_problems(source)]
    assert found == ["G1_MAX", "_g1"]
    assert check.symbol_problems("H1 = 'hypothesis'\nr2 = 0.5\nv1_router = None\n") == []


def test_the_repository_cites_nothing_outside_it():
    assert check.main([]) == 0
