"""How many rows a test of the hypotheses needs: the standard formulas at alpha 0.05 and power
0.8, the researcher's smallest effect of interest or Cohen's medium effect named as such, and an
exploratory study when the data has fewer rows."""

from dataclasses import replace

from logos_question import power
from logos_question.data_view import DataView
from logos_question.objects import Hypothesis, Question, Sesoi

BY = "person:dat"


def test_the_formulas_give_the_textbook_numbers():
    assert power.per_group(0.5) == 63  # Cohen's table: 64 with the t correction
    assert power.per_group(0.8) == 25
    assert power.per_group(0.2) == 393
    assert power.for_correlation(0.3) == 85
    assert power.for_correlation(0.5) == 30


def _question(family="compare", targets=None):
    return Question(text="q", source="researcher", kind=family, family=family, ceiling="explore",
                    targets=targets or {"group": ["work"], "measure": ["gpa"]},
                    proposed_by=BY)  # fmt: skip


def _hypothesis(question, sesoi=None, look="before"):
    return Hypothesis(question=question.id, form="effect", statement="s", refuted_if="r",
                      look=look, sesoi=sesoi, proposed_by=BY)  # fmt: skip


DATA = DataView(
    version="v1",
    columns=frozenset({"work", "gpa"}),
    roles={},
    confirmed={},
    domain=None,
    certainty=None,
    domain_by_person=False,
    rows=60,
    distinct={"work": 2, "gpa": 40},
)


def test_too_few_rows_make_the_study_exploratory_with_the_rows_it_would_need():
    q = _question()
    found = power.power(q, [_hypothesis(q)], DATA)
    assert found["have"] == 30 and found["needed"] == 63 and not found["powered"]
    assert "Cohen's medium d" in found["source"]
    assert "exploratory" in power.item(found)["text"]


def test_the_researchers_smallest_effect_sets_the_rows_needed():
    q = _question()
    big = Sesoi(value=0.8, metric="d", source="the fund changes only for a large gap")
    found = power.power(q, [_hypothesis(q, big)], DATA)
    assert found["needed"] == 25 and found["powered"]
    assert "the fund changes only" in found["source"]


def test_a_hypothesis_stated_after_looking_counts_only_unseen_rows():
    q = _question("associate", {"x": ["work"], "y": ["gpa"]})
    found = power.power(q, [_hypothesis(q, look="after")], replace(DATA, confirmation_rows=20))
    assert found["have"] == 20 and found["needed"] == 85 and not found["powered"]


def test_no_hypothesis_no_power_check():
    assert power.power(_question(), [], DATA) is None
