"""A review holds while what makes the main number is the same. A live plan was reviewed nine
times, often for a way added beside the main one."""

import pytest

from logos_design.fill import fill
from logos_design.model import OwnMethod, RivalCheck
from logos_design.reviewed import changed_after, difference, reading
from tests.fixtures import gpa_data, gpa_decisions, gpa_question

CODE = "def estimate(rows, y, group, adjust_for):\n    return (0.0, 1.0, None)\n"


def _read(data=None, **decisions):
    return reading(fill(gpa_question(), data or gpa_data(), gpa_decisions(**decisions)).protocol)


def _own(beside: bool, code: str = CODE):
    return OwnMethod(id="pairs", kind="estimator", label="Matched pairs", learns=False,
                     why="another way", code=code, beside=beside)  # fmt: skip


BESIDE = {
    "a way beside": ({"own_methods": [_own(True)]}, "Matched pairs (added)"),
    "a rival's check": (
        {"rival_checks": [RivalCheck(rival="Age", kind="adjust_for", column="nam_hoc")]},
        "How other explanations are checked (added)",
    ),
    "why values are missing": ({"missing_mechanism": "mnar"}, "Why values are missing (added)"),
}


@pytest.mark.parametrize("change", BESIDE)
def test_a_change_beside_the_main_number_keeps_the_review_and_is_told(change):
    decisions, said = BESIDE[change]
    before, now = _read(), _read(**decisions)
    assert now["main_sha256"] == before["main_sha256"]
    assert changed_after(before["beside"], now["beside"]) == [said]


def _variables(**answers):
    return [
        v.model_copy(update=answers) if v.column == "gpa_nam_truoc" else v
        for v in gpa_decisions().variables
    ]


MAIN = {
    "a column held equal": (
        _read(variables=_variables(before="yes", changed_by_exposure="no")),
        "columns held equal",
    ),
    "the outcome": (_read(outcome="gio_tu_hoc"), "outcome"),
    "the main method": (_read(own_methods=[_own(False)]), "main method"),
    "the size": (_read(sesoi=0.3), "size"),
    "the assignment": (_read(assignment="Each student chose."), "assignment"),
    "the level": (_read(level="exploration"), "level"),
    "the population": (_read(population="First-year students"), "population"),
    "the data": (_read(gpa_data(clean_version_id="cv-4")), "data version"),
}


@pytest.mark.parametrize("change", MAIN)
def test_a_change_of_the_main_number_is_read_again(change):
    now, part = MAIN[change]
    assert now["main_sha256"] != _read()["main_sha256"]
    assert part in [x["part"] for x in difference(_read()["main"], now["main"])]


def test_the_code_of_the_main_method_is_of_the_main_number():
    other = CODE.replace("0.0", "0.1")
    a, b = _read(own_methods=[_own(False)]), _read(own_methods=[_own(False, other)])
    assert [x["part"] for x in difference(a["main"], b["main"])] == ["main method"]
