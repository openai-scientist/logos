"""The fork with the library defaults fits the same declared methods as the main analysis: the
code the main run function gives a method outside the menu, not a stub."""

from logos_execution.forks import source_of, variants

from logos_design import fill
from logos_design.model import OwnMethod
from tests.fixtures import bank_data, bank_decisions, bank_question

MAIN = """from sklearn.dummy import DummyClassifier


def make_prior(seed):
    return DummyClassifier(strategy="prior", random_state=seed)
"""


def test_the_untuned_fork_keeps_the_declared_method_of_the_main_run():
    decisions = bank_decisions(
        arms=["own:prior", "model:logistic_regression"],
        own_methods=[
            OwnMethod(id="prior", kind="model", label="Share of positives", learns=True,
                      why="The guess every model must beat."),
        ],
    )  # fmt: skip
    protocol = fill(bank_question(), bank_data(), decisions).protocol
    fork = next(v for v in variants(protocol) if v.id == "no_tuning")
    text = source_of(protocol, fork, MAIN)
    assert text is not None and "NotImplementedError" not in text
    found = {}
    exec(compile(text, "fork", "exec"), found)
    assert type(found["make_prior"](1)).__name__ == "DummyClassifier"


MAIN_WITH_CLASS = '''"""Run function."""

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin

SHIFT = 0.5


def _logit(p):
    return np.log(p / (1 - p))


class Shifted(ClassifierMixin, BaseEstimator):
    def __init__(self, C=1.0):
        self.C = C

    def fit(self, X, y):
        self.shift_ = SHIFT + _logit(0.5)
        return self


def make_prior(seed):
    return Shifted(C=1.0)

OWN = {'prior': make_prior}
'''


def test_the_untuned_fork_keeps_the_classes_and_helpers_the_declared_method_needs():
    """A declared method built on the researcher's own class (and the helpers and constants that
    class reads) fits in the fork too: the fork used to copy only ``make_<id>`` and stopped with
    a NameError on the class."""
    decisions = bank_decisions(
        arms=["own:prior", "model:logistic_regression"],
        own_methods=[
            OwnMethod(id="prior", kind="model", label="Share of positives", learns=True,
                      why="The guess every model must beat."),
        ],
    )  # fmt: skip
    protocol = fill(bank_question(), bank_data(), decisions).protocol
    fork = next(v for v in variants(protocol) if v.id == "no_tuning")
    text = source_of(protocol, fork, MAIN_WITH_CLASS)
    found = {}
    exec(compile(text, "fork", "exec"), found)
    model = found["make_prior"](1).fit(None, None)
    assert type(model).__name__ == "Shifted" and model.shift_ == 0.5
    assert text.count("class Shifted") == 1
