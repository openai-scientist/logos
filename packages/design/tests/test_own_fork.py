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
