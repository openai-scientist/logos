"""A study made before the statements still says what its person said."""

from types import SimpleNamespace as N

from logos_data.statements import STUDY, standing

from management.workspace.statements import _from_old


def _read(*made):
    return standing(
        s
        for n, (kind, data) in enumerate(made)
        for s in _from_old(N(id=f"r{n}", object_kind=kind, payload={"data": data}, actor_user_id=1))
    )


def test_old_answers_are_read_with_whose_words_they_were():
    timing, decision = "data.timinganswer", "question.decision"
    size = {"value": 250, "metric": "USD", "source": "x"}
    found = _read(
        (timing, {"column": "carat", "known_before": True, "reason": "cut first", "by": "1"}),
        (timing, {"column": "carat", "known_before": False, "reason": "", "by": "agent:a",
                  "sure": False}),
        (decision, {"stop": "timing", "subject": "cut, paid_on", "choice": "after", "by": "agent:a",
                    "known": False, "reason": "it reads so"}),
        (decision, {"stop": "sesoi", "subject": "q", "choice": "250", "by": "1", "size": size}),
        (decision, {"stop": "goal", "subject": "goal", "choice": "sell", "by": "1"}),
    )  # fmt: skip
    now = {k: (s.now.value, s.now.status) for k, s in found.items()}
    assert now == {
        ("carat", "timing"): ("before_outcome", "said"),
        ("cut", "timing"): ("after_outcome", "assumed"),
        ("paid_on", "timing"): ("after_outcome", "assumed"),
        (STUDY, "size_that_matters"): ({"amount": 250, "unit": "USD"}, "said"),
    }
