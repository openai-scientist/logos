from logos_eval.bench.answer import Answer
from logos_eval.rival.answer import build_answer


def test_a_tested_answer_of_the_rival_is_a_valid_bench_answer():
    final = {
        "outcome": "score",
        "exposure": "tutoring",
        "estimate": 2.1,
        "ci_low": 1.0,
        "ci_high": 3.2,
        "p": 0.01,
        "conclusion": "Tutoring relates to a higher score.",
        "script": "analysis.py",
    }
    answer = Answer.model_validate(build_answer(final))
    assert (answer.status, answer.outcome, answer.exposure) == ("tested", "score", "tutoring")
    assert answer.sign == "positive"


def test_a_nothing_tested_answer_of_the_rival_is_a_valid_bench_answer():
    answer = Answer.model_validate(
        build_answer({"status": "nothing_tested", "conclusion": "No column fits the question."})
    )
    assert answer.status == "nothing_tested"
