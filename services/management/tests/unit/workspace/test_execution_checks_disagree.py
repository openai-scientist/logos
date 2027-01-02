"""A real study whose locked check answered otherwise: the answer the person reads says both."""

import json
from pathlib import Path

from logos_design.model import Protocol
from logos_execution.answer import answers
from logos_execution.family import Reading
from logos_execution.forks import ForkReading
from logos_execution.words import verdict

RUN = Path(__file__).parents[2] / "fixtures" / "real_runs" / "checks_disagree.json"


def test_the_answer_says_the_check_that_held_severity_equal():
    held = json.loads(RUN.read_text("utf-8"))
    read = held["records"][0]["payload"]
    plan = {read["readings"][0]["design"]: Protocol.model_validate(held["protocol"])}
    (found,) = answers(
        plan, dict.fromkeys(plan, "H1"), [Reading.model_validate(r) for r in read["readings"]], {},
        rows_opened=True, forks=[ForkReading.model_validate(f) for f in read["forks"]],
    )  # fmt: skip
    assert found["answer"] == "more_unclear_size"  # the main comparison's, as before
    assert verdict(found).endswith(
        "4.35 percentage points higher in the main comparison, but no difference of the size that "
        "matters with sps held equal too."
    )
