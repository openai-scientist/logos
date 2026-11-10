"""The numbers of the sensitivity to unmeasured confounding that a main program carries: they are
computed with the estimate, from the analysed rows, and only a main program has them."""

import json

import numpy as np
import pandas as pd

from logos_execution.data.results import program_result
from tests.data.builders import card, program, survey, survey_card, variable

ALL = np.ones(2000, dtype=bool)


def planted_rows(seed: int = 4) -> tuple[pd.DataFrame, object]:
    """A binary exposure pushed by the strong covariate z and a weak one w; the outcome follows z
    strongly and the exposure a little."""
    rng = np.random.default_rng(seed)
    z, w = rng.normal(size=2000), rng.normal(size=2000)
    group = np.where(0.9 * z + 0.05 * w + rng.normal(size=2000) > 0, "b", "a")
    y = 0.15 * (group == "b") + 0.9 * z + 0.05 * w + rng.normal(size=2000)
    frame = pd.DataFrame({"group": group, "y": y.round(4), "z": z.round(4), "w": w.round(4)})
    table = card(
        variable("group", 0, "nominal", ("a", "b")),
        variable("y", 1, "scale"),
        variable("z", 2, "scale"),
        variable("w", 3, "scale"),
    )
    return frame, table


def test_a_main_program_carries_the_numbers_beside_its_estimate():
    result = program_result(
        program(covariates=["age", "site"]), survey_card(), survey(effect=0.8), ALL, 3, 5
    )
    found = result["unmeasured_confounding"]
    assert {b["covariate"] for b in found["linear"]["bounds"]} == {"age", "site"}
    assert found["linear"]["rv_q"] > found["linear"]["rv_qa"] > 0
    assert {f["covariate"] for f in found["without"]["fits"]} == {"age", "site"}
    json.dumps(result)  # the result travels as plain JSON


def test_only_a_main_program_with_an_estimate_carries_them():
    arguments = (survey_card(), survey(effect=0.8), ALL, 3, 5)
    assert "unmeasured_confounding" not in program_result(program(), *arguments, kind="fork")
    assert "unmeasured_confounding" not in program_result(program(), *arguments, kind="post_hoc")
    broken = program_result(program(outcome=["missing_column"]), *arguments)
    assert broken["estimate"] is None and "unmeasured_confounding" not in broken


def test_the_same_rows_give_the_same_numbers():
    arguments = (survey_card(), survey(effect=0.8), ALL, 3, 5)
    first = program_result(program(covariates=["age"]), *arguments)["unmeasured_confounding"]
    again = program_result(program(covariates=["age"]), *arguments)["unmeasured_confounding"]
    assert first == again


def test_a_planted_strong_confounder_crosses_zero_and_a_weak_one_does_not():
    frame, table = planted_rows()
    result = program_result(program(covariates=["z", "w"]), table, frame, ALL, 3, 5)
    assert result["estimate"]["value"] > 0
    bounds = {b["covariate"]: b for b in result["unmeasured_confounding"]["linear"]["bounds"]}
    assert bounds["z"]["reaches_zero"]
    assert not bounds["w"]["reaches_zero"]
    assert result["unmeasured_confounding"]["linear"]["largest"] == "z"


def test_a_failure_of_the_sensitivity_is_a_gap_and_never_a_failed_program(monkeypatch):
    from logos_execution.data import results

    def raises(*_args):
        raise RuntimeError("boom")

    monkeypatch.setattr(results, "unmeasured_confounding", raises)
    result = program_result(
        program(covariates=["age"]), survey_card(), survey(effect=0.8), ALL, 3, 5
    )
    assert result["estimate"] is not None
    gap = result["unmeasured_confounding"]["linear"]["gap"]
    assert "RuntimeError" in gap
    assert "boom" not in gap  # the message of the error is not copied into the result
