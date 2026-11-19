"""The numbers of the sensitivity to unmeasured confounding that a main program carries: they are
computed with the estimate, from the analysed rows, and only a main program has them."""

import numpy as np
import pandas as pd

from logos_execution.data.results import program_result
from tests.data.builders import card, program, variable

ALL = np.ones(2000, dtype=bool)


def planted_rows(seed: int = 4) -> tuple[pd.DataFrame, object]:
    """A binary exposure pushed by the strong covariate z and a weak one w; the outcome follows z
    strongly and the exposure a little."""
    rng = np.random.default_rng(seed)
    z, w = rng.normal(size=2000), rng.normal(size=2000)
    group = np.where(0.9 * z + 0.05 * w + rng.normal(size=2000) > 0, "b", "a")
    y = 0.15 * (group == "b") + 0.5 * z + 0.05 * w + rng.normal(size=2000)
    frame = pd.DataFrame({"group": group, "y": y.round(4), "z": z.round(4), "w": w.round(4)})
    table = card(
        variable("group", 0, "nominal", ("a", "b")),
        variable("y", 1, "scale"),
        variable("z", 2, "scale"),
        variable("w", 3, "scale"),
    )
    return frame, table


def test_a_planted_strong_confounder_crosses_zero_and_a_weak_one_does_not():
    frame, table = planted_rows()
    result = program_result(program(covariates=["z", "w"]), table, frame, ALL, 3, 5)
    assert result["estimate"]["value"] > 0
    bounds = {b["covariate"]: b for b in result["unmeasured_confounding"]["linear"]["bounds"]}
    assert bounds["z"]["reaches_zero"]
    assert not bounds["w"]["reaches_zero"]
    assert result["unmeasured_confounding"]["linear"]["largest"] == "z"
