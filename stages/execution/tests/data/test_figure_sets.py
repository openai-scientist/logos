"""The richer figure sets of a main program on the confirmation rows: a group or a level under
the small-cell limit never leaves with a number, and the numbers that do leave agree with the
main result and with statsmodels."""

import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf

from logos_execution.data.results import program_result
from logos_execution.figure_sets import describe_hypothesis
from tests.data.builders import card as card_of
from tests.data.builders import program, variable

SEED, MIN_CELL = 3, 5


def table(in_b: int = 3) -> pd.DataFrame:
    """600 rows, an effect of 0.5. In site ``e`` only ``in_b`` rows are in group ``b``, and two
    rows are in a site ``w`` of their own."""
    rng = np.random.default_rng(SEED)
    frame = pd.DataFrame(
        {
            "group": rng.choice(["a", "b"], 600),
            "age": rng.normal(0, 1, 600).round(3),
            "site": rng.choice(["n", "s", "e"], 600),
        }
    )
    noise = rng.normal(0, 1, 600)
    frame["y"] = (0.5 * (frame["group"] == "b") + 0.1 * frame["age"] + noise).round(4)
    in_e = frame.index[(frame["site"] == "e") & (frame["group"] == "b")]
    frame.loc[in_e[in_b:], "group"] = "a"
    frame.loc[[0, 1], "site"] = "w"
    return frame


def sets_of(frame: pd.DataFrame, **changes):
    card = card_of(
        variable("group", 0, "nominal", ("a", "b")),
        variable("age", 1, "scale"),
        variable("y", 2, "scale"),
        variable("site", 3, "nominal", ("n", "s", "e", "w")),
    )
    main = program(covariates=["age", "site"], **changes)
    found, gaps = describe_hypothesis(
        main, card, frame, np.ones(len(frame), dtype=bool), SEED, MIN_CELL, None
    )
    return found, gaps, main, card


def test_a_small_group_has_no_number_and_the_rest_agree_with_their_references():
    frame = table()
    found, gaps, main, card = sets_of(frame)
    assert gaps == []
    by_level = {(s["covariate"], s["level"]): s for s in found["subgroups"]}
    # a level under min_cell rows is not named, and a level with a group under it has no number
    assert ("site", "w") not in by_level
    assert by_level["site", "e"] == {"covariate": "site", "level": "e", "too_few": 1}
    # positive control: the same level answers once its smaller group has min_cell rows
    enough, _, _, _ = sets_of(table(in_b=MIN_CELL))
    assert {(s["covariate"], s["level"]): s for s in enough["subgroups"]}["site", "e"]["estimate"]
    # the levels that pass give the coefficient of group within the level (statsmodels)
    for level in ("n", "s"):
        own = frame[frame["site"] == level]
        fit = smf.ols("y ~ C(group, Treatment('a')) + age", own).fit(cov_type="HC3")
        assert by_level["site", level]["estimate"] == pytest.approx(
            fit.params["C(group, Treatment('a'))[T.b]"], abs=1e-6
        )
    # the balance of age is the standardised difference of its two group means
    a, b = frame.loc[frame["group"] == "a", "age"], frame.loc[frame["group"] == "b", "age"]
    smd = abs(a.mean() - b.mean()) / np.sqrt((a.var() + b.var()) / 2)
    by_name = {r["covariate"]: r["smd"] for r in found["balance"]["rows"]}
    assert by_name["age"] == pytest.approx(smd, abs=1e-8)
    # the curve holds every subset of the two covariates; the full set is the main result and the
    # empty one the unadjusted regression
    curve = {r["included"]: r for r in found["spec_curve"]["rows"]}
    assert set(curve) == {"", "age", "site", "age|site"}
    keep = np.ones(len(frame), dtype=bool)
    full = program_result(main, card, frame, keep, SEED, 5)["estimate"]["value"]
    bare = program_result(main.model_copy(update={"covariates": []}), card, frame, keep, SEED, 5)
    assert curve["age|site"]["estimate"] == pytest.approx(full, abs=1e-9)
    assert curve[""]["estimate"] == pytest.approx(bare["estimate"]["value"], abs=1e-9)
