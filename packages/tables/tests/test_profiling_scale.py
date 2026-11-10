"""A text column whose labels name one standard order is profiled as ordinal by code."""

import numpy as np
import pandas as pd
from logos_contract.artifacts import DataSource

from logos_tables.profiling import profile
from logos_tables.reading import Loaded

N = 120
AGE = ["18-24 years old", "25-34 years old", "35-44 years old", "65 years or older"]


def _variables(frame: pd.DataFrame, options, measures=None):
    source = DataSource(filename="t.csv", format="csv", sha256="0" * 64)
    loaded = Loaded(frame=frame, source=source, measures=measures or {})
    return {v.name: v for v in profile(frame, loaded, options)}


def _column(levels, refusal=None):
    cells = [levels[i % len(levels)] for i in range(N)]
    if refusal:
        cells[:10] = [refusal] * 10
    return cells


def test_age_bands_are_ordinal_in_the_order_of_the_bands_with_the_refusal_outside(options):
    frame = pd.DataFrame({"Age": _column(AGE[::-1], "Prefer not to say")})
    v = _variables(frame, options)["Age"]
    assert (v.measure, v.measure_source) == ("ordinal", "code")
    listed = [x.value for x in v.values if not x.missing]
    assert listed == AGE
    outside = [x for x in v.values if x.missing]
    assert [x.value for x in outside] == ["Prefer not to say"]
    assert "scale_outside" in v.flags and "measure_assumed" not in v.flags


def test_a_trust_scale_without_a_refusal_is_ordinal_and_flags_nothing(options):
    levels = [
        "Highly distrust",
        "Somewhat distrust",
        "Neither trust nor distrust",
        "Somewhat trust",
    ]
    v = _variables(pd.DataFrame({"AIAcc": _column(levels)}), options)["AIAcc"]
    assert (v.measure, v.measure_source) == ("ordinal", "code")
    assert [x.value for x in v.values] == levels
    assert "scale_outside" not in v.flags


def test_labels_without_an_order_stay_nominal(options):
    remote = ["Remote", "Hybrid (some remote)", "In-person", "Your choice"]
    country = ["Germany", "India", "Brazil", "Canada"]
    got = _variables(
        pd.DataFrame({"RemoteWork": _column(remote), "Country": _column(country)}), options
    )
    assert [(v.measure, v.measure_source) for v in got.values()] == [("nominal", "code")] * 2
    assert not any("scale_outside" in v.flags for v in got.values())


def test_the_profile_does_not_change_when_the_rows_are_shuffled(options):
    frame = pd.DataFrame({"Age": _column(AGE[::-1], "Prefer not to say")})
    shuffled = frame.sample(frac=1, random_state=3).reset_index(drop=True)
    assert _variables(shuffled, options)["Age"] == _variables(frame, options)["Age"]
    assert _variables(frame, options)["Age"] == _variables(frame, options)["Age"]


def test_a_measure_the_file_states_is_kept(options):
    frame = pd.DataFrame({"Age": _column(AGE)})
    v = _variables(frame, options, measures={"Age": "nominal"})["Age"]
    assert (v.measure, v.measure_source) == ("nominal", "file")


def test_a_column_of_numbers_is_not_read_as_a_scale(options):
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({"x": rng.integers(0, 3, N), "y": rng.normal(size=N)})
    assert {v.measure_source for v in _variables(frame, options).values()} == {"code"}
