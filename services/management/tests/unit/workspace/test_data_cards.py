"""A card says what agreeing does wherever it is shown: with its cells where the data may be seen,
in plain lines that pass the disclosure where they may not."""

from types import SimpleNamespace

from logos_agent.disclosure import CellDisclosure

from management.workspace.data.cite import card, open_result
from management.workspace.exposure import OPEN

SHOWN = {"examples": [{"column": "sex", "before": "M", "after": "male"}]}


def test_a_card_passes_the_disclosure_and_still_says_what_agreeing_does():
    given = ("Your file stays as it is.", "Make these changes", ["values renamed: sex"])
    seen = card(SimpleNamespace(scope=OPEN), *given, **SHOWN)
    assert seen.data["examples"] and seen.data["card"] == {"title": "Make these changes"}
    kept = card(SimpleNamespace(scope="strict"), *given, **SHOWN)
    said = CellDisclosure(min_cell=5).check(kept.data, allowed=frozenset(kept.words))
    assert said == {"asks": ["Make these changes", "values renamed: sex"], "agreeing": given[0]}


def test_ids_and_counts_pass_the_disclosure_as_one_text():
    made = open_result(SimpleNamespace(scope="strict"), {"steps": [{"id": "s1", "rows": 3}]})
    said = CellDisclosure(min_cell=5).check(made.data, allowed=frozenset(made.words))
    assert "s1" in said["result"]


def test_a_column_card_shows_how_far_its_numbers_lie_and_how_many_cells_are_numbers():
    import pandas as pd

    from management.workspace.data.service import _values

    kilos = [float(x) for x in range(50, 71)]
    card = _values(pd.Series([*kilos, 60_000.0]), 0)  # one weight in grams
    assert card["quantiles"]["max"] == 60_000 and card["middle_halves_from_median"]["max"] > 1000
    text = _values(pd.Series([*(str(x) for x in kilos), "about 60"]), 0)
    assert (text["cells_that_are_numbers"]["n"], text["cells_that_are_numbers"]["of"]) == (21, 22)
    # most cells the same number: the distance is said to have no measure, never left out
    flat = _values(pd.Series([0.0] * 20 + [500.0]), 0)
    assert "no width" in flat["middle_halves_from_median"]
