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
    said = CellDisclosure().check(kept.data, allowed=frozenset(kept.words))
    assert said == {"asks": ["Make these changes", "values renamed: sex"], "agreeing": given[0]}


def test_ids_and_counts_pass_the_disclosure_as_one_text():
    made = open_result(SimpleNamespace(scope="strict"), {"steps": [{"id": "s1", "rows": 3}]})
    said = CellDisclosure().check(made.data, allowed=frozenset(made.words))
    assert "s1" in said["result"]
