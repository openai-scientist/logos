"""An exploration leaves open the confirmation the study kept sealed rows for: the report keeps
the goal, the level reached and what is still missing apart (bench runs 1221-135055-9ca5 and
1221-160327-5f49 packaged an exploration with the brief's confirmation never made)."""

from __future__ import annotations

from logos_design.model import LookFact, Sealed, Unmet
from test_family_run import _protocols

from logos_execution.label import label


def _explored(sealed: Sealed | None, unmet: list[Unmet] = ()):  # type: ignore[assignment]
    p = _protocols()["D-H1"]
    data = p.data.model_copy(update={"sealed": sealed, "unmet": list(unmet)})
    return p.model_copy(update={"level": "exploration", "data": data})


def _goal(protocol) -> list[str]:
    return [r for r in label(protocol, "development").reasons if r.startswith("The confirmation")]


def test_sealed_rows_already_read_need_new_rows_for_the_confirmation():
    p = _explored(Sealed(method="random", rows=100, spent=True))
    look = LookFact(columns=["y", "x1"], part="all", check="outcome_view")
    seen = p.data.model_copy(update={"looks": [look]})
    for protocol, how in ((p, "already opened"), (p.model_copy(update={"data": seen}),
                                                  "outcome_view (y, x1)")):  # fmt: skip
        (said,) = _goal(protocol)
        assert "can no longer be made on this data, and needs new rows" in said and how in said
        assert "still open" not in said


def test_a_blind_plan_over_rows_that_were_sealed_confirms_nothing():
    """A Protocol locked before the ceiling refused this basis."""
    p = _protocols()["D-H1"]
    blind = p.ceiling.model_copy(update={"basis": "blind_all_rows"})
    p = p.model_copy(update={"ceiling": blind})
    assert label(p, "development").level == "exploration"
    unsealed = p.model_copy(update={"data": p.data.model_copy(update={"sealed": None})})
    assert label(unsealed, "development").level == "confirmation"
