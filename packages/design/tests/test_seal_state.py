"""What the design reads of the data stage's seal (bench run 1221-152436-eb40, question 39: the
design could not say which rows a dry run reads, and waited on the data stage until the person
stopped): the split and its parts, and each confirmation condition not met with why."""

from fixtures import bank_data, bank_question

from logos_design.ceiling import ceiling
from logos_design.model import Sealed, Unmet

UNITS = "a seal over rows that repeat a unit (cons.price.idx): rows of one unit are on both sides"


def test_the_ceiling_says_which_confirmation_conditions_the_data_did_not_meet():
    data = bank_data(readiness="analysis", unmet=[Unmet(name="units_kept_together", why=UNITS)])
    found = ceiling(bank_question(), data, ["y", "age"], outcome="y")
    assert found.level == "exploration"
    assert f"Not met for a confirmation: units_kept_together: {UNITS}." in found.reasons
    # no condition handed on: the reason stays as it was
    bare = ceiling(bank_question(), bank_data(readiness="analysis"), ["y"], outcome="y")
    assert not any(r.startswith("Not met") for r in bare.reasons)


def test_a_seal_handed_on_before_its_split_was_keeps_its_form():
    old = Sealed(method="tail_by_order", rows=8238)
    assert old.model_dump(mode="json") == {"method": "tail_by_order", "rows": 8238, "spent": False}
    new = Sealed(method="tail_by_order", rows=8238, fraction=0.2, exploration_rows=32950)
    assert new.model_dump(mode="json")["exploration_rows"] == 32950
    assert "unmet" not in bank_data().model_dump(mode="json")
