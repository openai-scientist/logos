"""A column the data stage derived from another (``{column}__{what}``) is no more known before
the outcome, nor more allowed, nor at a higher level, than the column it was made from."""

from management.workspace.design import facts

NAMES = ["job", "job__unknown", "pdays", "pdays__unknown", "age", "y", "a__b__c", "a__b"]


def test_a_derived_column_inherits_what_holds_its_source_back():
    assert facts._inherited(NAMES, {"job"}) == {"job", "job__unknown"}
    assert facts._inherited(NAMES, {"age"}) == {"age"}
    assert facts._inherited(NAMES, set()) == set()


def test_the_nearest_source_is_the_one_that_counts():
    assert facts._parent("a__b__c", set(NAMES)) == "a__b"
    assert facts._parent("x__unknown", set(NAMES)) is None
    assert facts._parent("job", set(NAMES)) is None


def test_a_derived_column_stays_at_its_source_level_unless_scoped_itself():
    levels = facts._levels(NAMES, {"job": "exploration", "pdays__unknown": "analysis"})
    assert levels["job__unknown"] == "exploration"
    assert levels["pdays__unknown"] == "analysis"
    assert "age" not in levels
