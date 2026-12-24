"""A finding of the agent that takes a kind of the library is told by its own numbers."""

from logos_data.objects import Finding
from logos_dataset import explain


def test_a_finding_of_the_agent_with_a_library_kind_is_not_told_by_the_library_template():
    mine = Finding(
        check="agent:capped_value",
        check_version="1",
        kind="floor_ceiling",
        columns=["MedHouseVal"],
        counts={"n_rows": 965, "max": 5.00001},
        source="agent",
    )
    see = explain.finding(mine).see
    assert "agent:capped_value" in see and "None" not in see
