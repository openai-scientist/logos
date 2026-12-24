"""Which cells read as personal: a column that holds one keeps its Workspace strict."""

from management.datasets.preview import personal_values


def test_a_measurement_with_many_decimals_is_no_phone_number():
    """Bench run 1222-181941-7368: a room's temperature kept the assistant from its table."""
    columns = ["temperature", "loss", "dotted", "mobile", "abroad"]
    rows = [["23.7185714285714", "-0.00479298817650529", "091.234.5678", "0912345678",
             "+84 912 345 678"]]  # fmt: skip
    assert personal_values(columns, rows) == ["dotted", "mobile", "abroad"]
