import pandas as pd

from logos_tables.keys import key_report


def test_key_report_detects_row_sequence():
    assert key_report(pd.DataFrame({"k": [1, 2, 3, 4]}), "k")["row_sequence"]
    assert key_report(pd.DataFrame({"k": [0, 1, 2, 3]}), "k")["row_sequence"]
    report = key_report(pd.DataFrame({"k": [10, 20, 20, None]}), "k")
    assert report == {"unique": False, "missing": 1, "row_sequence": False}
