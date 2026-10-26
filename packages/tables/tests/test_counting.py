import pandas as pd
from logos_contract.artifacts import DataCard

from logos_tables.counting import complete_cases
from logos_tables.profiling import profile
from logos_tables.reading import Loaded, read_dataset
from logos_tables.split import make_split


def _card(loaded, options) -> DataCard:
    variables = profile(loaded.frame, loaded, options)
    return DataCard(
        title="t",
        n_rows=len(loaded.frame),
        n_columns=len(variables),
        min_cell=options.min_cell,
        source=loaded.source,
        variables=variables,
        split=make_split(loaded.source.sha256, len(loaded.frame), options),
    )


def test_a_row_counts_when_it_is_valid_on_every_variable_of_the_group(tmp_path, options):
    path = tmp_path / "t.csv"
    path.write_text("a,b,c\n1,x,NA\n2,,5\n3,y,6\nNA,z,7\n", encoding="utf-8")
    loaded = read_dataset(path, "t.csv")
    card = _card(loaded, options)
    counts = complete_cases(
        loaded.frame, loaded, card, options, [["a"], ["a", "b"], ["a", "b", "c"]]
    )
    assert counts == [3, 2, 1]


def test_a_group_with_no_variables_counts_every_row(tmp_path, options):
    path = tmp_path / "t.csv"
    path.write_text("a\n1\n2\n", encoding="utf-8")
    loaded = read_dataset(path, "t.csv")
    assert complete_cases(loaded.frame, loaded, _card(loaded, options), options, [[]]) == [2]


def test_a_loaded_table_survives_its_report(tmp_path):
    path = tmp_path / "t.csv"
    path.write_text("a\n1\n", encoding="utf-8")
    loaded = read_dataset(path, "t.csv")
    again = Loaded.from_report(pd.DataFrame(loaded.frame), loaded.to_report())
    assert again.to_report() == loaded.to_report()
