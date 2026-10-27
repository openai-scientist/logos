"""The arguments of a release name the missing codes of each column."""

from logos_engine.harness import Actor

from logos_experiment_design import releases

PROGRAM = {"outcome": ["JobSat"], "exposure": ["RemoteWork"], "covariates": ["WorkExp"]}


def test_each_column_carries_the_missing_codes_of_its_dictionary_row(fresh):
    _, ws = fresh
    rows = [
        {**row, "missing_values": ["-99", "NA"]} if row["column"] == "JobSat" else row
        for row in ws.get("variables")
    ]
    ws.put("variables", rows, Actor.code)
    columns = {c["name"]: c for c in releases.relations_args(ws, PROGRAM)["columns"]}
    assert columns["JobSat"]["missing"] == ["-99", "NA"]
    assert columns["RemoteWork"]["missing"] == []
    assert columns["WorkExp"]["missing"] == []
