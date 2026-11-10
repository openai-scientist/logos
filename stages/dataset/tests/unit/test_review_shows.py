"""The Data Auditor sees every part it judges, also on a very wide table."""

from logos_engine.harness.guard import _shown, flatten

from logos_dataset import review
from tests.support import prepared

PARTS = {name: {"marker": f"part-{name}"} for name in review._ORDER}


def shown_with(columns: int) -> str:
    row = {"meaning": "m" * 300, "unit": "u" * 60, "source": "codebook"}
    wide = {**PARTS, "dictionary": [{**row, "name": f"col-{i}"} for i in range(columns)]}
    return _shown(flatten({name: wide[name] for name in review._ORDER}), review.MAX_CHARS)


def test_a_wide_dictionary_does_not_push_out_the_split_or_the_fitness():
    shown = shown_with(5000)  # far more than the limit holds
    for part in ("split", "pair_fitness", "source_roles", "sources", "findings"):
        assert f"part-{part}" in shown
    # positive control: the cut is real, and it falls after those parts
    assert "more lines were cut" in shown and "col-4999" not in shown


def test_a_survey_of_172_columns_is_shown_whole():
    shown = shown_with(172)
    assert "col-171" in shown and "more lines were cut" not in shown.split("part-table_model")[0]


def test_the_findings_come_before_the_dictionary_so_a_wide_table_does_not_cut_them():
    shown = shown_with(5000)
    assert "part-findings" in shown and "col-4999" not in shown


def test_the_duty_says_what_the_split_inputs_are_so_the_outcome_there_is_not_leakage():
    duty = " ".join(review.DUTY.split())
    assert "split.inputs.columns lists the columns whose completeness decides which rows" in duty
    assert "not a model input and is not leakage" in duty


def test_the_auditor_can_read_the_profile_the_output_cuts(tmp_path):
    _, ws = prepared(tmp_path)
    assert set(review.readable(ws)["profile"]) == set(ws.get("profile"))
