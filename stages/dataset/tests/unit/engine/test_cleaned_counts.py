"""What the stage counts for a pair comes from the table the recipe leaves, and a code the file
declares as missing is no value there."""

import numpy as np
import pandas as pd
from logos_contract.handoff_dataset import Finding

from logos_dataset import derived, handoff
from logos_dataset.workspace import put
from tests.support import as_researcher, call, confirmed, one_check, prepared, stated


def _prepared(folder, frame: pd.DataFrame):
    return prepared(folder, validation=False, primary=frame.to_csv(index=False).encode())


def _map(ws, exposure: str = "x", outcome: str = "y") -> None:
    rows = [
        {"kind": "exposure", "column": exposure, "coverage": "exact", "requirement": "e"},
        {"kind": "outcome", "column": outcome, "coverage": "exact", "requirement": "o"},
    ]
    put(ws, "question_map", rows)
    put(ws, "outcome", {"column": outcome, "question_id": None, "concerns": []})


def _with_declared_code(ws, column: str, code: str) -> None:
    """The card of a file that declares ``code`` as user-missing in ``column``."""
    card = ws.get("data_card")
    variables = [
        {**v, "missing_values": [code], "missing_source": "file"} if v["name"] == column else v
        for v in card["variables"]
    ]
    put(ws, "data_card", {**card, "variables": variables})


def _disorder(other: int) -> pd.DataFrame:
    rows = ["None"] * 30 + ["Other"] * other + ["Insomnia"] * 500 + ["Apnea"] * (470 - other)
    return pd.DataFrame({"disorder": rows})


def _levels_rule(ctx, ws) -> None:
    rule = {"kind": "levels", "columns": ["disorder"], "params": {"allowed": ["Insomnia", "Apnea"]}}
    quote = stated(ws, "Insomnia", "Apnea")
    assert one_check(ctx, ws, **rule, id="book", source_mark="codebook", quote=quote)["ok"]
    confirmed(ctx, ws, "book")


def _failing(ws) -> int | None:
    found = [a for a in ws.get("anomalies") if a["id"] == "check:book"]
    return found[0]["counts"]["failing"] if found else None


def test_a_check_counts_a_word_kept_as_an_answer_as_it_counts_any_value(tmp_path):
    ctx, ws = _prepared(tmp_path, _disorder(other=10))
    _levels_rule(ctx, ws)
    assert _failing(ws) == 10  # positive control: the word is an empty cell until it is kept
    _keep(ctx, ws, "disorder")
    assert _failing(ws) == 40


def test_a_check_that_only_a_kept_word_fails_is_an_anomaly(tmp_path):
    ctx, ws = _prepared(tmp_path, _disorder(other=0))
    _levels_rule(ctx, ws)
    assert _failing(ws) is None  # positive control
    _keep(ctx, ws, "disorder")
    assert _failing(ws) == 30


def test_a_check_written_after_the_word_is_kept_reads_it_too(tmp_path):
    ctx, ws = _prepared(tmp_path, _disorder(other=10))
    _keep(ctx, ws, "disorder")
    _levels_rule(ctx, ws)
    assert _failing(ws) == 40


def _empty_cells_requests(ws) -> list[str]:
    requests = handoff.build_snapshot(ws).sensitivity_requests
    return [r.column for r in requests if r.kind == "missing_not_at_random"]


def _kinds_finding(column: str, not_asked: int, stopped: int, left: int) -> dict:
    return Finding(
        id=f"screen:blank_kinds:{column}",
        check_id="blank_kinds",
        category="completeness",
        columns=[column],
        counts={
            "n_missing": not_asked + stopped + left,
            "n_not_asked": not_asked,
            "n_stopped": stopped,
            "n_left_blank": left,
        },
    ).model_dump(mode="json")


def _with_empty_y(tmp_path):
    ctx, ws = _prepared(tmp_path, _coded_table())
    _map(ws)
    _with_declared_code(ws, "y", "9")
    derived.refresh_split(ctx, ws)
    return ctx, ws


def test_a_column_empty_only_where_no_row_has_a_value_asks_for_no_mnar(tmp_path):
    ctx, ws = _with_empty_y(tmp_path)
    assert _empty_cells_requests(ws) == ["y"]  # positive control: an empty cell asks for it
    put(ws, "findings", [*(ws.get("findings") or []), _kinds_finding("y", 3, 0, 0)])
    assert _empty_cells_requests(ws) == []


def test_the_other_empty_cells_of_a_gated_column_still_ask(tmp_path):
    ctx, ws = _with_empty_y(tmp_path)
    put(ws, "findings", [*(ws.get("findings") or []), _kinds_finding("y", 7, 6, 5)])
    (asked,) = [r for r in derived.sensitivity_requests(ws) if r.id == "mnar:y"]
    assert "7 of its empty cells sit at levels where no row has a value" in asked.reason
    assert "this analysis does not cover them" in asked.reason


def test_a_population_column_asks_for_no_mnar(tmp_path):
    ctx, ws = _with_empty_y(tmp_path)
    rows = [
        {"kind": "exposure", "column": "x", "coverage": "exact", "requirement": "e"},
        {"kind": "population", "column": "y", "coverage": "exact", "requirement": "p"},
    ]
    put(ws, "question_map", rows)
    assert _empty_cells_requests(ws) == []
    # positive control: the same column as the outcome asks for it
    _map(ws)
    assert _empty_cells_requests(ws) == ["y"]


def _coded_table() -> pd.DataFrame:
    rng = np.random.default_rng(3)
    y = ["1"] * 497 + ["0"] * 500 + ["9"] * 3
    return pd.DataFrame({"x": rng.normal(size=1000).round(4), "y": y})


def _kept_word_table(rarest: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(5)
    y = ["None"] * 600 + ["A"] * (400 - rarest) + ["B"] * rarest
    return pd.DataFrame({"x": rng.normal(size=1000).round(4), "y": y})


def _keep(ctx, ws, column: str = "y", word: str = "None") -> None:
    step = {
        "kind": "keep_word_as_level",
        "column": column,
        "cites": f"token_as_missing:{word}",
        "codes": [word],
    }
    with as_researcher():
        assert call(ctx, ws, "write_recipe_step", **step)["ok"]


def test_the_strength_of_a_pair_counts_a_kept_word_from_the_cleaned_table(tmp_path):
    ctx, ws = _prepared(tmp_path, _kept_word_table())
    _map(ws)
    _keep(ctx, ws)
    share = ws.get("split")["fractions"]["confirmation"]
    pair = handoff.build_snapshot(ws).pair_fitness[0]
    assert f"{200 * share:.1f} events per parameter" in pair.sample_strength.reason


def test_a_kept_word_gives_an_exposure_its_contrast(tmp_path):
    y = np.random.default_rng(1).normal(size=1000).round(4)
    frame = pd.DataFrame({"x": ["None"] * 300 + ["Yes"] * 700, "y": y})
    ctx, ws = _prepared(tmp_path, frame)
    _map(ws)
    derived.refresh_split(ctx, ws)
    before = handoff.build_snapshot(ws).pair_fitness[0]
    assert before.claim_ceiling == "descriptive"  # positive control: one level is no contrast
    _keep(ctx, ws, "x")
    pair = handoff.build_snapshot(ws).pair_fitness[0]
    assert "no contrast" not in pair.positivity.reason and pair.claim_ceiling == "association"


def test_a_numeric_column_left_with_two_levels_by_the_recipe_counts_its_levels(tmp_path):
    frame = pd.DataFrame(
        {
            "x": np.random.default_rng(7).normal(size=900).round(4),
            "y": ["1"] * 450 + ["2"] * 440 + ["-9"] * 10,
        }
    )
    ctx, ws = _prepared(tmp_path, frame)
    _map(ws)
    _with_declared_code(ws, "y", "-9")
    derived.refresh_split(ctx, ws)
    counted = ws.get("pair_complete")
    assert counted["distinct"]["y"] == 2 and counted["level_counts"]["y"] == [450, 440]


def test_the_published_card_counts_a_kept_word_as_filled(tmp_path):
    ctx, ws = _prepared(tmp_path, _kept_word_table())
    assert ws.get("data_card")["variables"][1]["summary"]["n_missing"] == 600  # control
    assert "high_missing" in ws.get("data_card")["variables"][1]["flags"]
    _keep(ctx, ws)
    found = next(v for v in handoff._card(ws).variables if v.name == "y")
    assert (found.summary.n_valid, found.summary.n_missing, found.summary.n_distinct) == (
        1000,
        0,
        3,
    )
    assert "high_missing" not in found.flags


def test_a_declared_code_counts_as_no_level_so_the_pair_keeps_its_strength(tmp_path):
    ctx, ws = _prepared(tmp_path, _coded_table())
    _map(ws)
    derived.refresh_split(ctx, ws)
    assert 0 in [n or 0 for n in ws.get("pair_complete")["level_counts"]["y"]]  # control
    _with_declared_code(ws, "y", "9")
    derived.refresh_split(ctx, ws)
    counted = ws.get("pair_complete")
    assert counted["columns"]["y"] == 997 and counted["level_counts"]["y"] == [500, 497]
    assert counted["pairs"] == [["x", "y", 997]] and ws.get("split")["n_complete"] == 997


def test_a_declared_code_is_an_empty_cell_for_the_sensitivity_request(tmp_path):
    ctx, ws = _prepared(tmp_path, _coded_table())
    _map(ws)
    derived.refresh_split(ctx, ws)
    assert not _empty_cells_requests(ws)  # positive control: the code counts as a filled cell
    _with_declared_code(ws, "y", "9")
    derived.refresh_split(ctx, ws)
    assert _empty_cells_requests(ws) == ["y"]
