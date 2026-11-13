import json

import numpy as np
import pandas as pd
import pytest
from logos_contract import JobRequest, JobResult
from logos_contract.jobs import TableAsk, TableCall, TableRecipe
from logos_tables.firewall import check_answers
from logos_tables.ops import answer, exposure_scan, impute_sensitivity
from logos_tables.reading import read_dataset
from logos_tables.tiers import REFUSED_BEFORE_UNSEAL

from logos_runner import __version__
from logos_runner.firewall import FirewallError, TableNames, check
from logos_runner.table import table
from tests.helpers import FILENAME, write_csv
from tests.test_local import LocalPlatform, local_worker

VERSION = "00000000-0000-0000-0000-000000000001"
STEP = {"kind": "set_missing_codes", "column": "y", "cites": "a1", "codes": ["-99"]}
RANGE = {"id": "range:age", "kind": "range", "columns": ["age"], "params": {"max": 50}}


def calls() -> list[TableCall]:
    missingness = {"numeric": ["age", "y"], "high": 0.5, "low": 0.1, "min_cell": 5, "max_levels": 5}
    order = {
        "groups": {"years": ["age", "y"]},
        "min_cell": 5,
        "violation_max": 0.9,
        "ordinal_max_levels": 2,
    }
    return [
        TableCall(op="quality", args={"min_cell": 5}),
        TableCall(op="keys", args={"columns": ["group", "age", "absent"]}),
        TableCall(op="hash"),
        TableCall(op="missingness", args=missingness),
        TableCall(op="text_variants"),
        TableCall(op="checks", args={"checks": [RANGE]}),
        TableCall(op="order_candidates", args=order),
        TableCall(op="recipe", args={"steps": [STEP]}),
        TableCall(op="complete", args={"groups": [["age"], ["age", "y"]]}),
        TableCall(op="leakage", args={"outcome": "group", "threshold": 0.5}),
        TableCall(
            op="overlap", args={"column": "liked", "levels": ["yes", "maybe"], "numeric": False}
        ),
    ]


def make_request(sha256, ask: TableAsk | None = None) -> JobRequest:
    return JobRequest(
        kind="table",
        dataset_version_id=VERSION,
        snapshot_sha256=sha256,
        table=ask or TableAsk(filename=FILENAME, calls=calls(), unsealed=True),
    )


def expected(path, ask: TableAsk) -> list[dict]:
    return answer(read_dataset(path, ask.filename, ask.max_unpacked_bytes).frame, ask)


def posted_form(answers: list[dict]) -> list[dict]:
    return JobResult(status="done", table=answers, runner_version=__version__).model_dump(
        mode="json"
    )["table"]


def test_a_table_job_answers_as_the_operations_do(dataset):
    path, sha256, _ = dataset
    request = make_request(sha256)
    result, names = table(request, path)
    assert result.status == "done" and result.table == expected(path, request.table)
    assert {"group", "age", "y", "liked"} <= names.columns
    assert {"a", "b", "yes", "no"} <= names.levels


def test_a_real_answer_to_every_operation_passes_the_firewall(dataset):
    path, sha256, _ = dataset
    request = make_request(sha256)
    result, names = table(request, path)
    assert {c.op for c in request.table.calls} == {
        "quality", "keys", "hash", "missingness", "text_variants", "checks",
        "order_candidates", "recipe", "complete", "leakage", "overlap",
    }  # fmt: skip
    assert check(result, request, names) == result
    assert len(result.table) == len(request.table.calls)


def test_the_local_worker_opens_the_registered_file_and_posts_the_same_answers(dataset, tmp_path):
    path, sha256, _ = dataset
    request = make_request(sha256)
    platform = LocalPlatform(request)
    assert local_worker(platform, tmp_path, path, sha256, "standard").run_once()
    (posted,) = platform.results
    assert posted["status"] == "done"
    assert posted["table"] == posted_form(expected(path, request.table))
    assert path.exists()


def test_strict_disclosure_rounds_the_counts_and_shares_of_table_answers(dataset, tmp_path):
    path, sha256, _ = dataset
    request = make_request(sha256).model_copy(update={"disclosure": "strict"})
    platform = LocalPlatform(request)
    assert local_worker(platform, tmp_path, path, sha256, "strict").run_once()
    (posted,) = platform.results
    exact = posted_form(expected(path, request.table))
    by_op = {c.op: a for c, a in zip(request.table.calls, posted["table"], strict=True)}
    assert by_op["hash"]["rows"] % 10 == 0 and by_op["hash"]["hash"] == exact[2]["hash"]
    assert all(n % 10 == 0 for n in by_op["complete"]["complete"])
    assert by_op["checks"]["runs"]["range:age"]["failing"] % 10 == 0
    assert by_op != {c.op: a for c, a in zip(request.table.calls, exact, strict=True)}


def test_no_table_answer_shows_the_earliest_or_latest_year():
    from logos_runner.disclosure import table_answers

    found = [{"quality": {"rows": 12, "timeliness": {"min_year": 1999, "max_year": 2024}}}]
    for level in ("standard", "strict"):
        (answer,) = table_answers(found, level)
        assert answer["quality"]["timeliness"]["value"] is None
    assert table_answers(found, "standard")[0]["quality"]["rows"] == 12
    assert table_answers(found, "strict")[0]["quality"]["rows"] == 10


_LEVELS_AT_STRICT = [
    (2, 1000, 2),
    (1, 1000, 1),
    (0, 0, 0),
    (9, 90, 9),
    (2, 15, None),
    (3, 3, None),
    (14, 1000, 10),
    (997, 1000, 1000),
]


@pytest.mark.parametrize(("levels", "filled", "shown"), _LEVELS_AT_STRICT)
def test_strict_answers_keep_a_few_levels_only_with_rows_enough(levels, filled, shown):
    from logos_runner.disclosure import table_answers

    found = [{"distinct": {"x": levels}, "filled": {"x": filled}}]
    (answer,) = table_answers(found, "strict")
    assert answer["distinct"]["x"] == shown
    assert answer["filled"]["x"] % 10 == 0
    assert table_answers(found, "standard") == found


def _statistics_answer() -> dict:
    def signed(x: float) -> dict:
        return {"abs": abs(x), "negative": x < 0}

    numbers = {"mean": 12.345, "sd": 3.456, "min": -40.0, "p25": 9.0, "median": 12.0}
    numbers |= {"p75": 15.0, "max": 900.0, "p1": -7.0, "p99": 30.0}
    return {
        "statistics": {"y": {k: signed(v) for k, v in numbers.items()}, "few": None},
        "level_rows": {"g": {"counts": {"A": 123, "B": None, "gone": 0}, "unlisted": 3}},
    }


def test_a_strict_answer_never_shows_a_level_with_rows_as_a_level_no_cell_holds():
    from logos_runner.disclosure import table_answers

    counts = {"A": 50, "B": 3, "C": 4, "gone": 0}
    found = {"level_rows": {"g": {"counts": counts, "unlisted": 0}}}
    (strict,) = table_answers([found], "strict")
    assert strict["level_rows"]["g"]["counts"] == {"A": 50, "B": None, "C": None, "gone": 0}
    (standard,) = table_answers([found], "standard")
    assert standard["level_rows"]["g"]["counts"] == counts  # positive control: the rows are there


def test_a_standard_answer_shows_the_tails_in_place_of_the_extremes():
    from logos_runner.disclosure import table_answers

    (answer,) = table_answers([_statistics_answer()], "standard")
    found = answer["statistics"]["y"]
    assert found["min"] == {"abs": 7.0, "negative": True}
    assert found["max"] == {"abs": 30.0, "negative": False}
    assert found["p25"]["abs"] == 9.0 and "p1" not in found and "p99" not in found
    assert answer["statistics"]["few"] is None
    assert answer["level_rows"]["g"]["counts"]["A"] == 123


def test_a_strict_answer_shows_no_extreme_or_quantile_and_rounds_the_rest():
    from logos_runner.disclosure import table_answers

    (answer,) = table_answers([_statistics_answer()], "strict")
    found = answer["statistics"]["y"]
    assert found["mean"]["abs"] == 12.0 and found["sd"]["abs"] == 3.5
    assert [found[k] for k in ("min", "p25", "median", "p75", "max")] == [None] * 5
    assert "p1" not in found and "p99" not in found
    level = answer["level_rows"]["g"]
    assert level["counts"] == {"A": 120, "B": None, "gone": 0}
    assert level["unlisted"] == 3  # a number of levels: rounded to 10 it would read as none


def test_the_firewall_lets_statistics_and_level_rows_through(dataset):
    path, _, _ = dataset
    args = {"groups": [], "statistics": ["age"], "level_rows": {"group": ["a"]}, "min_cell": 5}
    ask = TableAsk(filename=FILENAME, calls=[TableCall(op="complete", args=args)], unsealed=True)
    (found,) = expected(path, ask)
    assert found["statistics"]["age"] is not None  # positive control: there is something to check
    check_answers([found], ask, TableNames(frozenset({"age", "group"})))


@pytest.mark.parametrize(("levels", "filled", "shown"), _LEVELS_AT_STRICT)
def test_a_strict_summary_keeps_a_few_levels_only_with_rows_enough(levels, filled, shown):
    from logos_contract.artifacts import Summary
    from logos_contract.jobs import Recomputed

    from logos_runner.disclosure import recomputed

    summary = Summary(n_valid=filled, n_missing=0, n_distinct=levels)
    (item,) = recomputed([Recomputed(name="x", summary=summary)], {}, "strict")
    assert item.summary.n_distinct == shown
    assert item.summary.n_valid % 10 == 0


def test_a_two_level_column_keeps_its_levels_through_a_strict_table_job(dataset, tmp_path):
    path, sha256, _ = dataset
    ask = TableAsk(
        filename=FILENAME,
        calls=[TableCall(op="complete", args={"groups": [["group"]], "distinct": ["group"]})],
        unsealed=True,
    )
    request = make_request(sha256, ask).model_copy(update={"disclosure": "strict"})
    platform = LocalPlatform(request)
    assert local_worker(platform, tmp_path, path, sha256, "strict").run_once()
    (posted,) = platform.results
    exact = expected(path, ask)[0]
    assert 2 <= exact["distinct"]["group"] < 10  # the rounding to 10 would show this as 0 or 10
    assert posted["table"][0]["distinct"] == exact["distinct"]
    assert posted["table"][0]["filled"]["group"] % 10 == 0


def test_a_changed_file_answers_snapshot_changed(dataset, tmp_path):
    path, _, _ = dataset
    request = make_request("0" * 64)
    assert table(request, path)[0].status == "snapshot_changed"
    platform = LocalPlatform(request)
    local_worker(platform, tmp_path, path, "0" * 64).run_once()
    assert platform.results[0]["status"] == "snapshot_changed"


def test_a_recipe_that_cannot_apply_answers_its_error_and_passes(dataset):
    path, sha256, _ = dataset
    recipe = TableRecipe(steps=[{"kind": "cast", "column": "y", "cites": "a1", "type": "weird"}])
    ask = TableAsk(filename=FILENAME, recipe=recipe, calls=[TableCall(op="hash")])
    request = make_request(sha256, ask)
    result, names = table(request, path)
    assert result.table == [{"error": "the recipe cannot be applied (unknown cast type 'weird')"}]
    assert check(result, request, names) == result


def test_a_word_the_recipe_keeps_stays_an_answer_in_the_table_the_runner_reads(tmp_path):
    frame = pd.DataFrame({"disorder": ["None"] * 30 + ["Apnea"] * 20, "n": range(50)})
    path, sha256 = write_csv(frame, tmp_path)
    calls = [TableCall(op="quality", args={"min_cell": 5})]
    keep = {"kind": "keep_word_as_level", "column": "disorder", "cites": "a1", "codes": ["None"]}

    def completeness(recipe):
        ask = TableAsk(filename=FILENAME, recipe=recipe, calls=calls)
        result, names = table(make_request(sha256, ask), path)
        return result.table[0]["quality"]["columns"]["disorder"]["completeness"]["value"]

    assert completeness(None) == 0.4  # positive control: without the step the word is missing
    assert completeness(TableRecipe(steps=[keep])) == 1.0


def test_text_variants_name_the_column_and_pass(tmp_path):
    frame = pd.DataFrame({"note": ["it’s fine"] * 6 + ["plain"] * 6, "n": range(12)})
    path, sha256 = write_csv(frame, tmp_path)
    ask = TableAsk(filename=FILENAME, calls=[TableCall(op="text_variants")])
    request = make_request(sha256, ask)
    result, names = table(request, path)
    assert result.table[0]["variants"][0]["id"] == "text:note"
    assert check(result, request, names) == result


def test_a_unit_break_passes_the_firewall(tmp_path):
    month = [m for m in range(1, 25) for _ in range(40)]
    rng = np.random.default_rng(7)
    weight = rng.normal(80, 12, len(month)) * np.where(np.array(month) >= 13, 2.2, 1.0)
    path, sha256 = write_csv(pd.DataFrame({"month": month, "weight": weight}), tmp_path)
    missingness = {
        "numeric": ["month", "weight"], "high": 0.5, "low": 0.1, "min_cell": 5, "max_levels": 5,
    }  # fmt: skip
    ask = TableAsk(filename=FILENAME, calls=[TableCall(op="missingness", args=missingness)])
    request = make_request(sha256, ask)
    result, names = table(request, path)
    assert check(result, request, names) == result
    assert result.table[0]["unit_breaks"] == [{"column": "weight", "by": "month", "cut": 13.0}]


def test_a_level_below_min_cell_is_not_a_label(tmp_path):
    frame = pd.DataFrame({"g": ["a"] * 6 + ["b"] * 6 + ["rare"], "x": range(13)})
    path, sha256 = write_csv(frame, tmp_path)
    missingness = {"numeric": ["x"], "high": 0.5, "low": 0.1, "min_cell": 5, "max_levels": 5}
    ask = TableAsk(filename=FILENAME, calls=[TableCall(op="missingness", args=missingness)])
    _, names = table(make_request(sha256, ask), path)
    assert {"a", "b"} <= names.levels and "rare" not in names.levels


def test_a_request_cannot_lower_the_rows_a_level_label_needs(tmp_path):
    frame = pd.DataFrame({"g": ["a"] * 6 + ["rare"], "x": range(7)})
    path, sha256 = write_csv(frame, tmp_path)
    missingness = {"numeric": ["x"], "high": 0.5, "low": 0.1, "min_cell": 1, "max_levels": 5}
    ask = TableAsk(filename=FILENAME, calls=[TableCall(op="missingness", args=missingness)])
    _, names = table(make_request(sha256, ask), path)
    assert "a" in names.levels and "rare" not in names.levels


def test_a_job_whose_operations_name_no_level_lets_no_label_through(tmp_path):
    frame = pd.DataFrame({"g": ["a"] * 6 + ["b"] * 6, "x": range(12)})
    path, sha256 = write_csv(frame, tmp_path)
    ask = TableAsk(filename=FILENAME, calls=[TableCall(op="hash")])
    _, names = table(make_request(sha256, ask), path)
    assert names.levels == frozenset() and {"g", "x"} <= names.columns


# -- the firewall ------------------------------------------------------------------------------

NAMES = TableNames(frozenset({"age"}), frozenset({"yes"}))
SECRET = "Jane Doe, 34 Elm Street"


def fake(*answers, **changes) -> JobResult:
    fields = dict(status="done", table=list(answers), runner_version=__version__)
    return JobResult(**(fields | changes))


def one_call_request() -> JobRequest:
    ask = TableAsk(filename=FILENAME, calls=[TableCall(op="keys", args={"columns": ["age"]})])
    return make_request("0" * 64, ask)


MISSING = {"column": "age", "by": "age", "kind": "structured_missingness"}
VARIANT = {"id": "text:age", "kind": "text_variants", "columns": ["age"], "source": "code"}


@pytest.mark.parametrize(
    "allowed",
    [
        {"keys": {"age": {"unique": True, "missing": 0, "row_sequence": False}}},
        {"patterns": [MISSING | {"levels": {"yes": 0.5}}]},
        {"variants": [VARIANT | {"counts": {"n_changed": 3}}]},
        {"hash": "a" * 64, "rows": 3},
        {"error": "a step cannot be applied (KeyError)"},
        {"error": "the recipe cannot be applied (unknown step kind 'age')"},
    ],
)
def test_the_firewall_passes_allowed_strings(allowed):
    result = fake(allowed)
    assert check(result, one_call_request(), NAMES) == result


@pytest.mark.parametrize(
    "planted",
    [
        {"keys": {SECRET: {"unique": True}}},
        {"patterns": [MISSING | {"levels": {SECRET: 0.5}}]},
        {"variants": [VARIANT | {"id": "text:salary"}]},
        {"flags": [{"column": "age", "flag": f"the cell says {SECRET}"}]},
        {"hash": "A" * 64},
        {"error": f"a step cannot be applied (cell {SECRET!r} is bad)"},
        {"error": "boom"},
        {"error": f"a step cannot be applied (unknown step kind {SECRET!r})"},
    ],
    ids=["key", "level", "composite", "free text", "digest", "error text", "error form", "repr"],
)
def test_the_firewall_refuses_a_string_that_is_not_allowed(planted):
    with pytest.raises(FirewallError, match="not allowed"):
        check(fake(planted), one_call_request(), NAMES)


def test_the_firewall_refuses_a_negative_count():
    with pytest.raises(FirewallError, match="negative"):
        check(fake({"hash": "a" * 64, "rows": -1}), one_call_request(), NAMES)


def test_the_firewall_refuses_a_wrong_number_of_answers():
    with pytest.raises(FirewallError, match="do not match"):
        check(fake({"rows": 1}, {"rows": 1}), one_call_request(), NAMES)
    with pytest.raises(FirewallError, match="do not match"):
        check(fake(), one_call_request(), NAMES)


def test_a_firewall_failure_posts_a_technical_failure(dataset, tmp_path, monkeypatch):
    path, sha256, _ = dataset
    request = make_request(sha256, one_call_request().table)
    monkeypatch.setattr("logos_runner.worker.table", lambda *_: (fake({"rows": -1}), NAMES))
    platform = LocalPlatform(request)
    local_worker(platform, tmp_path, path, sha256).run_once()
    assert platform.results[0]["error"] == "FirewallError in firewall"


# -- relations ---------------------------------------------------------------------------------


def relations_frame() -> pd.DataFrame:
    n = 120
    drop = [-float(i) for i in range(n)]
    return pd.DataFrame(
        {
            "up": range(n),
            "down": drop,
            "g": ["a"] * 60 + ["b"] * 54 + ["rare"] * 3 + ["rarer"] * 3,
        }
    )


def relations_ask() -> TableAsk:
    args = {
        "columns": [
            {"name": "up", "kind": "numeric"},
            {"name": "down", "kind": "numeric"},
            {"name": "g", "kind": "categorical", "levels": ["a", "b"]},
        ],
        "related": ["up", "down"],
        "population": [{"variable": "up", "min": 0, "max": 1000}],
        "min_cell": 5,
        "max_levels": 5,
    }
    return TableAsk(filename=FILENAME, calls=[TableCall(op="relations", args=args)])


def test_a_relations_answer_with_negative_numbers_passes_the_firewall(tmp_path):
    path, sha256 = write_csv(relations_frame(), tmp_path)
    request = make_request(sha256, relations_ask())
    result, names = table(request, path)
    answer_ = result.table[0]
    assert answer_["correlation"]["matrix"] == [[1.0, -1.0], [-1.0, 1.0]]
    assert answer_["columns"]["down"]["mean"] < 0
    assert check(result, request, names) == result


def test_a_rare_level_is_never_a_string_of_the_checked_relations_answer(tmp_path):
    path, sha256 = write_csv(relations_frame(), tmp_path)
    request = make_request(sha256, relations_ask())
    result, names = table(request, path)
    checked = check(result, request, names)
    assert "rare" not in json.dumps(checked.table)
    assert checked.table[0]["columns"]["g"]["merged"] == {"levels": 2, "count": 6}
    assert {"a", "b"} <= names.levels and "rare" not in names.levels


def test_a_negative_number_outside_the_allowed_places_of_a_relations_answer_is_refused(tmp_path):
    path, sha256 = write_csv(relations_frame(), tmp_path)
    request = make_request(sha256, relations_ask())
    result, names = table(request, path)
    result.table[0]["columns"]["g"]["merged"]["count"] = -1
    with pytest.raises(FirewallError):
        check(result, request, names)


def test_a_relations_answer_with_an_injected_string_is_refused(tmp_path):
    path, sha256 = write_csv(relations_frame(), tmp_path)
    request = make_request(sha256, relations_ask())
    result, names = table(request, path)
    result.table[0]["columns"]["g"]["levels"][0]["label"] = SECRET
    with pytest.raises(FirewallError):
        check(result, request, names)


def test_the_fixed_relations_errors_pass_and_any_other_error_text_is_refused(tmp_path):
    path, sha256 = write_csv(relations_frame(), tmp_path)
    ask = relations_ask()
    ask.calls[0].args["related"] = ["absent"]
    request = make_request(sha256, ask)
    result, names = table(request, path)
    assert result.table == [{"error": "a column of the request is not in the table"}]
    assert check(result, request, names) == result
    result.table[0]["error"] = f"column {SECRET} is not in the table"
    with pytest.raises(FirewallError):
        check(result, request, names)


ODD = {
    "suspect_codes": [{"column": "age", "value": 999.0, "negative": True, "n_rows": None}],
    "near_copies": {"pairs": [["age", "age"]], "compared": 2, "limited": False},
    "scale_shifts": [{"column": "age", "by": "age", "levels": ["yes"], "power": 10}],
    "extremes": [
        {"column": "age", "n_beyond": None, "skew": 0.6, "negative": True, "lopsided": True}
    ],
}


def test_the_firewall_passes_the_numeric_oddities_of_the_missingness_answer():
    result = fake({"patterns": [], "n_missing": {}, **ODD})
    assert check(result, one_call_request(), NAMES) == result


@pytest.mark.parametrize("key", ["suspect_codes", "near_copies", "scale_shifts", "extremes"])
def test_the_firewall_refuses_a_foreign_word_in_the_numeric_oddities(key):
    planted = {"suspect_codes": [{"column": SECRET, "value": 1.0}]}
    if key == "extremes":
        planted = {"extremes": [{"column": SECRET, "n_beyond": 9, "skew": 0.6}]}
    if key == "near_copies":
        planted = {"near_copies": {"pairs": [["age", SECRET]]}}
    if key == "scale_shifts":
        planted = {"scale_shifts": [{"column": "age", "by": "age", "levels": [SECRET]}]}
    with pytest.raises(FirewallError, match="not allowed"):
        check(fake({"patterns": [], "n_missing": {}, **planted}), one_call_request(), NAMES)


def test_the_firewall_refuses_a_negative_skew_in_the_extremes():
    planted = {"extremes": [{"column": "age", "n_beyond": 9, "skew": -0.6}]}
    with pytest.raises(FirewallError, match="negative"):
        check(fake({"patterns": [], "n_missing": {}, **planted}), one_call_request(), NAMES)


def test_the_firewall_refuses_a_key_the_oddities_do_not_write():
    planted = {"near_copies": {"pairs": [], "correlation_of_pair": 0.99}}
    with pytest.raises(FirewallError, match="not allowed"):
        check(fake(planted), one_call_request(), NAMES)


def test_a_table_job_with_a_planted_error_passes_the_firewall(tmp_path):
    rng = pd.Series(range(200), dtype=float)
    frame = pd.DataFrame(
        {
            "x": rng,
            "copy": rng * 2 + 1,
            "credits": [999.0 if i < 10 else 12.0 + i % 5 for i in range(200)],
        }
    )
    path, sha256 = write_csv(frame, tmp_path)
    args = {
        "numeric": ["x", "copy", "credits"],
        "high": 0.5,
        "low": 0.1,
        "min_cell": 5,
        "max_levels": 5,
    }
    ask = TableAsk(filename=FILENAME, calls=[TableCall(op="missingness", args=args)])
    request = make_request(sha256, ask)
    result, names = table(request, path)
    assert result.status == "done"
    (found,) = result.table
    assert found["suspect_codes"][0]["column"] == "credits"
    assert ["x", "copy"] in found["near_copies"]["pairs"]
    assert check(result, request, names) == result


def test_the_parts_of_a_split_by_unit_pass_the_firewall(dataset):
    path, sha256, _ = dataset
    split = {
        "seed_sha256": sha256,
        "fractions": {"confirmation": 0.8, "reserve": 0.2},
        "unit_column": "age",
    }
    ask = TableAsk(
        filename=FILENAME,
        calls=[TableCall(op="complete", args={"groups": [["age"]], "split": split})],
    )
    request = make_request(sha256, ask)
    result, names = table(request, path)
    (found,) = result.table
    assert set(found) == {"rows", "complete", "parts", "mask_digest", "overlap"}
    assert check(result, request, names) == result


def _sensitivity_answer() -> dict:
    rows = 60
    frame = pd.DataFrame(
        {
            "age": [float(i % 7) for i in range(rows)],
            "y": [None if i % 5 == 0 else float((i * 7) % 11) for i in range(rows)],
        }
    )
    args = {
        "outcome": "y",
        "exposure": "age",
        "seed": 3,
        "imputations": 3,
        "deltas": [-1.0, 1.0],
        "sesoi": 0.1,
        "min_cell": 5,
    }
    return impute_sensitivity(frame, args)


NAMES_Y = TableNames(frozenset({"age", "y"}), frozenset())


def test_the_firewall_passes_a_sensitivity_answer_and_refuses_a_signed_number_in_it():
    answer_ = _sensitivity_answer()
    assert answer_["imputed"]["status"] == "pass"
    assert check(fake(answer_), one_call_request(), NAMES_Y).table == [answer_]
    answer_["imputed"]["grid"][0]["estimate"] = -0.2
    with pytest.raises(FirewallError, match="negative"):
        check(fake(answer_), one_call_request(), NAMES_Y)


def test_the_firewall_refuses_a_foreign_word_in_a_sensitivity_answer():
    answer_ = _sensitivity_answer()
    answer_["imputed"]["grid"][0][SECRET] = 1.0
    with pytest.raises(FirewallError, match="not allowed"):
        check(fake(answer_), one_call_request(), NAMES_Y)


def test_the_firewall_passes_the_fixed_reason_of_a_sensitivity_answer_that_failed():
    failed = {"imputed": {"status": "fail", "reason": "categorical_missing"}}
    assert check(fake(failed), one_call_request(), NAMES_Y).table == [failed]


def _scan_answer() -> dict:
    rows = 80
    frame = pd.DataFrame(
        {
            "age": [float(i % 9) for i in range(rows)],
            "flag": [float(i % 2) for i in range(rows)],
            "y": [float((i * 7) % 11 - 5) for i in range(rows)],
        }
    )
    args = {
        "outcomes": ["y"],
        "exposures": ["age", "flag"],
        "adjust": {"y": []},
        "min_rows": 30,
        "min_cell": 5,
    }
    return exposure_scan(frame, args)


NAMES_SCAN = TableNames(frozenset({"age", "flag", "y"}), frozenset())


def test_the_firewall_passes_an_exposure_scan_answer_with_no_row_in_it():
    answer_ = _scan_answer()
    assert len(answer_["exposure_scan"]["tests"]) == 2
    out = check(fake(answer_), one_call_request(), NAMES_SCAN)
    assert out.table == [answer_]


def test_the_firewall_refuses_a_negative_or_a_foreign_entry_in_an_exposure_scan_answer():
    answer_ = _scan_answer()
    answer_["exposure_scan"]["tests"][0]["estimate"] = -0.2
    with pytest.raises(FirewallError, match="negative"):
        check(fake(answer_), one_call_request(), NAMES_SCAN)
    foreign = _scan_answer()
    foreign["exposure_scan"]["tests"][0][SECRET] = 1.0
    with pytest.raises(FirewallError, match="not allowed"):
        check(fake(foreign), one_call_request(), NAMES_SCAN)
    unnamed = _scan_answer()
    unnamed["exposure_scan"]["tests"][0]["exposure"] = SECRET
    with pytest.raises(FirewallError, match="not allowed"):
        check(fake(unnamed), one_call_request(), NAMES_SCAN)


def _scan_ask(sha256: str, *parts: str) -> TableAsk:
    rows = {
        "seed_sha256": sha256,
        "fractions": {"exploration": 0.5, "confirmation": 0.5},
        "parts": list(parts),
    }
    args = {"outcomes": ["y"], "exposures": ["age"], "min_rows": 3, "min_cell": 1, "rows": rows}
    return TableAsk(filename=FILENAME, calls=[TableCall(op="exposure_scan", args=args)])


def test_a_table_job_scans_the_exploration_rows_before_unseal_past_the_firewall(dataset):
    path, sha256, _ = dataset
    request = make_request(sha256, _scan_ask(sha256, "exploration"))
    result, names = table(request, path)
    (found,) = result.table
    assert set(found["exposure_scan"]) == {"tests", "skipped", "n_rows"}
    assert 0 < found["exposure_scan"]["n_rows"] < len(read_dataset(path, FILENAME, 10**9).frame)
    assert [t["exposure"] for t in found["exposure_scan"]["tests"]] == ["age"]
    assert check(result, request, names) == result


def test_a_table_job_refuses_a_scan_of_the_confirmation_rows_even_after_unseal(dataset):
    path, sha256, _ = dataset
    ask = _scan_ask(sha256, "confirmation")
    result, _ = table(make_request(sha256, ask), path)
    assert result.table == [{"error": REFUSED_BEFORE_UNSEAL}]
    unsealed = ask.model_copy(update={"unsealed": True})
    result, _ = table(make_request(sha256, unsealed), path)
    assert result.table == [{"exposure_scan": {"reason": "exploration_rows_only"}}]


def test_before_unseal_a_call_reading_the_outcome_with_the_exposure_is_refused(dataset):
    path, sha256, _ = dataset
    leakage = TableCall(op="leakage", args={"outcome": "y", "threshold": 0.5})
    screen_args = {"exposure": {"name": "age", "kind": "numeric"}, "min_cell": 5, "max_levels": 5}
    screen = TableCall(
        op="covariate_screen",
        args={**screen_args, "candidates": [{"name": "y", "kind": "numeric"}]},
    )
    other = TableCall(
        op="covariate_screen",
        args={**screen_args, "candidates": [{"name": "group", "kind": "categorical"}]},
    )
    calls_ = [leakage, other, screen, TableCall(op="hash")]
    before = TableAsk(filename=FILENAME, calls=calls_, outcome="y", exposure="age")
    request = make_request(sha256, before)
    result, names = table(request, path)
    refused = {"error": REFUSED_BEFORE_UNSEAL}
    assert [a == refused for a in result.table] == [False, False, True, False]
    assert "covariate_screen" in result.table[1] and "hash" in result.table[3]
    assert check(result, request, names) == result  # the refusal passes the firewall

    after = make_request(sha256, before.model_copy(update={"unsealed": True}))
    ran, _ = table(after, path)
    assert all(a != refused for a in ran.table)
    assert result.table[0]["flags"] is not None and ran.table[0] == result.table[0]
    assert "covariate_screen" in ran.table[2]
