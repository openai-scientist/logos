import json

import pandas as pd
import pytest
from logos_contract import JobRequest, JobResult
from logos_contract.jobs import TableAsk, TableCall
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


def test_a_relations_answer_with_an_injected_string_is_refused(tmp_path):
    path, sha256 = write_csv(relations_frame(), tmp_path)
    request = make_request(sha256, relations_ask())
    result, names = table(request, path)
    result.table[0]["columns"]["g"]["levels"][0]["label"] = SECRET
    with pytest.raises(FirewallError):
        check(result, request, names)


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


def test_the_firewall_refuses_a_foreign_word_in_a_sensitivity_answer():
    answer_ = _sensitivity_answer()
    answer_["imputed"]["grid"][0][SECRET] = 1.0
    with pytest.raises(FirewallError, match="not allowed"):
        check(fake(answer_), one_call_request(), NAMES_Y)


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


def _signed(x):
    return {"abs": abs(x), "negative": x < 0}


@pytest.mark.parametrize(
    ("level", "ones", "mean_shown", "extremes_shown"),
    [
        ("standard", 3, False, False),  # 3 of 1000 cells hold 1: the mean gives them back
        ("standard", 997, False, False),  # and so does what is left of the rows
        ("standard", 400, True, False),  # positive control: a share of many rows stays
        ("strict", 400, True, False),  # strict keeps only the mean and sd of a marginal
    ],
)
def test_a_marginal_of_a_binary_column_gives_back_no_small_count_and_no_extreme(
    level, ones, mean_shown, extremes_shown
):
    from logos_runner.disclosure import table_answers

    stats = {
        k: _signed(v)
        for k, v in {
            "mean": ones / 1000,
            "sd": 0.1,
            "min": 0.0,
            "max": 1.0,
            "p1": 0.0,
            "p99": 1.0,
        }.items()
    }
    found = [{"marginals": {"y": {"n": 1000, "kind": "numeric", "statistics": stats}}}]
    (answer,) = table_answers(found, level, 5)
    shown = answer["marginals"]["y"]["statistics"]
    assert (shown["mean"] is not None) is mean_shown
    if level == "strict":
        assert shown["min"] is None and shown["max"] is None
    else:  # the tails stand in for the extremes
        assert shown["min"] == stats["p1"] and shown["max"] == stats["p99"]
