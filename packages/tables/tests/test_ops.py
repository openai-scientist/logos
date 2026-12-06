import json

import numpy as np
import pandas as pd
import pytest
from logos_contract.jobs import TableAsk, TableCall

from logos_tables.masks import as_missing
from logos_tables.numeric_anomalies import _group_stats
from logos_tables.ops import OPS, answer, answer_calls, stored
from logos_tables.recipe import frame_hash
from logos_tables.relations import UNKNOWN_COLUMN
from logos_tables.split import RESERVE, mask_digest, split_labels
from tests.screening_args import build

RANGE = {
    "id": "pay_range",
    "kind": "range",
    "columns": ["pay"],
    "params": {"min": 0, "max": 1000},
    "source_mark": "model",
}
CUT = {"kind": "set_invalid_missing", "column": "pay", "cites": "check:pay_range"}


@pytest.fixture
def raw():
    """A table as a CSV reader gives it: every cell text, empty cells and NA tokens as text."""
    n = 40
    return pd.DataFrame(
        {
            "id": [str(i) for i in range(n)],
            "setting": ["Remote", "Office", "Hybrid", ""] * (n // 4),
            "pay": [str(100 + i * 10) if i % 9 else "99999" for i in range(n)],
            "years": [str(i % 7) for i in range(n)],
            "exp": [str(i % 7 + (1 if i % 5 else -1)) for i in range(n)],
            "sat": [str(i % 5) if i % 4 != 3 else "NA" for i in range(n)],
            "copy": [str(i % 5) if i % 4 != 3 else "NA" for i in range(n)],
            "quote": ["it’s fine", "it's fine"] * (n // 2),
        }
    )


def _estimate_args() -> dict:
    """A program and its card for the operation ``estimate``, which the registry answers."""
    variables = [
        {
            "name": "setting",
            "position": 0,
            "type": "string",
            "measure": "nominal",
            "measure_source": "code",
            "values": [{"value": v} for v in ("Remote", "Office", "Hybrid")],
            "summary": {"n_valid": 30, "n_missing": 10},
        },
        {
            "name": "sat",
            "position": 1,
            "type": "numeric",
            "measure": "scale",
            "measure_source": "code",
            "summary": {"n_valid": 30, "n_missing": 10},
        },
    ]
    return {
        "program": {
            "experiment_id": "E1",
            "type": "analysis",
            "hypothesis_ids": ["H1"],
            "datasets": ["D1"],
            "baselines": [],
            "metrics": [],
            "controls": [],
            "plan_section": "## E1",
            "family": "anova",
            "outcome": ["sat"],
            "exposure": ["setting"],
        },
        "card": {
            "title": "t",
            "n_rows": 40,
            "n_columns": 2,
            "source": {"filename": "t.csv", "format": "csv", "sha256": "ab" * 32},
            "variables": variables,
        },
        "split": {"seed_sha256": "ab" * 32, "fractions": {"exploration": 0.5}},
        "seed": 1,
    }


def _diagnose_args() -> dict:
    """A linear regression of ``sat`` on ``years`` and ``setting`` for the diagnostic operations."""
    base = _estimate_args()
    years = {
        "name": "years",
        "position": 2,
        "type": "numeric",
        "measure": "scale",
        "measure_source": "code",
        "summary": {"n_valid": 40, "n_missing": 0},
    }
    program = {
        **base["program"],
        "family": "linear_regression",
        "exposure": ["years"],
        "covariates": ["setting"],
    }
    card = {**base["card"], "n_columns": 3, "variables": [*base["card"]["variables"], years]}
    rows = {
        "seed_sha256": "ab" * 32,
        "fractions": {"exploration": 0.5, "confirmation": 0.5},
        "parts": ["exploration"],
    }
    return {
        "program": program,
        "card": card,
        "rows": rows,
        "seed": 1,
        "outcomes": ["sat"],
        "min_cell": 3,
    }


def _calls() -> list[TableCall]:
    args = {
        "quality": {"min_cell": 5},
        "keys": {"columns": ["id", "absent"]},
        "hash": {},
        "missingness": {
            "numeric": ["pay", "years", "exp", "sat"],
            "high": 0.8,
            "low": 0.2,
            "min_cell": 5,
            "max_levels": 10,
        },
        "text_variants": {},
        "checks": {"checks": [RANGE]},
        "order_candidates": {
            "groups": {"years": ["years", "exp"]},
            "min_cell": 5,
            "violation_max": 0.3,
            "ordinal_max_levels": 3,
        },
        "recipe": {"steps": [{**CUT, "check_id": "pay_range"}], "checks": [RANGE]},
        "complete": {"groups": [["setting", "sat"], ["pay", "absent"]]},
        "leakage": {
            "outcome": "sat",
            "threshold": 0.95,
            "columns": ["setting", "pay", "copy", "absent"],
        },
        "overlap": {
            "column": "setting",
            "levels": ["Remote", "In person"],
            "numeric": False,
            "value_map": {"Office": "In person"},
        },
        "relations": {
            "columns": [
                {"name": "sat", "kind": "categorical"},
                {"name": "setting", "kind": "categorical", "levels": ["Remote", "Office"]},
            ],
            "related": ["sat", "setting"],
            "population": [{"variable": "years", "min": 0, "max": 5}],
            "min_cell": 5,
            "max_levels": 5,
        },
        "covariate_screen": {
            "exposure": {"name": "years", "kind": "numeric"},
            "candidates": [
                {"name": "exp", "kind": "numeric"},
                {"name": "setting", "kind": "categorical"},
            ],
            "min_cell": 5,
            "max_levels": 5,
        },
        "collinearity": {
            "exposure": {"name": "years", "kind": "numeric"},
            "covariates": [
                {"name": "exp", "kind": "numeric"},
                {"name": "setting", "kind": "categorical"},
            ],
            "min_cell": 5,
            "max_levels": 5,
        },
        "unit_icc": {
            "column": {"name": "years", "kind": "numeric"},
            "unit": "setting",
            "max_levels": 5,
        },
        "dominance": {
            "outcome": {"name": "sat", "kind": "numeric", "missing": ["NA"]},
            "blocks": [
                {"name": "time", "columns": [{"name": "years", "kind": "numeric"}]},
                {"name": "place", "columns": [{"name": "setting", "kind": "categorical"}]},
            ],
            "rows": {
                "seed_sha256": "ab" * 32,
                "fractions": {"exploration": 0.5, "confirmation": 0.5},
                "parts": ["exploration"],
            },
            "draws": 5,
        },
        "screening": build(numeric=["pay", "years", "exp", "sat"], identifiers=["id"]),
        "cross_rules": {
            "anchors": ["years"],
            "numeric": ["pay", "years", "exp"],
            "categorical": ["setting"],
            "unit_groups": {"years": ["years", "exp"]},
            "min_cell": 5,
            "min_rows": 5,
        },
        "exposure_scan": {
            "outcomes": ["pay"],
            "exposures": ["years"],
            "min_rows": 3,
            "min_cell": 1,
            "rows": {
                "seed_sha256": "ab" * 32,
                "fractions": {"exploration": 0.5, "confirmation": 0.5},
                "parts": ["exploration"],
            },
        },
        "lead_scan": {
            "target": {"name": "years", "kind": "numeric"},
            "candidates": [
                {"name": "exp", "kind": "numeric"},
                {"name": "setting", "kind": "categorical"},
            ],
            "rows": {
                "seed_sha256": "ab" * 32,
                "fractions": {"exploration": 0.5, "confirmation": 0.5},
                "parts": ["exploration"],
            },
            "min_cell": 5,
            "max_levels": 5,
            "permutations": 20,
            "seed": 3,
        },
        "marginals": {"columns": ["sat", "setting", "pay"], "outcomes": ["sat"], "min_cell": 5},
        "balance": {
            "exposure": "setting",
            "covariates": ["pay", "years"],
            "outcomes": ["sat"],
            "min_cell": 5,
        },
        "positivity": {
            "exposure": "setting",
            "covariates": ["pay", "years"],
            "outcomes": ["sat"],
            "min_cell": 5,
        },
        "sparsity": {
            "columns": ["sat", "setting"],
            "below": 10,
            "outcomes": ["sat"],
            "min_cell": 5,
        },
        "missing_by": {
            "exposure": "setting",
            "columns": ["sat", "pay"],
            "by": ["years"],
            "outcomes": ["sat"],
            "min_cell": 5,
        },
        "reliability": {"items": ["years", "exp"], "outcomes": ["sat"], "min_cell": 5},
        "estimate": _estimate_args(),
        "partial_association": {
            "column": "pay",
            "anchors": ["years"],
            "given": ["exp"],
            "rows": {
                "seed_sha256": "ab" * 32,
                "fractions": {"exploration": 0.5, "confirmation": 0.5},
                "parts": ["exploration"],
            },
            "min_rows": 5,
        },
        **dict.fromkeys(("leverage", "residuals", "influence", "spread", "form"), _diagnose_args()),
    }
    assert set(args) == set(OPS)  # every operation is exercised
    return [TableCall(op=op, args=a) for op, a in args.items()]


def test_every_answer_is_json_aggregates_of_the_table(raw):
    calls = _calls()
    answers = answer(raw, TableAsk(filename="t.csv", calls=calls))
    assert len(answers) == len(calls)
    by_op = {c.op: a for c, a in zip(calls, answers, strict=True)}
    json.dumps(answers, allow_nan=False)
    assert by_op["keys"]["keys"]["id"]["unique"] is True and "absent" not in by_op["keys"]["keys"]
    assert by_op["hash"]["rows"] == len(raw)
    assert by_op["checks"]["runs"]["pay_range"]["failing"] == 5
    assert by_op["complete"] == {"rows": 40, "complete": [30, 40]}
    assert by_op["text_variants"]["variants"][0]["columns"] == ["quote"]
    assert [f["column"] for f in by_op["leakage"]["flags"]] == ["copy"]
    # Remote and In person (Office mapped) of Remote, In person, Hybrid
    assert by_op["overlap"]["overlap"] == pytest.approx(0.6667)
    assert by_op["relations"]["n"] == 35 and by_op["relations"]["correlation"]["n_min"] > 0
    screen = by_op["covariate_screen"]["covariate_screen"]
    assert screen["exposure"] == "years"
    assert [t["column"] for t in screen["tests"]] + [s["column"] for s in screen["skipped"]] == [
        "exp",
        "setting",
    ]
    recipe = by_op["recipe"]
    assert recipe["hash"] == recipe["replayed_hash"] != by_op["hash"]["hash"]


def _people():
    return pd.DataFrame(
        {
            "role": ["dev"] * 20 + ["student"] * 10 + [None] * 10,
            "langs": ["py;go"] * 8 + ["go"] * 22 + [None] * 10,
            "y": [1.0] * 12 + [None] * 8 + [2.0] * 10 + [3.0] * 10,
        }
    )


@pytest.mark.parametrize(
    ("levels", "n_rows", "min_cell", "shown"),
    [
        (["student"], 40, 11, {"rows": None, "complete": None}),
        (["dev", "student"], 37, 8, {"rows": None, "complete": None}),
        (["dev"], 40, 11, {"rows": 20, "complete": None}),
        (["dev"], 40, 8, {"rows": 20, "complete": 12}),
    ],
    ids=["few rows", "few rows left out", "few of them not complete", "control: enough rows"],
)
def test_the_rows_within_levels_never_name_a_small_count(levels, n_rows, min_cell, shown):
    asked = {"groups": [["y"]], "within": {"role": {"levels": levels}}, "min_cell": min_cell}
    assert OPS["complete"](_people().iloc[:n_rows], asked)["within"]["role"] == shown


def test_complete_gives_the_statistics_of_a_column_as_sizes_and_signs():
    frame = pd.DataFrame({"y": [-2.0, 0.0, 2.0, 4.0] * 5, "word": ["a"] * 20})
    asked = {"groups": [], "statistics": ["y", "absent"], "min_cell": 5}
    found = OPS["complete"](frame, asked)["statistics"]
    assert set(found) == {"y"}
    assert found["y"]["min"] == {"abs": 2.0, "negative": True}
    assert found["y"]["max"] == {"abs": 4.0, "negative": False}
    assert found["y"]["mean"] == {"abs": 1.0, "negative": False}
    assert found["y"]["p1"] == {"abs": 2.0, "negative": True}
    assert OPS["complete"](frame, {**asked, "min_cell": 11})["statistics"] == {"y": None}
    assert "statistics" not in OPS["complete"](frame, {"groups": []})


def test_a_level_count_never_gives_a_small_level_back_by_subtraction():
    frame = pd.DataFrame({"g": ["A"] * 50 + ["B"] * 30 + ["C"] * 3})
    asked = {"groups": [], "level_rows": {"g": ["A", "B", "C"]}, "min_cell": 5}
    counts = OPS["complete"](frame, asked)["level_rows"]["g"]["counts"]
    assert counts == {"A": 50, "B": None, "C": None}
    frame = pd.DataFrame({"g": ["A"] * 50 + ["B"] * 30 + ["C"] * 3 + ["D"] * 3})
    asked = {"groups": [], "level_rows": {"g": ["A", "B", "C", "D"]}, "min_cell": 5}
    counts = OPS["complete"](frame, asked)["level_rows"]["g"]["counts"]
    assert counts == {"A": 50, "B": 30, "C": None, "D": None}  # the hidden rows reach the floor
    # a value no row holds answers as one a few rows hold, so a listed identifier is not told
    asked = {"groups": [], "level_rows": {"g": ["A", "Z"]}, "min_cell": 5}
    assert OPS["complete"](frame, asked)["level_rows"]["g"]["counts"]["Z"] is None
    # the counts per level and the filled total leave no small level by subtraction either
    frame = pd.DataFrame({"g": ["a"] * 10 + ["rare"] * 2 + ["b"] * 20, "y": [1.0] * 32})
    found = OPS["complete"](frame, {"groups": [["g"]], "per_level": ["g"], "min_cell": 5})
    assert found["complete"] == [32] and found["per_level"]["g"] == [None, 20, None]
    marginals = OPS["marginals"](frame, {"columns": ["g"], "outcomes": ["y"], "min_cell": 5})
    shown = marginals["marginals"]["g"]
    assert shown["n"] - sum(level["count"] for level in shown["levels"]) >= 5
    column = {"name": "g", "kind": "categorical", "levels": ["Z", "rare"]}
    asked = {"columns": [column], "min_cell": 5, "max_levels": 10}
    levels = OPS["relations"](frame, asked)["columns"]["g"]["levels"]
    assert "Z" not in [level["label"] for level in levels]  # absent and rare answer alike


def test_a_declared_missing_code_changes_no_part_of_the_split():
    frame = pd.DataFrame({"y": ["9"] * 10 + ["1"] * 30})
    split = {"seed_sha256": "0" * 64, "fractions": {"confirmation": 1.0}}
    asked = {"groups": [["y"]], "split": split}
    plain = OPS["complete"](frame, asked)
    found = OPS["complete"](frame, {**asked, "missing_codes": {"y": ["9"]}})
    assert found["complete"] == [30] and plain["complete"] == [40]
    assert found["mask_digest"] == plain["mask_digest"] and found["parts"] == plain["parts"]


def test_the_engine_and_a_runner_hash_the_same_table_alike(raw):
    """The engine stores the table as Parquet and reads it back; a runner reads the file. Both
    answer over ``stored``, so the hash does not depend on where the table lives."""
    engine = as_missing(pd.read_parquet(__import__("io").BytesIO(raw.to_parquet())))
    (here,) = answer_calls(engine, [TableCall(op="hash", args={})])
    (there,) = answer(raw, TableAsk(filename="t.csv", calls=[TableCall(op="hash", args={})]))
    assert here == there
    assert frame_hash(as_missing(stored(raw))) == here["hash"]


# -- numeric oddities of the missingness operation -----------------------------------------------


def _oddities(frame, numeric=None, **args):
    """The answer of the missingness operation over a typed table."""
    given = {
        "numeric": list(frame.columns) if numeric is None else numeric,
        "high": 0.8,
        "low": 0.2,
        "min_cell": 5,
        "max_levels": 5,
        **args,
    }
    (found,) = answer_calls(frame, [TableCall(op="missingness", args=given)])
    return found


def _normal(n=2000, seed=1):
    return pd.Series(np.random.default_rng(seed).normal(15, 3, n).round(1))


def test_a_suspect_code_under_min_cell_leaves_no_count():
    x = _normal(400)
    x[:6] = 999
    (found,) = _oddities(pd.DataFrame({"x": x}), min_cell=10)["suspect_codes"]
    assert found["n_rows"] is None


@pytest.mark.parametrize(
    ("zeros", "above", "named"),
    [
        (150, "measure", True),  # 0 in 30% of a measure that starts at 20: the share is no excuse
        (30, "measure", True),  # a few such rows: the same
        # an amount that is 0 on most rows and 5 or more elsewhere, on a grid of 0.01: pinned as a
        # candidate, since 0 for "spent nothing" and 0 for "not recorded" look alike in the table
        (300, "money", True),
        (150, "count", False),  # 0 beside 1, 2, 3: a count that runs on from 0 is no code
    ],
)
def test_a_zero_below_a_measure_is_named_a_suspect_code_whatever_its_share(zeros, above, named):
    rng = np.random.default_rng(5)
    rest = {
        "measure": lambda: rng.normal(80, 12, 500 - zeros).round().clip(min=20),
        "money": lambda: rng.uniform(5, 400, 500 - zeros).round(2),
        "count": lambda: rng.poisson(2.5, 500 - zeros).clip(min=1),
    }[above]()
    x = pd.Series(np.concatenate([np.zeros(zeros), rest]))
    found = [i for i in _oddities(pd.DataFrame({"x": x}))["suspect_codes"] if i["value"] == 0]
    assert bool(found) is named
    if named:
        assert found[0]["n_rows"] == zeros


@pytest.mark.parametrize("code", [98, 997, 999])
def test_a_short_row_of_97_98_or_nines_above_the_rest_is_a_suspect_code(code):
    x = pd.Series(np.concatenate([np.tile(np.arange(1, 91), 5), np.full(9, code)]))  # spread: 33
    found = _oddities(pd.DataFrame({"x": x}))["suspect_codes"]
    assert [(i["value"], i["n_rows"]) for i in found] == [(code, 9)]


def test_the_median_and_the_spread_of_each_group_are_those_of_pandas():
    rng = np.random.default_rng(12)
    codes = rng.permutation(np.repeat(np.arange(6), [31, 40, 45, 50, 61, 70]))  # odd and even sizes
    values = rng.lognormal(3, 1, len(codes)).round(1)  # rounded: values repeat
    names = [f"g{k}" for k in range(6)]
    found = _group_stats(values, codes, names)
    assert list(found) == names
    for k, name in enumerate(names):
        group = pd.Series(values[codes == k])
        spread = (group - group.median()).abs().median()
        assert found[name] == pytest.approx((group.median(), spread), rel=1e-12)


def test_complete_counts_the_parts_of_a_split_by_unit_and_a_missing_unit_column_is_an_error(raw):
    fractions = {"confirmation": 0.6, "reserve": 0.4}
    split = {"seed_sha256": "ab" * 32, "fractions": fractions, "unit_column": "years"}
    call = TableCall(op="complete", args={"groups": [["pay"]], "split": split})
    (found,) = answer(raw, TableAsk(filename="t.csv", calls=[call]))
    assert found["rows"] == 40 and found["complete"] == [40]
    assert set(found["parts"]) == {"confirmation", "reserve"} and sum(found["parts"].values()) == 40
    expected = split_labels(40, "ab" * 32, fractions, raw["years"])
    assert found["mask_digest"] == mask_digest(expected)
    assert found["parts"]["reserve"] == int((expected == RESERVE).sum())
    # Positive control: without the unit the digest is the row draw's, which differs.
    assert found["mask_digest"] != mask_digest(split_labels(40, "ab" * 32, fractions))
    absent = TableCall(
        op="complete", args={"groups": [["pay"]], "split": {**split, "unit_column": "school"}}
    )
    (failed,) = answer(raw, TableAsk(filename="t.csv", calls=[absent]))
    assert failed == {"error": UNKNOWN_COLUMN}
    (plain,) = answer(
        raw,
        TableAsk(filename="t.csv", calls=[TableCall(op="complete", args={"groups": [["pay"]]})]),
    )
    assert set(plain) == {"rows", "complete"}


def test_complete_counts_the_parts_of_a_split_by_row_and_keeps_copies_whole():
    rng = np.random.default_rng(4)
    base = pd.DataFrame({"x": rng.normal(size=600).round(4), "y": rng.integers(0, 90, 600)})
    frame = pd.concat([base, base.iloc[:40]], ignore_index=True)
    fractions = {"exploration": 0.3, "confirmation": 0.5, "reserve": 0.2}
    split = {"seed_sha256": "ab" * 32, "fractions": fractions}
    call = TableCall(op="complete", args={"groups": [["x"]], "split": split})
    (found,) = answer(frame, TableAsk(filename="t.csv", calls=[call]))
    assert found["overlap"] == {"units": 0, "copies": 0}
    labels = split_labels(len(frame), "ab" * 32, fractions, None, frame)
    assert found["mask_digest"] == mask_digest(labels)
    # Positive control: drawn row by row, the 40 pairs cross the parts and the digest differs.
    assert found["mask_digest"] != mask_digest(split_labels(len(frame), "ab" * 32, fractions))


def test_a_split_by_a_unit_the_table_lacks_answers_that_call_alone_with_an_error():
    from logos_contract.jobs import TableCall

    from logos_tables.ops import answer_calls
    from logos_tables.relations import UNKNOWN_COLUMN

    frame = pd.DataFrame({"y": [1.0, 2.0, 3.0] * 10, "id": list(range(30))})
    rows = {"seed_sha256": "0" * 64, "fractions": {"exploration": 1.0}, "parts": ["exploration"]}
    args = {"columns": [{"name": "y", "kind": "numeric"}], "min_cell": 5, "max_levels": 5}
    calls = [
        TableCall(op="relations", args={**args, "rows": {**rows, "unit_column": "zz"}}),
        TableCall(op="relations", args={**args, "rows": {**rows, "unit_column": "id"}}),
    ]
    missing, kept = answer_calls(frame, calls)
    assert missing == {"error": UNKNOWN_COLUMN}
    assert "error" not in kept  # positive control: a unit the table holds is read


@pytest.mark.parametrize(
    ("zeros", "kept"), [(40, True), (3, False)], ids=["many_zeros", "few_zeros"]
)
def test_marginals_count_the_zeros_of_the_stored_mask_with_no_outcome_named(zeros, kept):
    rows = 600
    spec = {
        "seed_sha256": "ab" * 32,
        "fractions": {"exploration": 0.5, "confirmation": 0.5},
        "unit_column": None,
        "outcomes": [],
        "parts": ["exploration"],
    }
    labels = split_labels(rows, spec["seed_sha256"], spec["fractions"])
    explored = np.flatnonzero(labels == 0)  # the exploration rows, by the part label
    values = np.ones(rows)
    values[explored[:zeros]] = 0.0
    values[np.flatnonzero(labels != 0)[:9]] = 0.0  # a confirmation row never counts
    frame = pd.DataFrame({"y": values, "id": np.arange(rows)})
    asked = {"columns": ["y"], "outcomes": [], "min_cell": 5, "rows": spec}
    shown = OPS["marginals"](frame, asked)["marginals"]["y"]
    assert shown["n_zero"] == (zeros if kept else None)
    assert shown["n"] == len(explored)  # the filled cells of the exploration rows alone
