"""What ``effects.trace`` measures on the code shapes a model writes: each case says what must be
reported, and what must not."""

import ast
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from logos_data import effects

ROWS, CODED = 6734, 1654
HEAD = "import pandas as pd\nimport numpy as np\ndf = pd.read_parquet('x')\n"


@pytest.fixture(scope="module")
def table() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    wait = rng.integers(0, 90, ROWS)
    wait[rng.choice(ROWS, CODED, replace=False)] = -1
    return pd.DataFrame(
        {
            "patient_ref": [f"p{i % 900}" for i in range(ROWS)],
            "insurance": rng.choice(["a", "b", "c", "d"], ROWS),
            "district": rng.choice(["north", "south", "east"], ROWS),
            "prior_no_shows": rng.integers(0, 6, ROWS),
            "minutes_waited": wait,
        }
    )


def _totals(found: dict) -> dict[str, int]:
    got: dict[str, int] = {}
    for e in found["effects"]:
        got[e["kind"]] = got.get(e["kind"], 0) + (e.get("dropped") or e.get("count") or 0)
    return got


def _marks(found: dict) -> list[dict]:
    return [m for e in found["effects"] if e["kind"] == "rows_dropped" for m in e["marks"]]


FILTER_IN_PLACE = (
    "df = df[df['minutes_waited'] >= 0]\n"
    "out = df.groupby('insurance', as_index=False).agg("
    "m=('minutes_waited','mean'), n=('minutes_waited','size'))"
)
FILTER_NEW_NAME = (
    "ok = df.loc[df['minutes_waited'] >= 0].copy()\n"
    "out = ok.groupby('insurance', as_index=False).agg("
    "m=('minutes_waited','mean'), n=('insurance','size'))"
)


@pytest.mark.parametrize("body", [FILTER_IN_PLACE, FILTER_NEW_NAME])
def test_a_filter_is_reported_with_the_value_it_removed(table, body):
    found = effects.trace(HEAD + body, table, "out")
    assert found["status"] == "ok"
    assert _totals(found) == {"rows_dropped": CODED}
    marks = _marks(found)
    assert any(m["column"] == "minutes_waited" and m["values"][0]["value"] == "-1" for m in marks)
    effect = found["effects"][0]
    assert effect["before"] - effect["after"] == CODED
    assert len(effect["sample"]) == effects.SAMPLE_ROWS
    assert found["support"]["agrees"] is True


def test_blanking_then_dropping_reports_both(table):
    code = HEAD + (
        "df['w'] = df['minutes_waited'].replace(-1, np.nan)\n"
        "df = df.dropna(subset=['w'])\n"
        "out = df.groupby('insurance', as_index=False).agg(m=('w','mean'), n=('w','size'))"
    )
    found = effects.trace(code, table, "out")
    assert _totals(found) == {"cells_blanked": CODED, "rows_dropped": CODED}
    blanked = next(e for e in found["effects"] if e["kind"] == "cells_blanked")
    assert blanked["source"] == "minutes_waited"
    assert blanked["values"] == [{"value": "-1", "count": CODED}]


@pytest.mark.parametrize(
    "line",
    [
        "df['w'] = df['minutes_waited'].where(df['minutes_waited'] >= 0)",
        "df['minutes_waited'] = df['minutes_waited'].mask(df['minutes_waited'] < 0)",
    ],
)
def test_the_two_ways_a_model_blanks_a_value(table, line):
    code = (
        HEAD + line + "\nout = df.groupby('insurance', as_index=False).agg(n=('insurance','size'))"
    )
    found = effects.trace(code, table, "out")
    assert _totals(found) == {"cells_blanked": CODED}
    blanked = found["effects"][0]
    assert blanked["source"] == "minutes_waited"
    assert blanked["values"][0]["value"] == "-1"
    assert blanked["of"] == ROWS
    assert found["support"]["missing"]


def test_a_plain_groupby_changes_nothing(table):
    code = HEAD + (
        "out = df.groupby('district', as_index=False).agg("
        "m=('prior_no_shows','mean'), n=('district','size'))"
    )
    found = effects.trace(code, table, "out")
    assert found["effects"] == []
    assert found["support"]["agrees"] is True
    assert found["support"]["groups"] == 3


def test_an_n_that_is_not_the_row_count_is_caught(table):
    code = HEAD + (
        "out = df.groupby('insurance', as_index=False).agg("
        "m=('minutes_waited','mean'), n=('patient_ref','nunique'))"
    )
    found = effects.trace(code, table, "out")
    assert found["effects"] == []
    assert found["support"]["agrees"] is False


def test_an_aggregate_numbered_from_zero_is_not_a_dropped_selection(table):
    code = HEAD + (
        "a = df.groupby('district').agg(m=('prior_no_shows','mean')).reset_index()\n"
        "out = a.sort_values('m').reset_index(drop=True)"
    )
    found = effects.trace(code, table, "out")
    assert found["effects"] == []


def test_the_grain_names_the_column_the_rows_stand_for(table):
    code = HEAD + "out = df.groupby('patient_ref', as_index=False).agg(k=('insurance','size'))"
    found = effects.trace(code, table, "out")
    assert found["grain"]["keys"] == ["patient_ref"]
    assert found["grain"]["distinct_in_table"] == {"patient_ref": 900}


def test_a_frame_over_the_limit_is_a_limit_not_an_error(table, monkeypatch):
    monkeypatch.setattr(effects, "MAX_TRACED_ROWS", 1000)
    code = HEAD + "ok = df[df['minutes_waited'] >= 0]\nout = ok.head(5)"
    found = effects.trace(code, table, "out")
    assert found["status"] == "ok"
    assert "frame_too_large:df" in found["limits"]
    assert found["effects"] == []


def test_an_import_the_trace_cannot_follow_is_a_limit(table):
    code = HEAD + "import duckdb\nout = df.head(3)"
    found = effects.trace(code, table, "out")
    assert found["status"] == "ok"
    assert found["limits"] == ["untraced_import:duckdb"]


def test_a_failing_statement_names_its_error(table):
    found = effects.trace(HEAD + "out = df['nope']", table, "out")
    assert found["status"] == "error"
    assert found["error"].startswith("KeyError")
    assert effects.trace("def (", table, "out")["status"] == "error"


def test_a_missing_output_variable_is_an_error(table):
    found = effects.trace(HEAD + "x = 1", table, "out")
    assert found["status"] == "error"


def test_the_module_imports_only_what_the_sandbox_has():
    tree = ast.parse(Path(effects.__file__).read_text(encoding="utf-8"))
    roots = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            roots.add((node.module or "").split(".")[0])
    allowed = {"numpy", "pandas", "__future__"} | set(sys.stdlib_module_names)
    assert roots <= allowed, roots - allowed


def test_the_script_gives_the_same_effects_as_the_call(table, tmp_path):
    code = HEAD + FILTER_IN_PLACE
    (tmp_path / "code.py").write_text(code, encoding="utf-8")
    table.to_parquet(tmp_path / "table.parquet")
    run = subprocess.run(
        [
            sys.executable, effects.__file__, str(tmp_path / "table.parquet"),
            str(tmp_path / "code.py"), "out", str(tmp_path / "result.parquet"),
            str(tmp_path / "effects.json"),
        ],
        capture_output=True, text=True, check=False,
    )  # fmt: skip
    assert run.returncode == 0, run.stderr
    from_script = json.loads((tmp_path / "effects.json").read_text(encoding="utf-8"))
    direct = json.loads(json.dumps(effects.trace(code, table, "out"), default=str))
    assert from_script == direct
    result = pd.read_parquet(tmp_path / "result.parquet")
    assert list(result.columns) == ["insurance", "m", "n"]


def test_the_result_holds_keys_and_numbers_only(table):
    found = effects.trace(HEAD + FILTER_IN_PLACE, table, "out")
    assert not re.search(r"[À-ỹ]", json.dumps(found))
    assert not re.search(r"[À-ỹ]", Path(effects.__file__).read_text(encoding="utf-8"))
