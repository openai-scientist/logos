"""Code scans the exploration rows and logs every read; no path of the stage reaches another part
of the split."""

import ast
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from logos_contract import PLATFORM_DATASET, JobResult
from logos_engine.harness import Actor, Workspace
from logos_tables.split import PART_NAMES, split_labels

import logos_hypothesis
from logos_hypothesis import exploration
from logos_hypothesis.hypotheses import EXPLORATION_SCANS
from logos_hypothesis.settings import HypothesisSettings

SHA = "ab" * 32
FRACTIONS = {"exploration": 0.3, "confirmation": 0.55, "reserve": 0.15}
SOURCE = Path(logos_hypothesis.__file__).parent


class _Ctx:
    engine_key = "hypothesis"
    settings = HypothesisSettings()

    def __init__(self, path: Path | None = None) -> None:
        self.params: dict[str, Any] = {"dataset": {"original_filename": "t.csv"}}
        self.inputs = (
            [
                SimpleNamespace(
                    ref=SimpleNamespace(schema_id=PLATFORM_DATASET, sha256=SHA), path=path
                )
            ]
            if path is not None
            else []
        )
        self.requests: list[Any] = []

    def write(self, name: str, value: Any) -> None:
        return None


def snapshot(**split: Any) -> dict[str, Any]:
    return {
        "id": "snap",
        "version": 1,
        "dictionary": [
            {"column": "x", "role": "exposure"},
            {"column": "noise", "role": "exposure"},
            {"column": "y", "role": "outcome"},
        ],
        "sources": [{"role": "primary", "sha256": SHA, "filename": "t.csv"}],
        "split": {"kind": "three_way", "fractions": FRACTIONS, **split},
    }


def table(tmp_path: Path, part: str, sign: float = 1.0) -> Path:
    """A file where ``y`` follows ``x`` in the rows of one part of the split, and only there."""
    rng = np.random.default_rng(7)
    rows = 3000
    labels = split_labels(rows, SHA, FRACTIONS, None, None, [])
    code = None if part == "all" else next(c for c, name in PART_NAMES.items() if name == part)
    inside = np.ones(rows, dtype=bool) if code is None else labels == code
    x = rng.normal(size=rows)
    frame = pd.DataFrame(
        {
            "x": x,
            "noise": rng.normal(size=rows),
            "y": rng.normal(size=rows) + sign * 5.0 * x * inside,
        }
    )
    path = tmp_path / "t.csv"
    frame.to_csv(path, index=False)
    return path


def scanned(ctx: _Ctx, snap: dict[str, Any] | None = None) -> Workspace:
    ws = Workspace(ctx)  # type: ignore[arg-type]
    ws.put("snapshot", snap or snapshot(), Actor.code)
    exploration.exploration_scan(ctx, ws)  # type: ignore[arg-type]
    return ws


def test_a_relation_only_in_the_exploration_rows_is_found_with_its_direction(tmp_path):
    ws = scanned(_Ctx(table(tmp_path, "exploration", sign=-1.0)))
    (scan,) = ws.get(EXPLORATION_SCANS)
    found = exploration.candidates(scan)
    assert [(t["exposure"], t["outcome"]) for t in found] == [("x", "y")]
    assert exploration.direction(found[0]) == "< 0"


@pytest.mark.parametrize("part", ["confirmation", "reserve"])
def test_a_relation_only_in_another_part_of_the_split_is_not_read(tmp_path, part):
    ws = scanned(_Ctx(table(tmp_path, part)))
    (scan,) = ws.get(EXPLORATION_SCANS)
    assert exploration.candidates(scan) == []
    assert next(t for t in scan["tests"] if t["exposure"] == "x")["effect"] < 0.2


def test_the_log_keeps_every_pair_tested_and_the_digest_of_the_read(tmp_path):
    ws = scanned(_Ctx(table(tmp_path, "exploration")))
    (scan,) = ws.get(EXPLORATION_SCANS)
    assert scan["status"] == "answered" and scan["part"] == "exploration"
    assert scan["pairs_tested"] == 2 and len(scan["tests"]) == 2  # the noise pair stays logged
    assert [t["rank"] for t in scan["tests"]] == [1, 2]
    assert len(scan["args_digest"]) == 64
    assert 500 < scan["rows"] < 1500


def _runner_ctx(answer: dict[str, Any] | None, status: str = "done") -> _Ctx:
    ctx = _Ctx()
    ctx.params = {"dataset": {"dataset_version_id": "v1", "sha256": SHA}}

    def run_job_blocking(request: Any, timeout_seconds: int) -> JobResult:
        ctx.requests.append(request)
        return JobResult(
            status=status,
            table=[answer] if answer else None,
            error=None if answer else "no runner",
            runner_version="1",
        )

    ctx.run_job_blocking = run_job_blocking  # type: ignore[attr-defined]
    return ctx


def test_a_file_on_the_researchers_machine_is_asked_for_its_exploration_rows_only():
    answer = {"exposure_scan": {"tests": [], "skipped": 2, "n_rows": 40}}
    ctx = _runner_ctx(answer)
    scanned(ctx, snapshot(method="by_unit", unit_column="x", outcomes=["y"]))
    (request,) = ctx.requests
    (call,) = request.table.calls
    assert call.op == "exposure_scan"
    assert call.args["rows"]["parts"] == ["exploration"]
    assert call.args["rows"]["seed_sha256"] == SHA
    assert call.args["rows"]["unit_column"] == "x" == call.args["cluster"]
    assert call.args["rows"]["outcomes"] == ["y"]


@pytest.mark.parametrize(
    "ctx",
    [
        _runner_ctx(None, status="failed_technical"),
        _runner_ctx({"error": "the answer was withheld"}),
        _runner_ctx({"exposure_scan": {"reason": "exploration_rows_only"}}),
    ],
)
def test_a_scan_that_cannot_be_read_is_a_gap_and_the_run_goes_on(ctx):
    ws = scanned(ctx)
    (scan,) = ws.get(EXPLORATION_SCANS)
    assert scan["status"] == "failed" and "tests" not in scan
    assert "could not be read" in exploration.scan_gaps(ws)[0]


def test_a_split_with_no_exploration_part_is_not_scanned_and_is_no_gap():
    ctx = _runner_ctx({"exposure_scan": {"tests": [], "skipped": 0, "n_rows": 1}})
    snap = snapshot()
    snap["split"]["fractions"] = {"confirmation": 0.85, "reserve": 0.15}
    ws = scanned(ctx, snap)
    assert ctx.requests == []
    assert ws.get(EXPLORATION_SCANS) is None and exploration.scan_gaps(ws) == []


def test_the_adjusted_p_matches_the_reference_values_of_statsmodels():
    # statsmodels.stats.multitest.multipletests(p, method="fdr_bh")[1], statsmodels 0.15.0
    p = [0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216]
    expected = [0.01, 0.04, 0.084, 0.084, 0.084, 0.1, 0.10571428571428572, 0.216, 0.216, 0.216]
    assert exploration.adjusted(p) == pytest.approx(expected, abs=1e-12)
    unsorted = [0.01, 0.04, 0.03, 0.2, 0.9]
    reference = [0.05, 0.06666666666666667, 0.06666666666666667, 0.25, 0.9]
    assert exploration.adjusted(unsorted) == pytest.approx(reference, abs=1e-12)


def test_a_model_reads_rank_and_direction_of_a_scan_and_no_estimate(tmp_path):
    ws = scanned(_Ctx(table(tmp_path, "exploration")))
    (scan,) = ws.get(EXPLORATION_SCANS)
    (test,) = exploration.candidates(scan)
    raw, shown = json.dumps(scan), json.dumps(exploration.agent_view(ws, [scan]))
    size, error = str(test["estimate"]["abs"]), str(test["se"])
    assert size in raw and error in raw  # the log holds them
    assert size not in shown and error not in shown
    for key in ('"estimate"', '"se"', '"p_value"', '"q_value"', '"effect"'):
        assert key in raw and key not in shown
    assert exploration.agent_view(ws, [scan])[0]["candidates"] == [
        {"exposure": "x", "outcome": "y", "direction": "> 0", "rank": 1}
    ]


READS_A_TABLE = {"TableCall", "TableAsk", "JobRequest", "run_job_blocking", "answer_screened"}
OTHER_PARTS = ("confirmation", "reserve")


def _names(tree: ast.AST) -> set[str]:
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            found.add(node.id)
        elif isinstance(node, ast.Attribute):
            found.add(node.attr)
    return found


def _other_parts_named_in_code(tree: ast.Module) -> list[str]:
    """The string constants of ``tree`` that name another part of the split, docstrings aside."""
    docstrings = {
        id(node.body[0].value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef)
        and node.body
        and isinstance(node.body[0], ast.Expr)
    }
    return [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and id(node) not in docstrings
        and any(part in node.value for part in OTHER_PARTS)
    ]


def test_only_the_scan_can_ask_for_table_rows_and_it_names_no_other_part():
    readers = [
        path.name
        for path in SOURCE.rglob("*.py")
        if _names(ast.parse(path.read_text(encoding="utf-8"))) & READS_A_TABLE
    ]
    assert readers == ["exploration.py"]  # the walk finds the one module that does read
    tree = ast.parse((SOURCE / "exploration.py").read_text(encoding="utf-8"))
    assert _other_parts_named_in_code(tree) == []
    planted = ast.parse('"""A docstring on the reserve."""\nparts = ["confirmation"]\n')
    assert _other_parts_named_in_code(planted) == ["confirmation"]


def test_a_relation_present_in_every_part_is_found_in_the_exploration_rows_alone(tmp_path):
    """Positive control of the not-read tests: the same scan finds the relation as soon as it is in
    the rows it reads, and it reads only the exploration rows, so an empty result there comes from
    the part and not from the data or the matcher."""
    ws = scanned(_Ctx(table(tmp_path, "all")))
    (scan,) = ws.get(EXPLORATION_SCANS)
    assert [(t["exposure"], t["outcome"]) for t in exploration.candidates(scan)] == [("x", "y")]
    assert 500 < scan["rows"] < 1500  # the exploration share of 3000 rows, not the whole table
