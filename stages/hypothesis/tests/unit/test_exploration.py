"""Code scans the exploration rows and logs every read; no path of the stage reaches another part
of the split."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from logos_contract import PLATFORM_DATASET, JobResult
from logos_contract.handoff import DatasetSnapshot
from logos_contract.jobs import ExposureScanArgs
from logos_engine.harness import Actor, Workspace
from logos_tables.split import PART_NAMES, split_labels

from logos_hypothesis import exploration
from logos_hypothesis.hypotheses import EXPLORATION_SCANS
from logos_hypothesis.settings import HypothesisSettings

SHA = "ab" * 32
FRACTIONS = {"exploration": 0.3, "confirmation": 0.55, "reserve": 0.15}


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


@pytest.mark.parametrize("has_local_metadata", [False, True])
def test_a_file_on_the_researchers_machine_is_asked_for_its_exploration_rows_only(
    has_local_metadata,
):
    answer = {"exposure_scan": {"tests": [], "skipped": 2, "n_rows": 40}}
    ctx = _runner_ctx(answer)
    if has_local_metadata:
        ctx.params["dataset"].update(
            storage="local", signed_local_node=False, runner_capabilities=None
        )
    scanned(ctx, snapshot(method="by_unit", unit_column="x", outcomes=["y"]))
    (request,) = ctx.requests
    (call,) = request.table.calls
    assert call.op == "exposure_scan"
    assert call.args["rows"]["parts"] == ["exploration"]
    assert call.args["rows"]["seed_sha256"] == SHA
    assert call.args["rows"]["unit_column"] == "x" == call.args["cluster"]
    assert call.args["rows"]["outcomes"] == ["y"]
    assert "mask_digest" not in call.args


@pytest.mark.parametrize(
    ("has_capability", "status", "error", "expected_gap"),
    [
        (True, "done", None, None),
        (True, "not_computed", "unsupported", "unsupported"),
        (False, "done", None, "update the Local Node and its protected runtime"),
    ],
)
def test_signed_node_scan_validates_the_accepted_split_and_reports_unavailable_support(
    has_capability, status, error, expected_gap
):
    digest = "ba" * 32
    accepted = DatasetSnapshot.model_validate(snapshot(mask_sha256=digest)).model_dump(mode="json")
    ctx = _runner_ctx(None)
    ctx.params["dataset"].update(
        storage="local",
        signed_local_node=True,
        runner_capabilities={
            "runtime_pin_sha256": "ca" * 32,
            "families": [
                {
                    "family": "exposure_scan",
                    "kind": "table",
                    "op": "exposure_scan",
                    "scopes": ["exploration"],
                    "max_calls": 1,
                }
            ],
        }
        if has_capability
        else None,
    )

    def run_job_blocking(request, timeout_seconds):
        ctx.requests.append(request)
        assert request.dataset_version_id == "v1"
        assert request.snapshot_sha256 == SHA
        (call,) = request.table.calls
        assert call.op == "exposure_scan"
        parsed = ExposureScanArgs.model_validate(call.args)
        assert parsed.mask_digest == accepted["split"]["mask_sha256"]
        assert parsed.rows.parts == ["exploration"]
        assert parsed.rows.seed_sha256 == SHA
        assert parsed.rows.fractions == FRACTIONS
        return JobResult(
            status=status,
            error=error,
            table=[{"exposure_scan": {"tests": [], "skipped": 2, "n_rows": 40}}]
            if status == "done"
            else None,
            runner_version="1",
        )

    ctx.run_job_blocking = run_job_blocking
    ws = scanned(ctx, accepted)
    assert len(ctx.requests) == int(has_capability)
    (scan,) = ws.get(EXPLORATION_SCANS)
    if expected_gap is None:
        assert scan["status"] == "answered"
        assert exploration.scan_gaps(ws) == []
    else:
        assert scan["status"] == "failed"
        (gap,) = exploration.scan_gaps(ws)
        assert expected_gap in gap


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


def test_the_local_node_scan_batches_reassemble_wide_and_ordered_calls():
    from logos_contract import TableAsk, TableCall

    sha = "a" * 64
    digest = "b" * 64
    snapshot = {"split": {"mask_sha256": digest}}
    info = {
        "runner_capabilities": {
            "runtime_pin_sha256": "c" * 64,
            "families": [
                {
                    "family": "exposure_scan",
                    "op": "exposure_scan",
                    "kind": "table",
                    "scopes": ["exploration"],
                    "max_calls": 16,
                }
            ],
        }
    }
    args = {
        "outcomes": ["score"],
        "min_rows": 30,
        "min_cell": 5,
        "rows": {
            "parts": ["exploration"],
            "seed_sha256": sha,
            "fractions": {"exploration": 0.4, "confirmation": 0.6},
        },
    }
    columns = [f"candidate_{i}" for i in range(520)]
    groups = [columns, *(["other"] for _ in range(18))]
    ask = TableAsk(
        filename="sample.csv",
        calls=[
            TableCall(op="exposure_scan", args={**args, "exposures": group}) for group in groups
        ],
    )
    sizes = []

    def run(batch):
        sizes.append(len(batch.calls))
        assert sum(len(c.args["exposures"]) for c in batch.calls) <= 512
        assert all(c.args["mask_digest"] == digest for c in batch.calls)
        return [
            {
                "exposure_scan": {
                    "n_rows": 100,
                    "skipped": 0,
                    "tests": [{"outcome": "score", "exposure": c} for c in call.args["exposures"]],
                }
            }
            for call in batch.calls
        ]

    answers = exploration._node_scan_answers(ask, info, snapshot, run)
    assert sizes == [1, 16, 3]
    assert [[t["exposure"] for t in a["exposure_scan"]["tests"]] for a in answers] == groups
