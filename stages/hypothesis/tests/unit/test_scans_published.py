"""The primary artifact lists the answered scans of the exploration rows, with no estimate."""

from typing import Any

from logos_engine.harness import Actor, Workspace

from logos_hypothesis.handoff import build_hypotheses
from logos_hypothesis.hypotheses import EXPLORATION_SCANS

DIGEST = "d" * 64


class _Ctx:
    def write(self, name: str, value: Any) -> None:
        pass


def _scan(n: int, status: str, **extra: Any) -> dict[str, Any]:
    return {
        "scan_id": f"scan-{n}",
        "op": "exposure_scan",
        "args_digest": f"{n}" * 64,
        "part": "exploration",
        "status": status,
        **extra,
    }


def _workspace(scans: list[dict[str, Any]], mask: str | None = DIGEST) -> Workspace:
    ws = Workspace(_Ctx())  # type: ignore[arg-type]
    ws.put("snapshot", {"split": {"mask_digest": mask} if mask else {}}, Actor.code)
    ws.put(EXPLORATION_SCANS, scans, Actor.code)
    return ws


def test_an_answered_scan_is_listed_with_its_rows_and_pairs_and_a_failed_one_is_not():
    ws = _workspace(
        [
            _scan(1, "answered", rows=300, pairs_tested=12, tests=[{"p_value": 0.01}]),
            _scan(2, "failed", reason="the data host answered failed"),
        ]
    )
    scans = build_hypotheses(ws).exploration_scans
    assert [(s.scan_id, s.rows, s.pairs_tested, s.rows_digest) for s in scans] == [
        ("scan-1", 300, 12, DIGEST)
    ]
    # no estimate, p or test leaves with the scan
    assert set(scans[0].model_dump()) == {
        "scan_id",
        "op",
        "args_digest",
        "rows_digest",
        "rows",
        "pairs_tested",
    }


def test_a_run_with_no_scan_publishes_none():
    assert build_hypotheses(_workspace([])).exploration_scans == []


def test_a_snapshot_without_a_split_digest_lists_the_scan_with_no_rows_digest():
    ws = _workspace([_scan(1, "answered", rows=5, pairs_tested=1)], mask=None)
    assert build_hypotheses(ws).exploration_scans[0].rows_digest is None
