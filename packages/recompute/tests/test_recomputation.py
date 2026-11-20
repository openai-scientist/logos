"""The recompute package imports nothing of the pipeline, and its input checks tell a file that is
not the snapshot's from one the snapshot says nothing about."""

import ast
import hashlib
from pathlib import Path

from logos_recompute import MATCH, MISMATCH, UNPROVEN, Recomputation

SOURCE = Path(__file__).resolve().parents[1] / "src" / "logos_recompute"
CSV = b"a,b\n1,2\n3,4\n5,6\n"


def modules(path: Path) -> set[str]:
    found: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            found |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            found.add((node.module or "").split(".")[0])
    return found


def test_the_package_imports_no_other_package_of_the_workspace():
    imported = set().union(*(modules(p) for p in SOURCE.glob("*.py")))
    assert "numpy" in imported, "the parser found no import: the check would pass on any file"
    assert not [m for m in imported if m.startswith("logos_") and m != "logos_recompute"]
    # positive control: the matcher finds a pipeline import when one is written
    probe = Path(__file__).with_name("_probe.py")
    probe.write_text("from logos_contract import x\n", encoding="utf-8")
    try:
        assert modules(probe) == {"logos_contract"}
    finally:
        probe.unlink()


def recompute(tmp_path, sha=None, rows=None):
    path = tmp_path / "t.csv"
    path.write_bytes(CSV)
    source = {"id": "primary", "role": "primary", "sha256": sha, "rows": rows}
    snapshot = {"sources": [source], "split": {"fractions": {"confirmation": 1.0}}}
    return Recomputation(path, snapshot, {"hypotheses": []}, {})


def test_a_file_that_is_not_the_snapshots_fails_its_input_check(tmp_path):
    right = hashlib.sha256(CSV).hexdigest()
    assert recompute(tmp_path, right, 3).failed_checks() == []
    assert recompute(tmp_path, "0" * 64, 3).failed_checks() == ["file_sha256"]
    assert recompute(tmp_path, right, 4).failed_checks() == ["file_rows"]


def test_an_input_the_snapshot_does_not_state_is_unproven_and_blocks_nothing(tmp_path):
    right = hashlib.sha256(CSV).hexdigest()
    found = recompute(tmp_path, right, None)
    statuses = {c["name"]: c["status"] for c in found.checks}
    assert statuses["file_rows"] == UNPROVEN and statuses["file_sha256"] == MATCH
    assert found.failed_checks() == []
    assert MISMATCH not in statuses.values()


def test_a_snapshot_without_the_digest_that_seeds_the_split_is_unproven(tmp_path):
    import pytest

    from logos_recompute import Unproven

    with pytest.raises(Unproven):
        recompute(tmp_path, None, 3)


def test_two_published_results_for_one_program_are_unproven(tmp_path):
    from logos_recompute import run

    path = tmp_path / "t.csv"
    path.write_bytes(CSV)
    source = {"id": "primary", "role": "primary", "sha256": hashlib.sha256(CSV).hexdigest()}
    snapshot = {"sources": [source], "split": {"fractions": {"confirmation": 1.0}}}
    plan = {"hypotheses": [{"program": {"experiment_id": "A1", "family": "pearson"}}]}
    result = {"experiment_id": "A1", "hypothesis_id": "H1"}
    bundle = {"confirmatory_results": [result, {**result}]}
    found = run(path, snapshot, plan, {}, bundle)
    assert [(e["experiment_id"], e["status"]) for e in found["programs"]] == [("A1", UNPROVEN)]
    assert found["summary"][UNPROVEN] == 1 and not found["ok"]
